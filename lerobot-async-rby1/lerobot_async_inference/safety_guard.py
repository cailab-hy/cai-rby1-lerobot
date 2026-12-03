"""Safety guard for policy inference on the RB-Y1 at a desk (joint-mode actions).

Sits between the client's control loop and ``robot.send_action``: every command
(up to the 500 Hz trajectory rate) passes through :meth:`SafetyGuard.filter`.
The guard is independent of the policy and of the server.

Command limits (applied before sending; the command is scaled back along the
segment from the last sent pose, never extrapolated):
  * fingertip / TCP / flange height floors above the per-arm desk plane,
  * gripper tilt from straight down,
  * fingertip speed: ``v_near`` within ``near_desk`` of the desk, ``v_max`` elsewhere,
  * joint speed ``qd_max``,
  * force level 1: while |F| > ``f_block`` on an arm, that arm may not move its
    fingertip down.

Measured checks (own robot connection, ``start_state_update`` at ``state_rate_hz``)
that trip a safety stop:
  * force level 2: |F| > ``f_stop_near`` near the desk, > ``f_stop_free`` higher up,
  * wrist torque |tau| > ``torque_stop``,
  * measured fingertip below ``measured_tip_floor``,
  * stale state stream / FT sensor, EMO pressed, control manager not Enabled.

Safety stop: hold the measured pose for ``stop_hold_s``, lift every arm whose
fingertips are within ``near_desk`` of the desk by ``lift_dz`` at ``lift_speed``
(straight up, orientation kept, the lift itself force-checked), then hold that
pose until the client is stopped (Ctrl+C). Grippers keep their last command
(never opened automatically). The policy's actions are ignored from the trip on.

Forces are wrist FT readings minus a tare taken at :meth:`SafetyGuard.arm`
(robot at rest at the ready pose), the same convention as the towel dataset
(``ft_tare`` mode "preroll"). Heights use the robot's own dynamics model (FK
frame), in which the desk planes were calibrated by fingertip contact.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SDK_JOINT_NAMES = (
    ["right_wheel", "left_wheel"]
    + [f"torso_{i}" for i in range(6)]
    + [f"right_arm_{i}" for i in range(7)]
    + [f"left_arm_{i}" for i in range(7)]
    + ["head_0", "head_1"]
)
SIDES = ("right", "left")
BODY_IDX = list(range(2, 22))
ARM_IDX = {"right": list(range(8, 15)), "left": list(range(15, 22))}
POS_SUFFIX = ".pos"
_BODY_KEYS = [(i, SDK_JOINT_NAMES[i] + POS_SUFFIX) for i in BODY_IDX]


@dataclass
class SafetyConfig:
    desk_z: dict[str, float]                 # fingertip-contact desk plane per arm, FK frame (m)
    tcp_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, -0.1045])   # TCP in the ee frame
    tip_below_tcp: float = 0.031             # fingertips below the TCP along the ee -z axis
    tip_floor: float = -0.005                # commanded fingertip >= desk + this
    tcp_floor: float = 0.015                 # commanded TCP >= desk + this (tilted gripper)
    flange_floor: float = 0.06               # commanded ee flange >= desk + this (gripper body)
    measured_tip_floor: float = -0.010       # measured fingertip below desk + this -> stop
    max_tilt_deg: float = 40.0               # gripper axis from straight down
    near_desk: float = 0.05                  # "near the desk" band for speed cap and force level
    v_near: float = 0.03                     # fingertip speed cap near the desk (m/s)
    v_max: float = 0.25                      # fingertip speed cap elsewhere (m/s)
    qd_max: float = 1.0                      # joint speed cap (rad/s)
    f_block: float = 15.0                    # level 1 (N): no downward fingertip motion on that arm
    f_stop_near: float = 25.0                # level 2 near the desk (N): safety stop
    f_stop_free: float = 12.0                # level 2 above the near-desk band (N): safety stop
    torque_stop: float = 2.0                 # wrist torque (Nm): safety stop
    state_rate_hz: float = 100.0
    state_timeout_s: float = 0.1
    ft_timeout_s: float = 0.1
    tare_s: float = 0.5
    stop_hold_s: float = 0.3
    lift_dz: float = 0.03
    lift_speed: float = 0.01
    lift_force_abort: float = 35.0           # force during the lift above this -> stop lifting, hold
    enabled: bool = True

    @classmethod
    def load(cls, path: str | Path) -> "SafetyConfig":
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = [k for k in data if k not in known and not k.startswith("_")]
        if unknown:
            raise ValueError(f"unknown safety config keys {unknown} in {path}")
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if set(self.desk_z) != set(SIDES):
            raise ValueError(f"safety desk_z needs both arms {SIDES}, got {sorted(self.desk_z)}")
        positive = ("near_desk", "v_near", "v_max", "qd_max", "f_block", "f_stop_near", "f_stop_free",
                    "torque_stop", "state_rate_hz", "state_timeout_s", "ft_timeout_s", "tare_s",
                    "lift_speed", "lift_force_abort")
        bad = [k for k in positive if not getattr(self, k) > 0]
        if bad:
            raise ValueError(f"safety config values must be > 0: {bad}")
        if not self.f_block < self.f_stop_near:
            raise ValueError("safety f_block must be below f_stop_near")
        if not 0 < self.max_tilt_deg < 90:
            raise ValueError("safety max_tilt_deg must be in (0, 90)")


class GripperKinematics:
    """Fingertip / TCP / flange positions and gripper axis from the dynamics model."""

    def __init__(self, dyn: Any, cfg: SafetyConfig, joint_names: list[str] = SDK_JOINT_NAMES):
        self.dyn = dyn
        self.state = dyn.make_state(["base", "ee_right", "ee_left"], list(joint_names))
        limits_state = dyn.make_state(["base"], list(joint_names))
        self.q_lower = np.asarray(dyn.get_limit_q_lower(limits_state), dtype=float)
        self.q_upper = np.asarray(dyn.get_limit_q_upper(limits_state), dtype=float)
        self.tcp_offset = np.asarray(cfg.tcp_offset, dtype=float)
        self.tip_offset = self.tcp_offset + np.array([0.0, 0.0, -cfg.tip_below_tcp])

    def frames(self, q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        self.state.set_q(np.asarray(q, dtype=np.float64))
        self.dyn.compute_forward_kinematics(self.state)
        out = {}
        for i, side in enumerate(SIDES, start=1):
            T = self.dyn.compute_transformation(self.state, 0, i)
            out[side] = (np.array(T[:3, 3]), np.array(T[:3, :3]))
        return out

    def points(self, q: np.ndarray) -> dict[str, dict[str, Any]]:
        """Per arm: tip, tcp, flange positions, tilt (deg) of the gripper axis (ee -z) from straight down."""
        self.state.set_q(np.asarray(q, dtype=np.float64))
        self.dyn.compute_forward_kinematics(self.state)
        out = {}
        for i, side in enumerate(SIDES, start=1):
            T = self.dyn.compute_transformation(self.state, 0, i)
            p, R = T[:3, 3], T[:3, :3]
            c = R[2, 2]   # -(gripper axis . down) = R[2, 2]
            out[side] = {
                "tip": p + R.dot(self.tip_offset),
                "tcp": p + R.dot(self.tcp_offset),
                "flange": p,
                "tilt": math.degrees(math.acos(1.0 if c > 1.0 else (-1.0 if c < -1.0 else c))),
            }
        return out

    def lift_ik(self, q: np.ndarray, side: str, dz: float, iters: int = 60) -> np.ndarray | None:
        """Arm joints that move the TCP straight up by dz with the orientation kept (damped least squares,
        numeric Jacobian). None if it does not converge or would leave the joint limits."""
        idx = ARM_IDX[side]
        q = np.asarray(q, dtype=float).copy()
        p0, R0 = self._tcp(q, side)
        goal = p0 + np.array([0.0, 0.0, dz])
        lo, hi = self.q_lower[idx] + math.radians(2.0), self.q_upper[idx] - math.radians(2.0)
        for _ in range(iters):
            p, R = self._tcp(q, side)
            err = np.r_[goal - p, 0.5 * _rotvec(R0 @ R.T)]
            if np.linalg.norm(err[:3]) < 5e-4 and np.linalg.norm(err[3:]) < 1e-3:
                break
            J = np.zeros((6, 7))
            for j, k in enumerate(idx):
                qq = q.copy()
                qq[k] += 1e-5
                p2, R2 = self._tcp(qq, side)
                J[:3, j] = (p2 - p) / 1e-5
                J[3:, j] = 0.5 * _rotvec(R2 @ R.T) / 1e-5
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            q[idx] = np.clip(q[idx] + np.clip(dq, -0.05, 0.05), lo, hi)
        p, _ = self._tcp(q, side)
        if abs((p - p0)[2] - dz) > 0.005 or np.linalg.norm((p - p0)[:2]) > 0.005:
            return None
        return q

    def _tcp(self, q: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.frames(q)[side]
        return p + R @ self.tcp_offset, R


def _rotvec(R: np.ndarray) -> np.ndarray:
    angle = math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(angle))
    return axis * angle


@dataclass
class StateSnapshot:
    host_t: float
    q: np.ndarray
    ft: dict[str, np.ndarray]          # 6-vector [fx fy fz tx ty tz] per side, raw
    ft_age: dict[str, float]           # seconds since the sensor's last update
    emo_ok: bool
    cm_enabled: bool


class RobotStateMonitor:
    """Latest robot state from the SDK state stream (own connection, its own thread)."""

    def __init__(self, robot: Any, rate_hz: float):
        import rby1_sdk as rby

        self._rby = rby
        self._robot = robot
        self._lock = threading.Lock()
        self._latest: StateSnapshot | None = None
        self.count = 0
        robot.start_state_update(self._callback, rate_hz)

    def _callback(self, st: Any, cm: Any = None) -> None:
        rby = self._rby
        try:
            snap = StateSnapshot(
                host_t=time.monotonic(),
                q=np.array(st.position, dtype=float),
                ft={
                    "right": np.r_[st.ft_sensor_right.force, st.ft_sensor_right.torque].astype(float),
                    "left": np.r_[st.ft_sensor_left.force, st.ft_sensor_left.torque].astype(float),
                },
                ft_age={
                    "right": _seconds(st.ft_sensor_right.time_since_last_update),
                    "left": _seconds(st.ft_sensor_left.time_since_last_update),
                },
                emo_ok=all(e.state == rby.EMOState.State.Released for e in st.emo_states),
                cm_enabled=(cm is None or cm.state == rby.ControlManagerState.State.Enabled),
            )
        except Exception as exc:  # noqa: BLE001  never let the SDK thread die silently
            logger.error("safety state callback failed: %s", exc)
            return
        with self._lock:
            self._latest = snap
            self.count += 1

    def latest(self) -> StateSnapshot | None:
        with self._lock:
            return self._latest

    def close(self) -> None:
        try:
            self._robot.stop_state_update()
        except Exception as exc:  # noqa: BLE001
            logger.warning("safety: stop_state_update failed: %s", exc)


def _seconds(value: Any) -> float:
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    return float(value)


class SafetyGuard:
    def __init__(self, cfg: SafetyConfig, kin: GripperKinematics, monitor: Any, robot: Any = None):
        self.cfg = cfg
        self.kin = kin
        self.monitor = monitor
        self._robot = robot
        self.f0: dict[str, np.ndarray] | None = None
        self.q_last: np.ndarray | None = None
        self._last_now: float | None = None
        self._grippers_at_trip: dict[str, float] = {}
        self.trip: dict[str, Any] | None = None
        self.limited: dict[str, int] = {}
        self.ticks = 0
        self.events: list[dict[str, Any]] = []
        self._next_summary = 0.0
        self._next_hold_log = 0.0
        # per-tick caches: measured checks run once per new state sample (100 Hz), the last command's
        # points/margins are reused from the previous tick
        self._snap_t: float | None = None
        self._measured: tuple[str | None, dict[str, bool]] = (None, {s: False for s in SIDES})
        self._p_last: dict[str, dict[str, Any]] | None = None
        self._m_last: dict[str, float] | None = None

    # ------------------------------------------------------------------ setup
    @classmethod
    def connect(cls, config_path: str | Path, robot_address: str, model: str = "a") -> "SafetyGuard":
        import rby1_sdk as rby

        cfg = SafetyConfig.load(config_path)
        robot = rby.create_robot(robot_address, model)
        if not robot.connect():
            raise RuntimeError(f"safety guard: cannot connect to the robot at {robot_address}")
        names = list(robot.model().robot_joint_names)
        if names != SDK_JOINT_NAMES:
            raise RuntimeError(f"safety guard: unexpected robot joint order {names}")
        kin = GripperKinematics(robot.get_dynamics(), cfg, names)
        monitor = RobotStateMonitor(robot, cfg.state_rate_hz)
        guard = cls(cfg, kin, monitor, robot)
        logger.info("Safety guard connected (%s, state %.0f Hz): %s", robot_address, cfg.state_rate_hz, config_path)
        return guard

    def arm(self, timeout_s: float = 3.0) -> None:
        """Tare the wrist FT sensors with the robot at rest and take the measured pose as the last command."""
        t_end = time.monotonic() + timeout_s
        while self.monitor.latest() is None:
            if time.monotonic() > t_end:
                raise RuntimeError("safety guard: no robot state received")
            time.sleep(0.01)
        samples: dict[str, list[np.ndarray]] = {s: [] for s in SIDES}
        qs = []
        last_t = None
        t_stop = time.monotonic() + self.cfg.tare_s
        while time.monotonic() < t_stop:
            snap = self.monitor.latest()
            if snap is not None and snap.host_t != last_t:
                last_t = snap.host_t
                qs.append(snap.q)
                for s in SIDES:
                    samples[s].append(snap.ft[s])
            time.sleep(0.002)
        if len(qs) < 5:
            raise RuntimeError(f"safety guard: only {len(qs)} state samples during the tare")
        q_arr = np.array(qs)
        if np.abs(q_arr[:, BODY_IDX] - q_arr[0, BODY_IDX]).max() > 0.005:
            raise RuntimeError("safety guard: the robot moved during the FT tare")
        self.f0 = {s: np.mean(samples[s], axis=0) for s in SIDES}
        spread = {s: float(np.linalg.norm(np.ptp(np.array(samples[s])[:, :3], axis=0))) for s in SIDES}
        self.q_last = q_arr[-1].copy()
        self._p_last = self._m_last = None
        pts = self.kin.points(self.q_last)
        self._event("armed", tare={s: np.round(self.f0[s], 2).tolist() for s in SIDES},
                    tare_spread_N={s: round(v, 2) for s, v in spread.items()},
                    tip_height={s: round(float(pts[s]["tip"][2] - self.cfg.desk_z[s]), 4) for s in SIDES})
        for s in SIDES:
            if self._height(pts, s, "tip") < self.cfg.near_desk:
                raise RuntimeError(f"safety guard: {s} fingertips are within {self.cfg.near_desk} m of the desk at arm(); "
                                   "start from the ready pose")

    def close(self) -> None:
        self.monitor.close()
        if self._robot is not None:
            try:
                self._robot.disconnect()
            except Exception as exc:  # noqa: BLE001
                logger.warning("safety: disconnect failed: %s", exc)

    @property
    def tripped(self) -> bool:
        return self.trip is not None

    # ------------------------------------------------------------------ per tick
    def filter(self, action: dict[str, Any], now: float | None = None) -> dict[str, Any]:
        """Return the action to send for this tick (limited, or the safety-stop action)."""
        if self.q_last is None or self.f0 is None:
            raise RuntimeError("safety guard used before arm()")
        now = time.monotonic() if now is None else now
        dt = 1.0 / 500.0 if self._last_now is None else min(max(now - self._last_now, 1e-3), 0.1)
        self._last_now = now
        self.ticks += 1
        snap = self.monitor.latest()

        if self.trip is None:
            if snap is None or now - snap.host_t > self.cfg.state_timeout_s:
                reason, block_down = "robot state stream stale", {s: False for s in SIDES}
            else:
                if snap.host_t != self._snap_t:
                    self._snap_t = snap.host_t
                    self._measured = self._check_measured(snap, now)
                reason, block_down = self._measured
            if reason is not None:
                self._trip_now(reason, snap, action, now)
        if self.trip is not None:
            return self._stop_action(action, snap, now)

        q_cmd = self._action_to_q(action)
        q_out, reasons = self._limit(q_cmd, block_down, dt)
        for r in reasons:
            if r not in self.limited:
                logger.warning("safety: command limited (%s), first at tick %d", r, self.ticks)
            self.limited[r] = self.limited.get(r, 0) + 1
        if reasons and now >= self._next_summary:
            self._next_summary = now + 5.0
            logger.info("safety: limited ticks so far %s of %d", self.limited, self.ticks)
        self.q_last = q_out
        return self._q_to_action(action, q_out)

    def _check_measured(self, snap: StateSnapshot | None, now: float) -> tuple[str | None, dict[str, bool]]:
        cfg = self.cfg
        block = {s: False for s in SIDES}
        if snap is None or now - snap.host_t > cfg.state_timeout_s:
            return "robot state stream stale", block
        if not snap.emo_ok:
            return "EMO pressed", block
        if not snap.cm_enabled:
            return "control manager not Enabled", block
        pts = self.kin.points(snap.q)
        for s in SIDES:
            if snap.ft_age[s] > cfg.ft_timeout_s:
                return f"{s} FT sensor stale ({snap.ft_age[s]:.3f} s)", block
            d = snap.ft[s] - self.f0[s]
            force, torque = float(np.linalg.norm(d[:3])), float(np.linalg.norm(d[3:]))
            h = self._height(pts, s, "tip")
            limit = cfg.f_stop_near if h < cfg.near_desk else cfg.f_stop_free
            if force > limit:
                return f"{s} force {force:.1f} N > {limit:.0f} N (fingertips {h * 100:.1f} cm above the desk)", block
            if torque > cfg.torque_stop:
                return f"{s} wrist torque {torque:.2f} Nm > {cfg.torque_stop} Nm", block
            if h < cfg.measured_tip_floor:
                return f"{s} measured fingertips {h * 1000:.1f} mm below the desk plane", block
            block[s] = force > cfg.f_block
        return None, block

    def _limit(self, q_cmd: np.ndarray, block_down: dict[str, bool], dt: float) -> tuple[np.ndarray, list[str]]:
        cfg = self.cfg
        q0 = self.q_last
        reasons: list[str] = []
        p0 = self._p_last if self._p_last is not None else self.kin.points(q0)
        p1 = self.kin.points(q_cmd)
        for s in SIDES:   # force level 1: that arm keeps its joints if the command moves its fingertips down
            if block_down[s] and p1[s]["tip"][2] < p0[s]["tip"][2] - 1e-6:
                q_cmd = q_cmd.copy()
                q_cmd[ARM_IDX[s]] = q0[ARM_IDX[s]]
                reasons.append(f"{s} force > {cfg.f_block:.0f} N: no downward motion")
        if any(r.endswith("no downward motion") for r in reasons):
            p1 = self.kin.points(q_cmd)
        alpha = 1.0
        dq = np.abs(q_cmd[BODY_IDX] - q0[BODY_IDX]).max()
        if dq > cfg.qd_max * dt:
            alpha = cfg.qd_max * dt / dq
            reasons.append("joint speed")
        for s in SIDES:
            dv = p1[s]["tip"] - p0[s]["tip"]
            disp = math.sqrt(float(dv.dot(dv)))
            near = min(self._height(p0, s, "tip"), self._height(p1, s, "tip")) < cfg.near_desk
            cap = (cfg.v_near if near else cfg.v_max) * dt
            if disp > cap:
                alpha = min(alpha, cap / disp)
                reasons.append(f"{s} fingertip speed{' near the desk' if near else ''}")
        m0 = self._m_last if self._m_last is not None else self._margins(p0)
        q_try = q0 + alpha * (q_cmd - q0)
        p_try = p1 if alpha == 1.0 else self.kin.points(q_try)
        m_try = self._margins(p_try)
        bad = self._violations(m_try, m0)
        if bad:
            lo, hi = 0.0, alpha
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                if self._violations(self._margins(self.kin.points(q0 + mid * (q_cmd - q0))), m0):
                    hi = mid
                else:
                    lo = mid
            alpha = lo
            q_try = q0 + alpha * (q_cmd - q0)
            p_try = self.kin.points(q_try)
            m_try = self._margins(p_try)
            reasons += bad
        self._p_last, self._m_last = p_try, m_try
        return q_try, reasons

    def _margins(self, pts: dict[str, dict[str, Any]]) -> dict[str, float]:
        cfg = self.cfg
        m = {}
        for s in SIDES:
            m[f"{s} fingertip floor"] = self._height(pts, s, "tip") - cfg.tip_floor
            m[f"{s} TCP floor"] = self._height(pts, s, "tcp") - cfg.tcp_floor
            m[f"{s} flange floor"] = self._height(pts, s, "flange") - cfg.flange_floor
            m[f"{s} tilt"] = cfg.max_tilt_deg - pts[s]["tilt"]
        return m

    @staticmethod
    def _violations(m: dict[str, float], m0: dict[str, float]) -> list[str]:
        # A constraint already violated at the last command may only get better.
        return [k for k, v in m.items() if v < min(0.0, m0[k]) - 1e-9]

    def _height(self, pts: dict[str, dict[str, Any]], side: str, point: str) -> float:
        return float(pts[side][point][2] - self.cfg.desk_z[side])

    # ------------------------------------------------------------------ safety stop
    def _trip_now(self, reason: str, snap: StateSnapshot | None, action: dict[str, Any], now: float) -> None:
        q_hold = (snap.q.copy() if snap is not None else self.q_last.copy())
        q_hold[[0, 1, 22, 23]] = self.q_last[[0, 1, 22, 23]]
        self._grippers_at_trip = {k: v for k, v in action.items() if "_gripper_" in k}
        lift_sides, q_lift = [], q_hold.copy()
        stream_ok = reason not in ("robot state stream stale", "EMO pressed", "control manager not Enabled")
        if stream_ok and self.cfg.lift_dz > 0:
            pts = self.kin.points(q_hold)
            for s in SIDES:
                if self._height(pts, s, "tip") < self.cfg.near_desk:
                    q_s = self.kin.lift_ik(q_lift, s, self.cfg.lift_dz)
                    if q_s is None:
                        logger.error("safety: no lift solution for the %s arm; it holds in place", s)
                        continue
                    q_lift[ARM_IDX[s]] = q_s[ARM_IDX[s]]
                    lift_sides.append(s)
        t_lift = self.cfg.lift_dz / self.cfg.lift_speed if lift_sides else 0.0
        self.trip = dict(reason=reason, t=now, q_hold=q_hold, q_lift=q_lift, lift_sides=lift_sides,
                         t_lift=t_lift, phase="hold", aborted_lift=False)
        logger.error("SAFETY STOP: %s. Holding%s; policy actions are ignored from now on.", reason,
                     f", then lifting {lift_sides} by {self.cfg.lift_dz * 100:.0f} cm" if lift_sides else "")
        self._event("trip", reason=reason, lift_sides=lift_sides)

    def _stop_action(self, action: dict[str, Any], snap: StateSnapshot | None, now: float) -> dict[str, Any]:
        self._p_last = self._m_last = None
        tr = self.trip
        el = now - tr["t"]
        if tr["phase"] == "hold" and el >= self.cfg.stop_hold_s:
            tr["phase"] = "lift" if tr["lift_sides"] else "held"
            tr["t_phase"] = now
        if tr["phase"] == "lift":
            if snap is not None and self.f0 is not None:
                worst = max(float(np.linalg.norm((snap.ft[s] - self.f0[s])[:3])) for s in SIDES)
                if worst > self.cfg.lift_force_abort:
                    tr["phase"], tr["aborted_lift"] = "held", True
                    tr["q_lift"] = snap.q.copy()
                    tr["q_lift"][[0, 1, 22, 23]] = self.q_last[[0, 1, 22, 23]]
                    logger.error("safety: force %.1f N during the lift: lift stopped, holding", worst)
                    self._event("lift_aborted", force=round(worst, 1))
            if tr["phase"] == "lift":
                u = min(1.0, (now - tr["t_phase"]) / max(tr["t_lift"], 1e-3))
                u = u * u * (3.0 - 2.0 * u)   # smooth start and stop
                q = tr["q_hold"] + u * (tr["q_lift"] - tr["q_hold"])
                if u >= 1.0:
                    tr["phase"] = "held"
                    self._event("lifted", sides=tr["lift_sides"])
                    logger.error("safety: lift done. Holding. End the client with Ctrl+C (E-stop ready).")
                self.q_last = q
                return self._q_to_action(action, q, grippers=self._grippers_at_trip)
        q = tr["q_hold"] if tr["phase"] == "hold" else tr["q_lift"]
        if tr["phase"] == "held" and now >= self._next_hold_log:
            self._next_hold_log = now + 10.0
            logger.error("SAFETY STOP active (%s): holding. End the client with Ctrl+C.", tr["reason"])
        self.q_last = q
        return self._q_to_action(action, q, grippers=self._grippers_at_trip)

    # ------------------------------------------------------------------ helpers
    def _action_to_q(self, action: dict[str, Any]) -> np.ndarray:
        q = self.q_last.copy()
        for i, key in _BODY_KEYS:
            v = action.get(key)
            if v is not None:
                q[i] = v
        return q

    @staticmethod
    def _q_to_action(action: dict[str, Any], q: np.ndarray, grippers: dict[str, float] | None = None) -> dict[str, Any]:
        out = dict(action)
        ql = q.tolist()
        for i, key in _BODY_KEYS:
            if key in out:
                out[key] = ql[i]
        if grippers:
            out.update(grippers)
        return out

    def _event(self, kind: str, **data: Any) -> None:
        ev = {"t": time.time(), "event": kind, **data}
        self.events.append(ev)
        logger.info("safety event: %s", json.dumps(ev))
