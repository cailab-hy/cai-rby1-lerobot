"""SafetyGuard on the RB-Y1 A v1.2 kinematics (URDF, no robot) with a fake state stream."""

import math
from pathlib import Path

import numpy as np
import pytest

rby = pytest.importorskip("rby1_sdk")

from lerobot_async_inference.safety_guard import (  # noqa: E402
    ARM_IDX,
    SDK_JOINT_NAMES,
    GripperKinematics,
    SafetyConfig,
    SafetyGuard,
    StateSnapshot,
)

URDF = Path("/home/nvidia/rby1-sdk/models/rby1a/urdf/model_v1.2.urdf")
CONFIG = Path(__file__).resolve().parents[3] / "safety_configs" / "towel_desk.json"
PARK_OLD_DEG = [0.0, 45.0, -69.998, 45.0, 0.0, 0.0, 4.307, -68.627, -45.69, -145.509, -87.364, 107.0, -37.0,
                4.342, 68.544, 45.744, -145.623, 87.256, 107.0, 36.896]
DT = 0.002

if not URDF.is_file():
    pytest.skip(f"URDF not found: {URDF}", allow_module_level=True)


class FakeMonitor:
    def __init__(self):
        self.snap = None

    def latest(self):
        return self.snap

    def close(self):
        pass


def q_park_old():
    q = np.zeros(24)
    q[2:22] = np.radians(PARK_OLD_DEG)
    q[22:24] = np.radians([0.0, -51.566])
    return q


@pytest.fixture(scope="module")
def kin():
    model = rby.dynamics.load_robot_from_urdf(str(URDF), "base")
    return GripperKinematics(rby.dynamics.Robot(model), SafetyConfig.load(CONFIG), SDK_JOINT_NAMES)


def make_guard(kin, q):
    cfg = SafetyConfig.load(CONFIG)
    mon = FakeMonitor()
    g = SafetyGuard(cfg, kin, mon)
    g.f0 = {"right": np.zeros(6), "left": np.zeros(6)}
    g.q_last = q.copy()
    return g, mon


def snap(q, t, f_right=0.0, f_left=0.0, age=0.0):
    return StateSnapshot(host_t=t - age, q=q.copy(),
                         ft={"right": np.array([0, 0, f_right, 0, 0, 0.0]), "left": np.array([0, 0, f_left, 0, 0, 0.0])},
                         ft_age={"right": 0.001, "left": 0.001}, emo_ok=True, cm_enabled=True)


def action_from_q(q, grip=1.0):
    a = {f"{SDK_JOINT_NAMES[i]}.pos": float(q[i]) for i in range(2, 22)}
    a["right_gripper_0.pos"] = grip
    a["left_gripper_0.pos"] = grip
    return a


def q_from_action(a, like):
    q = like.copy()
    for i in range(2, 22):
        q[i] = a[f"{SDK_JOINT_NAMES[i]}.pos"]
    return q


def tip_h(kin, q, side="right"):
    cfg = SafetyConfig.load(CONFIG)
    return float(kin.points(q)[side]["tip"][2] - cfg.desk_z[side])


def pose_at_height(kin, h, side="right"):
    q0 = q_park_old()
    q = kin.lift_ik(q0, side, h - tip_h(kin, q0, side))
    assert q is not None
    return q


def run(g, mon, kin, target, ticks, t0=0.0, force=0.0, track=True):
    """Perfect tracking: the measured pose is the last sent command."""
    out, t = [], t0
    for _ in range(ticks):
        mon.snap = snap(g.q_last, t, f_right=force)
        a = g.filter(action_from_q(target), t)
        out.append(q_from_action(a, g.q_last))
        t += DT
    return out, t


def test_hold_is_unchanged(kin):
    q0 = q_park_old()
    g, mon = make_guard(kin, q0)
    out, _ = run(g, mon, kin, q0, 10)
    assert np.allclose(out[-1][2:22], q0[2:22])
    assert not g.limited and not g.tripped


def test_floor_and_speed_caps_on_a_dive_into_the_desk(kin):
    q0 = q_park_old()
    q_dive = kin.lift_ik(q0, "right", -(tip_h(kin, q0) + 0.04))   # 4 cm below the desk plane
    assert q_dive is not None
    g, mon = make_guard(kin, q0)
    out, _ = run(g, mon, kin, q_dive, 6000)
    cfg = g.cfg
    h = np.array([tip_h(kin, q) for q in out])
    assert h.min() >= cfg.tip_floor - 1e-4                       # never below the floor
    assert abs(h[-1] - cfg.tip_floor) < 0.002                    # and it gets there
    tips = np.array([kin.points(q)["right"]["tip"] for q in out])
    step = np.linalg.norm(np.diff(tips, axis=0), axis=1)
    near = (h[1:] < cfg.near_desk) & (h[:-1] < cfg.near_desk)
    assert step[near].max() <= cfg.v_near * DT * 1.001
    assert step.max() <= cfg.v_max * DT * 1.001
    assert not g.tripped
    assert any("fingertip floor" in k for k in g.limited)


def test_force_level1_blocks_only_downward(kin):
    q_near = pose_at_height(kin, 0.02)
    g, mon = make_guard(kin, q_near)
    q_down = kin.lift_ik(q_near, "right", -0.015)
    q_up = kin.lift_ik(q_near, "right", +0.02)
    out, t = run(g, mon, kin, q_down, 50, force=18.0)
    assert np.allclose(out[-1][ARM_IDX["right"]], q_near[ARM_IDX["right"]])
    out, _ = run(g, mon, kin, q_up, 200, t0=t, force=18.0)
    assert tip_h(kin, out[-1]) > 0.02 + 0.005
    assert not g.tripped


def test_force_stop_near_desk_holds_then_lifts(kin):
    q_near = pose_at_height(kin, 0.01)
    g, mon = make_guard(kin, q_near)
    mon.snap = snap(q_near, 0.0, f_right=30.0)
    a = g.filter(action_from_q(q_near, grip=0.2), 0.0)
    assert g.tripped and "right force" in g.trip["reason"]
    assert set(g.trip["lift_sides"]) == {"right"}       # the left arm is far from the desk
    h0 = tip_h(kin, q_near)
    t = DT
    while t < g.cfg.stop_hold_s - DT:                    # hold the measured pose
        mon.snap = snap(q_near, t, f_right=30.0)
        a = g.filter(action_from_q(q_near, grip=1.0), t)
        assert np.allclose(q_from_action(a, q_near)[2:22], q_near[2:22])
        t += DT
    t_end = g.cfg.stop_hold_s + g.cfg.lift_dz / g.cfg.lift_speed + 0.2
    while t < t_end:                                     # force drops after the lift starts
        mon.snap = snap(g.q_last, t, f_right=10.0)
        a = g.filter(action_from_q(q_near, grip=1.0), t)
        t += DT
    q_end = q_from_action(a, q_near)
    assert abs(tip_h(kin, q_end) - h0 - g.cfg.lift_dz) < 0.003
    assert a["right_gripper_0.pos"] == 0.2 and a["left_gripper_0.pos"] == 0.2   # grippers not opened
    assert g.trip["phase"] == "held"


def test_force_stop_high_above_desk_does_not_lift(kin):
    q0 = q_park_old()
    g, mon = make_guard(kin, q0)
    mon.snap = snap(q0, 0.0, f_right=13.0)
    g.filter(action_from_q(q0), 0.0)
    assert g.tripped and g.trip["lift_sides"] == []


def test_stale_state_trips_without_lift(kin):
    q_near = pose_at_height(kin, 0.01)
    g, mon = make_guard(kin, q_near)
    mon.snap = snap(q_near, 1.0, age=0.5)
    g.filter(action_from_q(q_near), 1.0)
    assert g.tripped and "stale" in g.trip["reason"] and g.trip["lift_sides"] == []


def test_measured_below_desk_trips(kin):
    q_low = pose_at_height(kin, -0.015)
    g, mon = make_guard(kin, pose_at_height(kin, 0.01))
    mon.snap = snap(q_low, 0.0)
    g.filter(action_from_q(q_low), 0.0)
    assert g.tripped and "below the desk" in g.trip["reason"]


def test_tilt_is_limited(kin):
    q_near = pose_at_height(kin, 0.10)
    g, mon = make_guard(kin, q_near)
    q_tilt = q_near.copy()
    q_tilt[ARM_IDX["right"][5]] += math.radians(70.0)    # wrist pitch
    out, _ = run(g, mon, kin, q_tilt, 2000)
    assert max(kin.points(q)["right"]["tilt"] for q in out) <= g.cfg.max_tilt_deg + 0.05
    assert any("tilt" in k for k in g.limited)


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"desk_z": {"right": 0.7, "left": 0.7}, "f_stopp": 3}')
    with pytest.raises(ValueError, match="unknown"):
        SafetyConfig.load(p)
