"""cai lab fork additions to the robot plugin (hardware-free, fake SDK)."""

from __future__ import annotations

import numpy as np
import pytest
from lerobot_robot_rby1 import Rby1, Rby1Config
from lerobot_robot_rby1 import rby1 as rby1_mod
from lerobot_robot_rby1.constants import READY_HEAD, READY_TORSO, ready_pose_for_version


def _robot(**kw) -> Rby1:
    return Rby1(Rby1Config(address="stub.invalid:1", model="a", version="1.2", **kw))


def _capture_ready_commands(monkeypatch) -> list[tuple]:
    calls: list[tuple] = []
    original = rby1_mod.cb.build_ready_pose_command

    def spy(rby, body_position, head_position, minimum_time, hold_time):
        calls.append((np.array(body_position), np.array(head_position), minimum_time))
        return original(rby, body_position, head_position, minimum_time, hold_time)

    monkeypatch.setattr(rby1_mod.cb, "build_ready_pose_command", spy)
    return calls


def test_lab_default_ready_pose() -> None:
    # torso_3 = 30 deg, head = (0, -35) deg (Rainbow: 20 deg, (0, 49) deg).
    assert np.allclose(np.rad2deg(READY_TORSO), [0, 0, 0, 30, 0, 0])
    assert np.allclose(np.rad2deg(READY_HEAD), [0, -35])
    body, _, _, head = ready_pose_for_version("1.2")
    assert np.allclose(np.rad2deg(body[:6]), [0, 0, 0, 30, 0, 0])
    assert np.allclose(np.rad2deg(head), [0, -35])


def test_ready_pose_override_and_duration(monkeypatch) -> None:
    calls = _capture_ready_commands(monkeypatch)
    body_deg = [0, 45, -70, 45, 0, 0] + [-1.7, -81, -34, -136, -95, 107, 46.5] + [-1.7, 81, 34, -136, 95, 107, -46.5]
    robot = _robot(ready_body_deg=body_deg, ready_head_deg=[0.0, -34.4], ready_min_time=15.0)
    robot.connect()
    try:
        assert len(calls) == 1
        body, head, minimum_time = calls[0]
        assert np.allclose(np.rad2deg(body), body_deg)
        assert np.allclose(np.rad2deg(head), [0.0, -34.4])
        assert minimum_time == 15.0
        # The per-arm ready targets follow the override too.
        assert np.allclose(np.rad2deg(robot._ready_right), body_deg[6:13])
        assert np.allclose(np.rad2deg(robot._ready_left), body_deg[13:20])
    finally:
        robot.disconnect()


def test_ready_pose_default_duration(monkeypatch) -> None:
    calls = _capture_ready_commands(monkeypatch)
    robot = _robot()
    robot.connect()
    try:
        body, head, minimum_time = calls[0]
        assert np.allclose(body, ready_pose_for_version("1.2")[0])
        assert minimum_time == 5.0
    finally:
        robot.disconnect()


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"ready_body_deg": [0.0] * 19}, "ready_body_deg"),
        ({"ready_head_deg": [0.0]}, "ready_head_deg"),
        ({"ready_min_time": 0.0}, "ready_min_time"),
    ],
)
def test_ready_override_validation(kw, match) -> None:
    with pytest.raises(ValueError, match=match):
        Rby1Config(address="stub.invalid:1", **kw)


def test_get_joint_positions_matches_action_features(connected_robot) -> None:
    # The async client's trajectory post-processing looks the measured joints
    # up by action feature name ("right_arm_0.pos").
    measured = connected_robot.get_joint_positions()
    arm_features = [k for k in connected_robot.action_features if "_arm_" in k]
    assert arm_features and set(measured) == set(arm_features)
    obs = connected_robot.get_observation()
    for key, value in measured.items():
        assert value == pytest.approx(obs[key])
