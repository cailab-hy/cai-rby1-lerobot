"""lerobot 0.7 / robot plugin >= 0.2 name joints "right_arm_0.pos".

The trajectory limits come from the URDF (bare "right_arm_0") or from explicit
configs (either form); both must map onto the robot's action feature names.
"""

import pytest

from lerobot_async_inference.robot_client import _rekey_to_features
from lerobot_async_inference.urdf_limits import ARM_JOINT_NAMES, validate_arm_action_map

POS_FEATURES = [f"{name}.pos" for name in ARM_JOINT_NAMES] + ["right_gripper_0.pos", "left_gripper_0.pos"]


def test_validate_arm_action_map_accepts_pos_and_bare_names():
    validate_arm_action_map(POS_FEATURES)
    validate_arm_action_map(list(ARM_JOINT_NAMES) + ["right_gripper_0", "left_gripper_0"])


def test_validate_arm_action_map_still_fails_closed():
    with pytest.raises(ValueError, match="missing"):
        validate_arm_action_map(POS_FEATURES[1:])


def test_rekey_bare_urdf_limits_to_pos_features():
    urdf_limits = {name: (-1.0, 1.0) for name in ARM_JOINT_NAMES}
    rekeyed = _rekey_to_features(urdf_limits, POS_FEATURES)
    for name in ARM_JOINT_NAMES:
        assert rekeyed[f"{name}.pos"] == (-1.0, 1.0)


def test_rekey_keeps_existing_pos_keys_and_grippers():
    explicit = {"right_gripper_0": 2.0, "left_gripper_0.pos": 3.0}
    rekeyed = _rekey_to_features(explicit, POS_FEATURES)
    assert rekeyed["right_gripper_0.pos"] == 2.0
    assert rekeyed["left_gripper_0.pos"] == 3.0


def test_rekey_is_noop_for_bare_features():
    limits = {name: 1.0 for name in ARM_JOINT_NAMES}
    assert _rekey_to_features(limits, list(ARM_JOINT_NAMES)) == limits
