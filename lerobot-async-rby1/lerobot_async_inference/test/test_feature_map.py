"""policy_feature_map: policy vectors whose layout differs from the robot's."""

import json
import math
from pathlib import Path

import pytest

from lerobot_async_inference.feature_map import PolicyFeatureMap

REPO = Path(__file__).resolve().parents[3]
TOWEL_MAP = REPO / "policy_maps" / "towel_smolvla_17d.json"

ARMS = [f"right_arm_{i}.pos" for i in range(7)] + [f"left_arm_{i}.pos" for i in range(7)]
GRIPPERS = ["right_gripper_0.pos", "left_gripper_0.pos"]
TORSO = [f"torso_{i}.pos" for i in range(6)]
ROBOT_ACTIONS_WITH_TORSO = TORSO + ARMS + GRIPPERS  # Rby1 feature order, use_torso=true


def test_towel_map_matches_the_17d_policy_layout():
    fmap = PolicyFeatureMap.load(TOWEL_MAP)
    assert list(fmap.state_names) == ARMS + GRIPPERS + ["torso_5.pos"]
    assert fmap.action_names == fmap.state_names
    # torso_0..4 held at the high park torso (0, 45, -70, 45, 0 deg).
    held = {k: round(math.degrees(v), 2) for k, v in fmap.fixed_actions.items()}
    assert held == {"torso_0.pos": 0.0, "torso_1.pos": 45.0, "torso_2.pos": -70.0,
                    "torso_3.pos": 45.0, "torso_4.pos": 0.0}
    fmap.validate_against_robot(ROBOT_ACTIONS_WITH_TORSO, ROBOT_ACTIONS_WITH_TORSO)


def test_action_dict_maps_by_name_and_adds_fixed_joints():
    fmap = PolicyFeatureMap.load(TOWEL_MAP)
    values = list(range(17))
    action = fmap.action_dict(values)
    assert set(action) == set(ROBOT_ACTIONS_WITH_TORSO)
    assert action["right_arm_0.pos"] == 0 and action["left_gripper_0.pos"] == 15
    assert action["torso_5.pos"] == 16
    assert action["torso_1.pos"] == pytest.approx(math.radians(45.0), abs=1e-5)
    with pytest.raises(ValueError, match="17"):
        fmap.action_dict(values[:16])


def test_robot_without_torso_is_rejected():
    fmap = PolicyFeatureMap.load(TOWEL_MAP)
    no_torso = ARMS + GRIPPERS
    with pytest.raises(ValueError, match="torso_5.pos"):
        fmap.validate_against_robot(no_torso, no_torso)


def test_uncovered_robot_action_is_rejected(tmp_path):
    data = json.loads(TOWEL_MAP.read_text())
    del data["fixed_actions"]["torso_0.pos"]
    path = tmp_path / "map.json"
    path.write_text(json.dumps(data))
    fmap = PolicyFeatureMap.load(path)
    with pytest.raises(ValueError, match="torso_0.pos"):
        fmap.validate_against_robot(ROBOT_ACTIONS_WITH_TORSO, ROBOT_ACTIONS_WITH_TORSO)


def test_fixed_deviation_and_state_remap():
    fmap = PolicyFeatureMap.load(TOWEL_MAP)
    measured = dict(fmap.fixed_actions)
    measured["torso_1.pos"] += math.radians(5.0)
    dev = fmap.fixed_action_deviation_deg(measured)
    assert dev["torso_1.pos"] == pytest.approx(5.0)
    assert dev["torso_0.pos"] == pytest.approx(0.0)

    features = {"observation.state": {"dtype": "float32", "shape": (22,), "names": ROBOT_ACTIONS_WITH_TORSO},
                "observation.images.camera1": {"dtype": "image", "shape": (480, 640, 3)}}
    remapped = fmap.apply_to_lerobot_features(features, "observation.state")
    assert remapped["observation.state"]["names"] == list(fmap.state_names)
    assert remapped["observation.state"]["shape"] == (17,)
    assert features["observation.state"]["shape"] == (22,)  # input not mutated
    assert remapped["observation.images.camera1"] == features["observation.images.camera1"]


def test_bad_maps_are_rejected(tmp_path):
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"state_names": ["a", "a"], "action_names": ["a"]}))
    with pytest.raises(ValueError, match="duplicates"):
        PolicyFeatureMap.load(path)
    path.write_text(json.dumps({"state_names": ["a"], "action_names": ["a"], "fixed_actions": {"a": 0}}))
    with pytest.raises(ValueError, match="both"):
        PolicyFeatureMap.load(path)
