"""Map a policy's state/action vectors onto RB-Y1 robot features.

Some checkpoints use a vector layout that differs from the robot's own feature
order, e.g. the 17-D towel policy (right arm 7, left arm 7, grippers 2,
torso_5) while the robot with ``use_torso=true`` exposes 22 joints (torso 6
first). A feature map names the policy's vector entries with robot feature
names and lists ``fixed_actions`` for robot joints the policy does not command
(held at that value, e.g. torso_0..4 at the pose the data was recorded in).

JSON format::

    {
      "state_names":   ["right_arm_0.pos", ..., "torso_5.pos"],
      "action_names":  ["right_arm_0.pos", ..., "torso_5.pos"],
      "fixed_actions": {"torso_0.pos": 0.0, "torso_1.pos": 0.785398, ...}
    }

Values are in the robot's units (radians for joints, 0..1 for grippers).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping


@dataclass(frozen=True)
class PolicyFeatureMap:
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    fixed_actions: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "PolicyFeatureMap":
        data = json.loads(Path(path).read_text())
        try:
            state_names = tuple(str(n) for n in data["state_names"])
            action_names = tuple(str(n) for n in data["action_names"])
        except KeyError as exc:
            raise ValueError(f"policy feature map {path} is missing {exc}") from exc
        fixed = {str(k): float(v) for k, v in (data.get("fixed_actions") or {}).items()}
        fmap = cls(state_names, action_names, fixed)
        fmap._check_self()
        return fmap

    def _check_self(self) -> None:
        for label, names in (("state_names", self.state_names), ("action_names", self.action_names)):
            if not names:
                raise ValueError(f"policy feature map: {label} is empty")
            if len(set(names)) != len(names):
                raise ValueError(f"policy feature map: {label} has duplicates")
        overlap = set(self.action_names) & set(self.fixed_actions)
        if overlap:
            raise ValueError(f"policy feature map: {sorted(overlap)} are both policy actions and fixed_actions")
        bad = [k for k, v in self.fixed_actions.items() if not math.isfinite(v)]
        if bad:
            raise ValueError(f"policy feature map: non-finite fixed_actions {bad}")

    def validate_against_robot(
        self, observation_features: Iterable[str], action_features: Iterable[str]
    ) -> None:
        """Every name must be a robot feature, and every robot action must be covered."""
        obs = set(observation_features)
        act = list(action_features)
        missing_state = [n for n in self.state_names if n not in obs]
        if missing_state:
            raise ValueError(
                f"policy feature map: state names not in the robot observation {missing_state} "
                "(enable the matching --robot.use_* flags, e.g. use_torso=true for torso_5.pos)"
            )
        unknown = [n for n in (*self.action_names, *self.fixed_actions) if n not in act]
        if unknown:
            raise ValueError(f"policy feature map: names not in the robot actions {unknown}")
        uncovered = [n for n in act if n not in self.action_names and n not in self.fixed_actions]
        if uncovered:
            raise ValueError(
                f"policy feature map: robot actions neither commanded by the policy nor fixed {uncovered}"
            )

    def action_dict(self, values: Iterable[float]) -> dict[str, float]:
        """Policy action vector -> robot action dict (fixed joints included)."""
        values = [float(v) for v in values]
        if len(values) != len(self.action_names):
            raise ValueError(
                f"policy returned {len(values)} action dims, the feature map expects "
                f"{len(self.action_names)}: {list(self.action_names)}"
            )
        action = dict(zip(self.action_names, values))
        action.update(self.fixed_actions)
        return action

    def fixed_action_deviation_deg(self, measured: Mapping[str, float]) -> dict[str, float]:
        """|measured - fixed| in degrees for every fixed joint (grippers excluded)."""
        out = {}
        for name, value in self.fixed_actions.items():
            if "_gripper_" in name or name not in measured:
                continue
            out[name] = abs(math.degrees(float(measured[name]) - value))
        return out

    def apply_to_lerobot_features(self, lerobot_features: dict[str, dict], state_key: str) -> dict[str, dict]:
        """Return lerobot_features whose state vector follows ``state_names``."""
        features = {k: dict(v) for k, v in lerobot_features.items()}
        if state_key not in features:
            raise ValueError(f"robot has no {state_key} feature to remap")
        features[state_key]["names"] = list(self.state_names)
        features[state_key]["shape"] = (len(self.state_names),)
        return features
