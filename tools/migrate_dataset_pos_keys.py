#!/usr/bin/env python3
"""Rename bare RB-Y1 joint names to the ``.pos`` convention in a LeRobot dataset.

Datasets recorded with lerobot-robot-rby1 0.1.x (lerobot <= 0.6.0, i.e. this
repository before the lerobot 0.7 upgrade) name their joints ``right_arm_0``,
``left_gripper_0``, ...; plugin >= 0.2 (lerobot 0.6.1 / 0.7) names them
``right_arm_0.pos``, ``left_gripper_0.pos``. Same order, same values (the
gripper convention 1.0 = open is unchanged) -- only the names differ, but
``lerobot-record --resume=true`` refuses to append to a dataset whose feature
names do not match the robot ("Dataset metadata compatibility check failed").

In a LeRobot v3.0 dataset the per-joint names live only in ``meta/info.json``
(the parquet files store ``observation.state`` / ``action`` as vectors), so
this tool rewrites that file and nothing else. The original is kept next to it
as ``info.json.bak-<timestamp>``.

Renamed: ``torso_N``, ``right_arm_N``, ``left_arm_N``, ``head_N``,
``right_gripper_0``, ``left_gripper_0`` (no suffix yet). Kept as is: names
that already have a suffix (``.pos`` / ``.vel`` / ``.torque``), mobile-base
``x.vel`` / ``y.vel`` / ``theta.vel``, and end-effector keys (``right_ee.x``).

Usage::

    python tools/migrate_dataset_pos_keys.py datasets_realsense_v2 --dry-run
    python tools/migrate_dataset_pos_keys.py datasets_realsense_v2

Checkpoints trained on the old names do not need this: inference only uses
the vector order, which is unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

_BARE_POSITION_NAME = re.compile(r"^(torso_\d+|right_arm_\d+|left_arm_\d+|head_\d+|right_gripper_0|left_gripper_0)$")
_POS_SUFFIX = ".pos"


def _rename(names: list[str]) -> tuple[list[str], int]:
    out, changed = [], 0
    for name in names:
        if isinstance(name, str) and _BARE_POSITION_NAME.match(name):
            out.append(name + _POS_SUFFIX)
            changed += 1
        else:
            out.append(name)
    return out, changed


def migrate_info(info: dict) -> dict[str, int]:
    """Rename in place; returns ``{feature_key: renamed_count}`` for changed features."""
    report: dict[str, int] = {}
    for key, feature in info.get("features", {}).items():
        if feature.get("dtype") in ("video", "image", "string"):
            continue
        names = feature.get("names")
        if isinstance(names, list):
            new, changed = _rename(names)
            if changed:
                feature["names"] = new
                report[key] = changed
        elif isinstance(names, dict):  # e.g. {"motors": [...]}
            total = 0
            for sub, sub_names in names.items():
                if isinstance(sub_names, list):
                    names[sub], changed = _rename(sub_names)
                    total += changed
            if total:
                report[key] = total
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("roots", nargs="+", type=Path, help="dataset root(s) containing meta/info.json")
    parser.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    args = parser.parse_args(argv)

    status = 0
    for root in args.roots:
        info_path = root / "meta" / "info.json"
        if not info_path.is_file():
            print(f"[skip] {root}: no meta/info.json", file=sys.stderr)
            status = 1
            continue
        info = json.loads(info_path.read_text())
        if info.get("robot_type") != "rby1":
            print(f"[skip] {root}: robot_type is {info.get('robot_type')!r}, not 'rby1'", file=sys.stderr)
            status = 1
            continue
        report = migrate_info(info)
        if not report:
            print(f"[ok]   {root}: already uses .pos names, nothing to do")
            continue
        summary = ", ".join(f"{k}: {n} names" for k, n in report.items())
        if args.dry_run:
            print(f"[dry]  {root}: would rename {summary}")
            continue
        backup = info_path.with_name(f"info.json.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(info_path, backup)
        tmp = info_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(info, indent=4, ensure_ascii=False) + "\n")
        tmp.replace(info_path)
        print(f"[done] {root}: renamed {summary} (backup: {backup.name})")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
