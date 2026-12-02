#!/usr/bin/env bash

set -euo pipefail

# Store the dataset beside this script even when the script is launched
# from a different working directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v lerobot-record >/dev/null 2>&1; then
  echo "Error: lerobot-record was not found. Run 'conda activate lerobot' first." >&2
  exit 1
fi

# ── Start (ready) pose = BED-02 high park (2026-11-11) ──────────────────────
# On connect the robot moves in a straight joint-space line to this pose, and the
# leader arm moves to the matching arm angles (wrist offsets -90/+90 deg applied),
# so the robot stays there when teleoperation starts. The torso stays leaned
# forward (torso is not teleoperated); the ankle joint warms about 1 C/min there.
# The straight path is desk-safe only from pose A, W, the old ready pose or the
# high park itself (from zero it hits the desk), so the start pose is checked first.
ROBOT_ADDRESS="192.168.30.1:50051"
READY_BODY_DEG='[0.000,45.000,-69.998,45.000,0.000,0.000,-1.678,-81.151,-34.221,-136.120,-95.281,106.957,46.544,-1.667,81.151,34.229,-136.119,95.279,106.953,-46.550]'   # 2026-11-12: wrists at the grasp headings (R +90 / L -90)
READY_HEAD_DEG='[0.000,-34.377]'
LEADER_RIGHT_DEG='[-1.678,-81.151,-34.221,-136.120,-95.281,106.957,-43.456]'
LEADER_LEFT_DEG='[-1.667,81.151,34.229,-136.119,95.279,106.953,43.450]'
READY_MIN_TIME=15   # s; A -> high park is at most 1.87 rad -> about 0.12 rad/s on average

python - "$ROBOT_ADDRESS" "$READY_BODY_DEG" <<'EOF'
import json, sys
import numpy as np
import rby1_sdk as rby
addr, body = sys.argv[1], np.radians(json.loads(sys.argv[2]))
d = np.radians
route = json.load(open("/home/nvidia/dx_bench_real/stage5/att3_prep/route_zero_W_A_parkgw.json"))["q"]
ok_poses = {   # body joints [torso | right arm | left arm], radians
    "high park": body,
    "A": np.array(route["A"][2:22]),
    "W": np.array(route["W"][2:22]),
    "previous high park": np.array(route["park_old"][2:22]),
    "old ready": np.r_[d([0, 0, 0, 30, 0, 0]), d([15, -65, -15, -115, 75, -65, -5]), d([15, 65, 15, -115, -75, -65, -5])],
}
r = rby.create_robot(addr, "a")
if not r.connect():
    sys.exit(f"cannot connect to the robot at {addr}")
q = np.array(r.get_state().position)[2:22]
diff = {k: float(np.abs(q - v).max()) for k, v in ok_poses.items()}
best = min(diff, key=diff.get)
print("start pose check:", {k: round(v, 3) for k, v in diff.items()})
if diff[best] > 0.05:
    sys.exit("Robot is not at pose A, W, the old ready pose or a high park: the straight move to the "
             "high park may hit the desk. Run ./rby1_zero_to_park.sh first.")
print(f"start pose: {best} -> high park (straight joint-space move)")
EOF

exec lerobot-record \
  --robot.type=rby1 \
  --robot.address="${ROBOT_ADDRESS}" \
  --robot.model=a \
  --robot.use_gripper=true \
  --robot.ready_body_deg="${READY_BODY_DEG}" \
  --robot.ready_head_deg="${READY_HEAD_DEG}" \
  --robot.ready_min_time="${READY_MIN_TIME}" \
  --teleop.right_init_q_deg="${LEADER_RIGHT_DEG}" \
  --teleop.left_init_q_deg="${LEADER_LEFT_DEG}" \
  --robot.cameras='{
    "camera1": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322274450",
      "fps": 15,
      "width": 640,
      "height": 480,
      "exposure": 4164,
      "gain": 35
    },
    "camera2": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322274992",
      "fps": 15,
      "width": 640,
      "height": 480,
      "exposure": 4164,
      "gain": 35
    },
    "camera3": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322276006",
      "fps": 15,
      "width": 640,
      "height": 480,
      "exposure": 4164,
      "gain": 35
    }
  }' \
  --teleop.type=rby1_leader_arm \
  --teleop.robot_address="${ROBOT_ADDRESS}" \
  --dataset.repo_id=local/test_dataset \
  --dataset.root="${SCRIPT_DIR}/test_dataset" \
  --dataset.push_to_hub=false \
  --dataset.single_task="fold the towel" \
  --dataset.num_episodes=1 \
  --dataset.episode_time_s=300 \
  --dataset.fps=15 \
  --dataset.video=true \
  --dataset.rgb_encoder.vcodec=libsvtav1 \
  --dataset.rgb_encoder.pix_fmt=yuv420p \
  --dataset.rgb_encoder.video_backend=pyav \
  --dataset.rgb_encoder.extra_options='{}' \
  --display_data=false \
  --dataset.reset_time_s=3


# --resume=true


# --- Language task settings ---
# Pick up the bowl and place it in the box.
# Pick up the cup and place it in the box.