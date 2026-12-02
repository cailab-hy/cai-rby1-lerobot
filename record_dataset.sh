#!/usr/bin/env bash

set -euo pipefail

# Store the dataset beside this script even when the script is launched
# from a different working directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v lerobot-record >/dev/null 2>&1; then
  echo "Error: lerobot-record was not found. Run 'conda activate lerobot' first." >&2
  exit 1
fi

exec lerobot-record \
  --robot.type=rby1 \
  --robot.address=192.168.1.201:50051 \
  --robot.model=a \
  --robot.use_gripper=true \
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
  --teleop.robot_address=192.168.1.201:50051 \
  --dataset.repo_id=local/rby1-table-bussing-left-only-v2 \
  --dataset.root="${SCRIPT_DIR}/datasets_table_bushing_left_only_v2" \
  --dataset.push_to_hub=false \
  --dataset.single_task="Pick up the bowl and place it in the box." \
  --dataset.num_episodes=1 \
  --dataset.episode_time_s=30 \
  --dataset.fps=15 \
  --dataset.video=true \
  --dataset.rgb_encoder.vcodec=libsvtav1 \
  --dataset.rgb_encoder.pix_fmt=yuv420p \
  --dataset.rgb_encoder.video_backend=pyav \
  --dataset.rgb_encoder.extra_options='{}' \
  --display_data=false \
  --dataset.reset_time_s=3 \
  --resume=true


# --resume=true


# --- Language task settings ---
# Pick up the bowl and place it in the box.
# Pick up the cup and place it in the box.