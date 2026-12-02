#!/usr/bin/env bash
# RB-Y1 towel folding SmolVLA (rby1_smolVLA_towl_261201, dataset rby1_towel8_real_17d).
#
# Camera images: the dataset rotated both wrist cameras by 90 deg and letterboxed them
# into 240x320 with 70 px black side bars (dxreal/dataset.py to_policy_image). The
# client reproduces that with --camera_preprocess and sends at --image_resize_scale=1.0
# so the server's resize leaves the 240x320 images unchanged.
#   camera1 = front       (260322274450) -> dxreal_front       (320x240 bilinear)
#   camera2 = right wrist (260322276006) -> dxreal_wrist_right (rot90 CW, 180x240, bars)
#   camera3 = left wrist  (260322274992) -> dxreal_wrist_left  (rot90 CCW, 180x240, bars)
# NOTE: run_lerobot_robot_client_smolVLA_v3.sh (bowl task) has camera2/camera3 serials the
# other way round. The towel checkpoint was trained with right->camera2, left->camera3.
#
# State/action: 17-D policy vector mapped onto the 22-joint robot (use_torso=true),
# torso_0..4 held at the dataset means (policy_maps/towel_smolvla_17d.json).
set -euo pipefail

SERVER_ADDRESS="${SERVER_ADDRESS:-192.168.1.24:8080}"   # DGX Spark running rby1-policy-server
CHECKPOINT="${CHECKPOINT:-/home/cai/rby1_smolVLA_towl_261201/B_vlm_expert_update40000/pretrained_model_17d}"  # path on the server
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

lerobot-robot-client \
  --backend=grpc \
  --server_address="${SERVER_ADDRESS}" \
  --robot.type=rby1 \
  --robot.address=192.168.1.201:50051 \
  --robot.model=auto \
  --robot.use_right_arm=true \
  --robot.use_left_arm=true \
  --robot.use_torso=true \
  --robot.use_mobile_base=false \
  --robot.use_gripper=true \
  --robot.action_mode=joint \
  --robot.cameras='{
    "camera1": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322274450",
      "fps": 15,
      "width": 640,
      "height": 480,
      "exposure": 2141,
      "gain": 74
    },
    "camera2": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322276006",
      "fps": 15,
      "width": 640,
      "height": 480,
      "exposure": 2141,
      "gain": 55
    },
    "camera3": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322274992",
      "fps": 15,
      "width": 640,
      "height": 480,
      "exposure": 3875,
      "gain": 35
    }
  }' \
  --camera_preprocess='{"camera1": "dxreal_front", "camera2": "dxreal_wrist_right", "camera3": "dxreal_wrist_left"}' \
  --image_resize_scale=1.0 \
  --jpeg_compression=true \
  --policy_feature_map="${SCRIPT_DIR}/policy_maps/towel_smolvla_17d.json" \
  --policy_type=smolvla \
  --pretrained_name_or_path="${CHECKPOINT}" \
  --policy_device=cuda \
  --client_device=cpu \
  --actions_per_chunk=50 \
  --chunk_size_threshold=0.5 \
  --aggregate_fn_name=cosine_ramp \
  --trajectory_postprocess.enabled=true \
  --trajectory_postprocess.limits_source=active_urdf \
  --trajectory_postprocess.active_model=a \
  --trajectory_postprocess.urdf_version=1.2 \
  --trajectory_postprocess.profile=strong \
  --task="Fold the towel." \
  --fps=15 \
  --robot.use_joint_impedance=true \
  --robot.joint_impedance_damping_ratio=1.1 \
  --robot.joint_impedance_torso_stiffness='[400,400,400,400,400,400]' \
  --robot.joint_impedance_arm_stiffness='[120,120,120,120,120,120,120]' \
  --robot.joint_impedance_torso_torque_limit='[500,500,500,500,500,500]' \
  --robot.joint_impedance_arm_torque_limit='[40,40,40,40,40,40,40]' \
  "$@"
# Camera exposure/gain are copied per serial from run_lerobot_robot_client_smolVLA_v3.sh;
# check them against the towel recording settings.
# Save the exact images sent to the server (they are the preprocessed 240x320 images):
#   ./run_lerobot_robot_client_smolVLA_towel.sh --save_camera_images=true
