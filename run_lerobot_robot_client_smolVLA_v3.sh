#!/usr/bin/env bash
set -euo pipefail

lerobot-robot-client \
  --backend=grpc \
  --server_address=192.168.1.12:8080 \
  --robot.type=rby1 \
  --robot.address=192.168.1.201:50051 \
  --robot.model=auto \
  --robot.use_right_arm=true \
  --robot.use_left_arm=true \
  --robot.use_torso=false \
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
      "serial_number_or_name": "260322274992",
      "fps": 15,
      "width": 640,
      "height": 480,
      "exposure": 3875,
      "gain": 35
    },
    "camera3": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322276006",
      "fps": 15,
      "width": 640,
      "height": 480,
      "exposure": 2141,
      "gain": 55
    }
  }' \
  --policy_type=smolvla \
  --pretrained_name_or_path=/home/cai/rby1-lerobot/cai-rby1-lerobot/outputs/smolVLA_left_bs32_ViT_VLM_expert/checkpoints/020000/pretrained_model \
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
  --task="Pick up the bowl and place it in the box." \
  --fps=15 \
  --image_resize_scale=1.0 \
  --jpeg_compression=true \
  --robot.use_joint_impedance=true \
  --robot.joint_impedance_damping_ratio=1.1 \
  --robot.joint_impedance_torso_stiffness='[400,400,400,400,400,400]' \
  --robot.joint_impedance_arm_stiffness='[120,120,120,120,120,120,120]' \
  --robot.joint_impedance_torso_torque_limit='[500,500,500,500,500,500]' \
  --robot.joint_impedance_arm_torque_limit='[40,40,40,40,40,40,40]'
# lerobot 0.7 upgrade (plugin 0.3.1): the impedance options were renamed
# (use_impedance -> use_joint_impedance, impedance_* -> joint_impedance_*; the
# 20-value stiffness is now a 6-value torso + a 7-value arm list used for both
# arms). The torque limits are pinned to the pre-upgrade defaults
# (torso 500 Nm, arm 40 Nm): plugin 0.3.1 lowered the defaults to
# torso [270,270,270,120,120,120] / arm [30,30,25,18,8,8,8], which would make
# the arms noticeably more compliant than what this script was tuned with.

# --- Language task settings ---
# Pick up the bowl and place it in the box.
# Pick up the cup and place it in the box.

# --- aggregate_fn_name settings  ---
# weighted_average  # 새로 추론된 action을 70% 반영
# cosine_ramp       # action chunk 전체에 걸쳐 기존 action에서 새 action으로 부드럽게 전환하는 방식

# --- Img save settings ---
#   --save_camera_images=true \
#   --camera_image_log_dir=logs/camera_capture \
#   --camera_image_save_every_n=1 \
#   --robot.use_joint_impedance=true \
#   --robot.joint_impedance_damping_ratio=1.0

# --- Realsense camera settings ---
#       "exposure": 8333,
#       "gain": 16
