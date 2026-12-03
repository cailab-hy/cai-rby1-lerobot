#!/usr/bin/env bash
# RB-Y1 towel folding SmolVLA (rby1_smolVLA_towl_261201, dataset rby1_towel8_real_17d).
# Policy server on the DGX Spark:  rby1-policy-server --host=0.0.0.0 --port=8080 --fps=15
#
# The launch reproduces the conditions the towel data was collected in (checked 2026-12-03 on the robot PC):
#   - Start pose = park_old (wrists R -37.0 / L +36.9 deg), NOT the current high park (wrists at the grasp
#     headings R +46.5 / L -46.6). All 59 episodes and all 224 collection runs start there (spread < 0.003 deg):
#     /mnt/ssd/dx_bench_real_data/collect*/<run>/frames.npz q_meas[0] == route_zero_W_A_parkgw.json "park_old".
#   - Head fixed at -51.566 deg (-0.9 rad) in every collection run (q_meas head_1; dx_bench_real/progress.md:642).
#   - Cameras: D405 colour AUTO exposure with the depth stream on (dx_bench_real/dxreal/sensors.py CameraRig,
#     ae_depth=True; colour-only auto exposure overexposes: front mean 247/255 vs 123 with depth). lerobot 0.7
#     also refuses manual exposure/gain on the D405 (no "RGB Camera" module), so none is set here.
#   - Camera images: wrist cameras rotated 90 deg and letterboxed into 240x320 with 70 px black bars
#     (dxreal/dataset.py to_policy_image). Reproduced on the client by --camera_preprocess (pixel-identical,
#     np.array_equal on real frames) and sent at --image_resize_scale=1.0.
#       camera1 = front       (260322274450) -> dxreal_front
#       camera2 = right wrist (260322276006) -> dxreal_wrist_right  (hand-cover test 2026-12-03)
#       camera3 = left wrist  (260322274992) -> dxreal_wrist_left
#     Serial <-> name: dxreal/sensors.py CAM_SERIALS. run_lerobot_robot_client_smolVLA_v3.sh (bowl task) has
#     camera2/camera3 the other way round.
#   Checks and images: ~/towel_camera_check/
#
# State/action: 17-D policy vector mapped onto the 22-joint robot (use_torso=true),
# torso_0..4 held at the dataset means (policy_maps/towel_smolvla_17d.json; = park_old torso).
#
# Safety guard (--safety_config, lerobot_async_inference/safety_guard.py, safety_configs/towel_desk.json): every command
# passes through it before it is sent (500 Hz): fingertip/TCP/flange height floors above the desk, gripper tilt <= 40 deg,
# fingertip speed <= 0.03 m/s within 5 cm of the desk (0.25 m/s elsewhere), joint speed <= 1 rad/s, no downward motion
# while |F| > 15 N. Safety stop (wrist |F| > 25 N near the desk / 12 N higher up, torque > 2 Nm, fingertips 1 cm below
# the desk, stale state, EMO): hold, lift the near-desk arms 3 cm at 1 cm/s, hold until Ctrl+C. Grippers are not opened.
# FT is tared at the ready pose right after connect. Log: logs/safety/<run id>.json.
#
# On connect the robot moves in a straight joint-space line (ready_min_time s) to park_old + head -51.566.
# Best: move to park_old beforehand (tools/move_joints.py), so only the head moves here. From the current
# high park the wrists also rotate 83.5 deg (DRY pre-check 2026-12-03: desk clearance >= 0.060 m, self >= 0.164 m).
#
# Usage:  conda activate lerobot && ./run_lerobot_robot_client_smolVLA_towel.sh [extra client options]
#         ./run_lerobot_robot_client_smolVLA_towel.sh --save_camera_images=true   (saves the 240x320 images sent)
#         DRY_RUN=1 ...   skips the pre-flight checks; refuses unless lerobot-robot-client on PATH is NOT the
#                         real one (argument check only)
# Replaces run_towel_smolvla.sh (kept, no longer used).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN="${DRY_RUN:-0}"

ROBOT_ADDRESS="${ROBOT_ADDRESS:-192.168.30.1:50051}"   # wired link (this PC 192.168.30.2); 192.168.1.201 is the same robot over Wi-Fi
SERVER_ADDRESS="${SERVER_ADDRESS:-192.168.1.24:8080}"   # DGX Spark running rby1-policy-server
CHECKPOINT="${CHECKPOINT:-/home/cai/rby1_smolVLA_towl_261201/B_vlm_expert_update40000/pretrained_model_17d}"  # path on the server
FEATURE_MAP="${SCRIPT_DIR}/policy_maps/towel_smolvla_17d.json"
SAFETY_CONFIG="${SCRIPT_DIR}/safety_configs/towel_desk.json"
TASK="Fold the towel."
EXPECTED_BRANCH="upgrade/lerobot-0.7-v1.1"

# Start pose = park_old (route_zero_W_A_parkgw.json), degrees [torso_0..5 | right_arm_0..6 | left_arm_0..6]
READY_BODY_DEG='[0.0,45.0,-69.998,45.0,0.0,0.0,4.307,-68.627,-45.69,-145.509,-87.364,107.0,-37.0,4.342,68.544,45.744,-145.623,87.256,107.0,36.896]'
READY_HEAD_DEG='[0.0,-51.566]'
READY_MIN_TIME=15   # s

CAM_FRONT=260322274450
CAM_RIGHT=260322276006
CAM_LEFT=260322274992
ROUTE="/home/nvidia/dx_bench_real/stage5/att3_prep/route_zero_W_A_parkgw.json"

# ── Pre-flight checks (skipped with DRY_RUN=1) ───────────────────────────────
preflight() {
  local PY="${CONDA_PREFIX:-}/bin/python"

  echo "== 1/6 conda env / branch"
  if [ "${CONDA_DEFAULT_ENV:-}" != "lerobot" ]; then
    echo "Error: conda env is '${CONDA_DEFAULT_ENV:-none}'. Run 'conda activate lerobot' first." >&2; exit 1
  fi
  local branch; branch="$(git -C "$SCRIPT_DIR" branch --show-current 2>/dev/null || true)"
  if [ "$branch" != "$EXPECTED_BRANCH" ]; then
    echo "Error: branch is '${branch:-unknown}', expected '$EXPECTED_BRANCH'." >&2; exit 1
  fi
  [ -f "$FEATURE_MAP" ] || { echo "Error: feature map not found: $FEATURE_MAP" >&2; exit 1; }
  [ -f "$SAFETY_CONFIG" ] || { echo "Error: safety config not found: $SAFETY_CONFIG" >&2; exit 1; }
  echo "env lerobot, branch $branch"

  echo "== 2/6 policy server $SERVER_ADDRESS"
  if ! timeout 3 bash -c "</dev/tcp/${SERVER_ADDRESS%:*}/${SERVER_ADDRESS##*:}" 2>/dev/null; then
    echo "Error: cannot reach the policy server at $SERVER_ADDRESS. On the Spark run:" >&2
    echo "  rby1-policy-server --host=0.0.0.0 --port=${SERVER_ADDRESS##*:} --fps=15" >&2; exit 1
  fi
  echo "port open"

  echo "== 3/6 RealSense cameras"
  "$PY" - "$CAM_FRONT" "$CAM_RIGHT" "$CAM_LEFT" <<'EOF'
import sys
import pyrealsense2 as rs
want = dict(zip(("front", "right", "left"), sys.argv[1:]))
found = {}
for dev in rs.context().query_devices():
    found[dev.get_info(rs.camera_info.serial_number)] = dev.get_info(rs.camera_info.usb_type_descriptor)
bad = []
for name, serial in want.items():
    usb = found.get(serial)
    print(f"  {name:5s} {serial}: " + ("NOT FOUND" if usb is None else f"USB {usb}"))
    if usb is None:
        bad.append(f"{name} {serial} not connected")
    elif not usb.startswith("3"):
        bad.append(f"{name} {serial} on USB {usb} (USB 2 delivered no frames before; replug it)")
if bad:
    sys.exit("camera check failed: " + "; ".join(bad))
EOF

  echo "== 4/6 start pose (park_old, or the high park: straight move DRY-checked)"
  "$PY" - "$ROBOT_ADDRESS" "$READY_BODY_DEG" "$ROUTE" <<'EOF'
import json, sys
import numpy as np
import rby1_sdk as rby
addr, ready, route = sys.argv[1], np.radians(json.loads(sys.argv[2])), json.load(open(sys.argv[3]))["q"]
ok_poses = {   # body joints [torso | right arm | left arm], radians
    "park_old (start pose of the towel data)": ready,
    "high park (wrists rotate 83.5 deg on connect)": np.array(route["park"][2:22]),
}
r = rby.create_robot(addr, "a")
if not r.connect():
    sys.exit(f"cannot connect to the robot at {addr}")
q = np.array(r.get_state().position)[2:22]
diff = {k: float(np.abs(q - v).max()) for k, v in ok_poses.items()}
best = min(diff, key=diff.get)
print("  max joint difference (rad):", {k.split(" (")[0]: round(v, 3) for k, v in diff.items()})
if diff[best] > 0.05:
    sys.exit("Robot is at neither park_old nor the high park. Run ./rby1_zero_to_park.sh, then move to park_old "
             "(see the header of this script).")
print(f"  start pose: {best}")
EOF

  echo "== 5/6 summary"
  echo "  robot $ROBOT_ADDRESS, server $SERVER_ADDRESS, task \"$TASK\""
  echo "  on connect: straight move to park_old + head -51.566 deg in ${READY_MIN_TIME} s, then the policy"
  echo "  commands both arms, both grippers and torso_5 (position control, joint impedance off)"
  echo "  safety guard ON ($SAFETY_CONFIG): stop = hold, lift near-desk arms 3 cm, hold until Ctrl+C"

  echo "== 6/6 E-stop"
  read -r -p "지금 로봇 옆에서 E-stop을 잡고 계신가요? 진행하려면 y 입력 [y/N]: " ans
  [ "$ans" = "y" ] || [ "$ans" = "Y" ] || { echo "cancelled: not starting"; exit 1; }
}

if [ "$DRY_RUN" = "1" ]; then
  client="$(command -v lerobot-robot-client || true)"
  if [ -z "$client" ] || [ "$client" = "${CONDA_PREFIX:-/nonexistent}/bin/lerobot-robot-client" ] \
     || [ "$client" = "$HOME/miniforge3/envs/lerobot/bin/lerobot-robot-client" ]; then
    echo "DRY_RUN=1 skips the safety checks, but lerobot-robot-client is the real client ($client): refusing." >&2
    exit 1
  fi
  echo "DRY_RUN=1: pre-flight checks skipped, client = $client"
else
  if ! command -v lerobot-robot-client >/dev/null 2>&1; then
    echo "Error: lerobot-robot-client was not found. Run 'conda activate lerobot' first." >&2; exit 1
  fi
  preflight
fi

exec lerobot-robot-client \
  --backend=grpc \
  --server_address="${SERVER_ADDRESS}" \
  --robot.type=rby1 \
  --robot.address="${ROBOT_ADDRESS}" \
  --robot.model=a \
  --robot.use_right_arm=true \
  --robot.use_left_arm=true \
  --robot.use_torso=true \
  --robot.use_mobile_base=false \
  --robot.use_gripper=true \
  --robot.action_mode=joint \
  --robot.ready_body_deg="${READY_BODY_DEG}" \
  --robot.ready_head_deg="${READY_HEAD_DEG}" \
  --robot.ready_min_time="${READY_MIN_TIME}" \
  --robot.cameras='{
    "camera1": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322274450",
      "fps": 15,
      "width": 640,
      "height": 480,
      "use_depth": true
    },
    "camera2": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322276006",
      "fps": 15,
      "width": 640,
      "height": 480,
      "use_depth": true
    },
    "camera3": {
      "type": "intelrealsense",
      "serial_number_or_name": "260322274992",
      "fps": 15,
      "width": 640,
      "height": 480,
      "use_depth": true
    }
  }' \
  --camera_preprocess='{"camera1": "dxreal_front", "camera2": "dxreal_wrist_right", "camera3": "dxreal_wrist_left"}' \
  --image_resize_scale=1.0 \
  --jpeg_compression=true \
  --policy_feature_map="${FEATURE_MAP}" \
  --safety_config="${SAFETY_CONFIG}" \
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
  --task="${TASK}" \
  --fps=15 \
  "$@"

# --- Joint impedance: OFF for the first run (position control) ---
# The torso is commanded (torso_5) and held (torso_0..4) while leaning forward; with impedance it may sag.
# Enable only after position control has been checked (add these lines before "$@"):
#   --robot.use_joint_impedance=true \
#   --robot.joint_impedance_damping_ratio=1.1 \
#   --robot.joint_impedance_torso_stiffness='[400,400,400,400,400,400]' \
#   --robot.joint_impedance_arm_stiffness='[120,120,120,120,120,120,120]' \
#   --robot.joint_impedance_torso_torque_limit='[500,500,500,500,500,500]' \
#   --robot.joint_impedance_arm_torque_limit='[40,40,40,40,40,40,40]'
