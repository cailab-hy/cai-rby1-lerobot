#!/usr/bin/env bash
# RB-Y1: zero -> W -> pose A -> park_old (BED-02 towel work, base 4 cm toward the desk, D = 0.313 m).
# Starts from wherever the robot is on this route (zero, W, A) and goes on to park_old
# (start pose of every towel collection run and of run_lerobot_robot_client_smolVLA_towel.sh).
# Uses ~/dx_bench_real/tools/move_joints.py (guarded joint move: desk/self-collision pre-check, hand-speed and
# tracking watchdog, cancel on EMO / control manager change). Head and base are not commanded.
# park_old leans the torso forward: the ankle joint warms about 1 C/min there.
#
# Before running: power + servo on, control manager enabled (Idle), EMO released, someone holding the E-stop.
# Usage:  ./rby1_zero_to_park.sh            (asks for E-stop confirmation)
#         D=0.313 ./rby1_zero_to_park.sh    (base-to-desk-edge distance in m, default 0.313)
set -euo pipefail

ROUTE="zero W A park_old"      # order of the waypoints for this script
ROOT="$HOME/dx_bench_real"
PY="$HOME/miniforge3/envs/lerobot/bin/python"
POSES="stage5/att3_prep/route_zero_W_A_parkgw.json"   # park_old = start/end pose of the towel collection and of the SmolVLA client; park = high park with the wrists at the grasp headings (R +90 / L -90), 2026-11-12
D="${D:-0.313}"
TEMP_MAX="${TEMP_MAX:-60}"
VMAX=0.15        # rad/s on every joint
DESK_MIN=0.05    # m, model clearance to the desk along the path

cd "$ROOT"
export PYTHONPATH="pylib:."

echo "== 1/4 status check (control manager, EMO, temperature < ${TEMP_MAX} C)"
"$PY" tools/local/gate.py "$TEMP_MAX" || { echo "status check failed: not moving"; exit 1; }

echo "== 2/4 start pose check"
START=$("$PY" - "$POSES" <<'EOF'
import json, sys, numpy as np, rby1_sdk as rby
q_ = json.load(open(sys.argv[1]))["q"]
r = rby.create_robot("192.168.30.1:50051", "a"); assert r.connect()
q = np.array(r.get_state().position)
d = {k: float(np.abs(q[2:22] - np.array(v)[2:22]).max()) for k, v in q_.items()}
print({k: round(v, 3) for k, v in d.items()}, file=sys.stderr)
best = min(d, key=d.get)
print(best if d[best] < 0.03 else "unknown")
EOF
)
if [ "$START" = "park" ]; then START="A"; echo "at the high park (park): moving to park_old directly (wrist rotation, pre-checked below)"; fi
WPS=""; FOUND=0
for wp in $ROUTE; do
  if [ "$FOUND" = 1 ]; then WPS="$WPS $wp"; fi
  if [ "$wp" = "$START" ]; then FOUND=1; fi
done
if [ "$FOUND" = 0 ]; then echo "robot is not at any pose of the route ($ROUTE; max joint difference >= 0.03 rad): not moving"; exit 1; fi
if [ -z "$WPS" ]; then echo "already at the end of the route ($START): nothing to do"; exit 0; fi
echo "start: $START -> route:$WPS"

echo "== 3/4 pre-check only (nothing is sent)"
# all waypoints in one call: each segment is checked from the previous waypoint
DRY=1 VMAX=$VMAX DESK_MIN=$DESK_MIN "$PY" tools/move_joints.py "$POSES" "$D" $WPS | grep -E "pre-check|ABORT|DONE" || { echo "pre-check failed: not moving"; exit 1; }

echo
echo "Joint speed ${VMAX} rad/s, desk clearance >= ${DESK_MIN} m. Times per segment are in the pre-check lines above."
read -r -p "지금 로봇 옆에서 E-stop을 잡고 계신가요? 진행하려면 y 입력 [y/N]: " ans
[ "$ans" = "y" ] || [ "$ans" = "Y" ] || { echo "cancelled: not moving"; exit 1; }

echo "== 4/4 moving"
VMAX=$VMAX DESK_MIN=$DESK_MIN "$PY" tools/move_joints.py "$POSES" "$D" $WPS | grep -E "^\[|\"wp\"|ABORT|DONE" | cut -c1-200
"$PY" tools/local/gate.py 70 || true
echo "done: ${ROUTE##* }"
