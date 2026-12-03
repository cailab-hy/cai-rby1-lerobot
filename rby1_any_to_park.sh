#!/usr/bin/env bash
# RB-Y1: any pose -> park_old (BED-02 towel work, base 4 cm toward the desk, D = 0.313 m).
#
# A straight joint-space move from an arbitrary pose can hit the desk (zero -> park does), so candidate routes over
# known poses are pre-checked in this order and the FIRST one whose every segment passes is used:
#     1) straight to park_old   2) via A   3) via W, A   4) via zero, W, A
# park_old = start pose of every towel collection run and of run_lerobot_robot_client_smolVLA_towel.sh.
# Pre-check = ~/dx_bench_real/tools/move_joints.py DRY mode (desk model at distance D, self-collision, planned hand speed).
# If no route passes, nothing moves: bring the arms to a clear pose by hand (teach / teleop) and run again.
# The desk is the only obstacle in the model: objects on the desk or around the robot are NOT checked.
# Head and base are not commanded. park_old leans the torso forward: the ankle joint warms about 1 C/min there.
#
# Before running: power + servo on, control manager enabled (Idle), EMO released, someone holding the E-stop.
# Usage:  ./rby1_any_to_park.sh            (asks for E-stop confirmation)
#         D=0.313 ./rby1_any_to_park.sh    (base-to-desk-edge distance in m, default 0.313)
set -euo pipefail

ROOT="$HOME/dx_bench_real"
PY="$HOME/miniforge3/envs/lerobot/bin/python"
POSES="stage5/att3_prep/route_zero_W_A_parkgw.json"   # park_old = start/end pose of the towel collection and of the SmolVLA client; park = high park with the wrists at the grasp headings (R +90 / L -90), 2026-11-12
D="${D:-0.313}"
TEMP_MAX="${TEMP_MAX:-60}"
VMAX=0.15        # rad/s on every joint
DESK_MIN=0.05    # m, model clearance to the desk along the path
CANDIDATES=("park_old" "A park_old" "W A park_old" "zero W A park_old")

cd "$ROOT"
export PYTHONPATH="pylib:."

echo "== 1/4 status check (control manager, EMO, temperature < ${TEMP_MAX} C)"
"$PY" tools/local/gate.py "$TEMP_MAX" || { echo "status check failed: not moving"; exit 1; }

echo "== 2/4 current pose"
START=$("$PY" - "$POSES" <<'EOF'
import json, sys, numpy as np, rby1_sdk as rby
q_ = json.load(open(sys.argv[1]))["q"]
r = rby.create_robot("192.168.30.1:50051", "a"); assert r.connect()
q = np.array(r.get_state().position)
d = {k: float(np.abs(q[2:22] - np.array(v)[2:22]).max()) for k, v in q_.items()}
print("max joint difference to the known poses (rad):", {k: round(v, 3) for k, v in d.items()}, file=sys.stderr)
best = min(d, key=d.get)
print(best if d[best] < 0.03 else "other")
EOF
)
if [ "$START" = "park_old" ]; then echo "already at park_old: nothing to do"; exit 0; fi
echo "current pose: $START"

echo "== 3/4 route search (pre-check only, nothing is sent)"
ROUTE=""
for c in "${CANDIDATES[@]}"; do
  # a route through the pose the robot is already at is covered by a shorter candidate
  case " $c " in *" $START "*) continue ;; esac
  echo "-- candidate: current -> ${c// / -> }"
  if OUT=$(DRY=1 VMAX=$VMAX DESK_MIN=$DESK_MIN "$PY" tools/move_joints.py "$POSES" "$D" $c 2>&1); then
    echo "$OUT" | grep -E "pre-check|DONE"
    ROUTE="$c"; break
  else
    echo "$OUT" | grep -E "pre-check|ABORT" | tail -2
  fi
done
if [ -z "$ROUTE" ]; then
  echo "no candidate route passed the pre-check: not moving. Move the arms to a clear pose (e.g. pose A or W) and run again."
  exit 1
fi

echo
echo "Route: current -> ${ROUTE// / -> }   (joint speed ${VMAX} rad/s, desk clearance >= ${DESK_MIN} m; times per segment above)"
read -r -p "지금 로봇 옆에서 E-stop을 잡고 계신가요? 진행하려면 y 입력 [y/N]: " ans
[ "$ans" = "y" ] || [ "$ans" = "Y" ] || { echo "cancelled: not moving"; exit 1; }

echo "== 4/4 moving"
VMAX=$VMAX DESK_MIN=$DESK_MIN "$PY" tools/move_joints.py "$POSES" "$D" $ROUTE | grep -E "^\[|\"wp\"|ABORT|DONE" | cut -c1-200
"$PY" tools/local/gate.py 70 || true
echo "done: park_old"
