#!/usr/bin/env bash
# RB-Y1: any pose -> park_old (BED-02 towel work, base 4 cm toward the desk, D = 0.313 m).
#
# A straight joint-space move from an arbitrary pose can hit the desk (zero -> park does), so candidate routes over
# known poses are pre-checked in this order and the FIRST one whose every segment passes is used:
#     1) straight to park_old   2) via A   3) via W, A   4) via zero, W, A
# park_old = start pose of every towel collection run and of run_lerobot_robot_client_smolVLA_towel.sh.
# Pre-check = ~/dx_bench_real/tools/move_joints.py DRY mode (desk model at distance D, self-collision, planned hand speed).
# If every route fails right at the start pose on the desk check (hands low over the desk, e.g. after a policy run),
# both hands are first lifted straight up (dx_bench_real/s2r/lift_up.py: IK on the arms, gripper orientation kept, torso
# fixed, fingertips never lower than at the start; 6 cm, then up to 2 x 3 cm more) and the route search is repeated.
# The lift asks its own E-stop confirmation. Grippers are not opened (a towel in the hand stays there).
# If still no route passes, nothing (more) moves: bring the arms to a clear pose by hand (teach / teleop) and run again.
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

# Sets ROUTE to the first candidate whose pre-check passes. LOW_START=1 when every candidate failed at the start pose
# itself (a=0.00) on the desk check: then no straight route can work and the hands have to go up first.
search_route() {
  ROUTE=""; LOW_START=1
  for c in "${CANDIDATES[@]}"; do
    # a route through the pose the robot is already at is covered by a shorter candidate
    case " $c " in *" $START "*) continue ;; esac
    echo "-- candidate: current -> ${c// / -> }"
    if OUT=$(DRY=1 VMAX=$VMAX DESK_MIN=$DESK_MIN "$PY" tools/move_joints.py "$POSES" "$D" $c 2>&1); then
      echo "$OUT" | grep -E "pre-check|DONE"
      ROUTE="$c"; LOW_START=0; break
    else
      echo "$OUT" | grep -E "pre-check|ABORT" | tail -2
      echo "$OUT" | grep -q "pre-check failed at a=0.00: desk" || LOW_START=0
    fi
  done
}

# lift_up.py <dz>: DRY=1 = checks only. Prints the fingertip gap to the desk before -> after.
lift() {
  local dz="$1" OUT
  if ! OUT=$(DRY=1 "$PY" s2r/lift_up.py "$dz" 2>&1); then
    echo "$OUT" | grep -E "tip gap|lowest|ABORT|position-only" || true; echo "lift pre-check failed: not moving"; exit 1
  fi
  [ "${2:-}" = "dry" ] && { echo "$OUT" | grep -E "tip gap|lowest|position-only"; return 0; }
  if ! OUT=$("$PY" s2r/lift_up.py "$dz" 2>&1); then
    echo "$OUT" | grep -E "^ok|ABORT|tip gap mm now" || true; echo "lift stopped: not moving further"; exit 1
  fi
  echo "$OUT" | grep -E "^ok|tip gap mm now" | cut -c1-160
}

echo "== 3/4 route search (pre-check only, nothing is sent)"
search_route
if [ -z "$ROUTE" ] && [ "$LOW_START" = 1 ]; then
  echo
  echo "== 3b lift: the hands are too low over the desk for any straight route -> lift both hands straight up first"
  lift 0.06 dry
  echo "Lift both hands 6 cm straight up (0.06 rad/s, gripper orientation kept, grippers stay as they are;"
  echo "up to 2 x 3 cm more if the route search still refuses). The move to park_old is confirmed separately after this."
  read -r -p "지금 로봇 옆에서 E-stop을 잡고 계신가요? 들어올리려면 y 입력 [y/N]: " ans
  [ "$ans" = "y" ] || [ "$ans" = "Y" ] || { echo "cancelled: not moving"; exit 1; }
  lift 0.06
  for k in 1 2 3; do
    echo "-- route search after the lift"
    search_route
    [ -n "$ROUTE" ] && break
    [ "$LOW_START" = 1 ] && [ "$k" -lt 3 ] || break
    echo "still too low for a straight route -> extra lift 3 cm ($k/2)"
    lift 0.03
  done
fi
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
