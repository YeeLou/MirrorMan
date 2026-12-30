#!/usr/bin/env bash
# Single-laptop wired real-G1 launcher: starts the vision process (127.0.0.1, TensorRT VIMO + YOLO11s) and the
# mirrorman_switch_real_local robot pipeline on one GPU laptop wired to Unitree G1 over Ethernet.
#
#   bash scripts/run_mirrm_real_local.sh             # vision process -> gantry safety prompt -> robot pipeline
#   bash scripts/run_mirrm_real_local.sh --show      # with live camera preview window
#   bash scripts/run_mirrm_real_local.sh --check     # verify camera + vision engines only (does not touch robot)
#
# Env overrides: MIRRORMAN_NET_IF (default eth0), ROBOT_IP (default 192.168.123.161), CAMERA (default 0),
# VIMO_TEMPORAL_TRT (default auto), YOLO_TRT, MIRRORMAN_TRAM_ROOT, MIRRORMAN_VIMO_CKPT, CFG.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
set -euo pipefail

export MIRRORMAN_NET_IF=${MIRRORMAN_NET_IF:-${NET_IF:-eth0}}
ROBOT_IP=${ROBOT_IP:-192.168.123.161}
CAMERA=${CAMERA:-0}
TRAM_ROOT=${MIRRORMAN_TRAM_ROOT:-$ROOT/third_party/tram}
VIMO_CKPT=${MIRRORMAN_VIMO_CKPT:-$ROOT/assets/vision/vimo_checkpoint.pth.tar}
VIMO_TEMPORAL_TRT=${VIMO_TEMPORAL_TRT:-auto}
YOLO_TRT=${YOLO_TRT:-}
PORT=29710
CFG=${CFG:-mirrorman_switch_real_local}

CHECK_ONLY=0
SHOW_ARGS=()
fail() { echo "[run] ERROR: $*" >&2; exit 1; }
for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        --show) SHOW_ARGS=(--show) ;;
        -h | --help) sed -n '2,10p' "$0"; exit 0 ;;
        *) fail "unknown option $arg (use --check or --show)" ;;
    esac
done

if [[ ${#SHOW_ARGS[@]} -gt 0 && -z "${DISPLAY:-}" ]]; then fail "--show needs DISPLAY"; fi
[[ -e /dev/video$CAMERA ]] || fail "camera /dev/video$CAMERA not found"
for f in "$TRAM_ROOT/lib/models/hmr_vimo.py" "$TRAM_ROOT/data/smpl/SMPL_NEUTRAL.pkl" "$VIMO_CKPT" \
         "assets/models/g1/mirrm/mirrorman.pt" "assets/models/g1/mirrm/mirrorman_traj.pt" \
         "assets/models/g1/mirrm/mirrorman_no_imu_fb.pt" "assets/models/g1/mirrm/mirrorman_no_contact_fine.pt" \
         "assets/models/g1/mirrm/mirrorman_mimicnow.pt" "assets/models/g1/mirrm/mirrorman_mimicnow_traj.pt" \
         "assets/models/g1/mirrm/bp_brplus_g1_head.pt"; do
    [[ -f "$f" ]] || fail "missing $f (did you run scripts/link_weights.sh for vision assets?)"
done
if ss -ltn | grep -q ":$PORT "; then fail "port $PORT is already in use"; fi
if [[ $CHECK_ONLY -eq 0 ]]; then
    ip link show "$MIRRORMAN_NET_IF" 2>/dev/null | grep -q "state UP" || fail "interface $MIRRORMAN_NET_IF is not UP"
    ping -c 1 -W 1 -I "$MIRRORMAN_NET_IF" "$ROBOT_IP" >/dev/null 2>&1 || fail "robot $ROBOT_IP unreachable on $MIRRORMAN_NET_IF"
fi

YOLO_ARGS=()
if [[ -n "$YOLO_TRT" && -f "$YOLO_TRT" ]]; then YOLO_ARGS=(--yolo "$YOLO_TRT"); fi

LOG_DIR="$ROOT/logs/mirrorman_real/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "[run] starting vision process (camera $CAMERA), log: $LOG_DIR/vision.log"
python -u scripts/run_mirrm_vision.py --camera "$CAMERA" --host 127.0.0.1 --port $PORT --policy-name mirrorman \
    --tram-root "$TRAM_ROOT" --vimo-ckpt "$VIMO_CKPT" --vimo-temporal-trt "$VIMO_TEMPORAL_TRT" \
    ${YOLO_ARGS[@]+"${YOLO_ARGS[@]}"} ${SHOW_ARGS[@]+"${SHOW_ARGS[@]}"} > "$LOG_DIR/vision.log" 2>&1 &
VPID=$!
cleanup() {
    if kill -0 "$VPID" 2>/dev/null; then kill "$VPID" 2>/dev/null || true; wait "$VPID" 2>/dev/null || true; fi
    echo "[run] vision process stopped; logs in $LOG_DIR"
}
trap cleanup EXIT

for _ in $(seq 1 900); do
    grep -q "waiting for the robot" "$LOG_DIR/vision.log" && break
    kill -0 "$VPID" 2>/dev/null || { tail -n 20 "$LOG_DIR/vision.log"; fail "vision process exited"; }
    sleep 1
done
grep -q "waiting for the robot" "$LOG_DIR/vision.log" || fail "vision process timed out"
echo "[run] vision process ready"

if [[ $CHECK_ONLY -eq 1 ]]; then
    echo "[run] --check: camera + vision models OK"
    if [[ ${#SHOW_ARGS[@]} -gt 0 ]]; then read -r -p "[run] press Enter to close " _; fi
    exit 0
fi

cat <<EOF

============================================================
 Robot pipeline: $CFG  (net_if $MIRRORMAN_NET_IF)
 Unitree remote after 6 s PD prepare:
   Select = AMO locomotion (default)
   Start  = MirrorMan full (mirrorman, with onboard IMU yaw & root feedback)
   X      = MirrorMan w/o IMU feedback (mirrorman_no_imu_fb)
   Y      = MirrorMan w/o contact, fine upper-limb & IMU feedback (mirrorman_no_contact_fine)
   B      = MirrorMan-MimicNow (mirrorman_mimicnow, from-scratch closed-loop with 4-foot contact IMU odometry)
   A      = Shutdown / damping
============================================================
EOF
read -r -p "Robot on the gantry and ready? type y to start: " ans
[[ "$ans" == "y" ]] || fail "aborted by user"
python -u scripts/run_pipeline.py -c "$CFG" 2>&1 | tee "$LOG_DIR/robot.log"
