#!/usr/bin/env bash
# Vision machine of the REMOTE MirrorMan setup (motion control on the robot, video processing here): starts the vision process
# (camera, 127.0.0.1 only) and the latent server (scripts/run_mirrm_latent_server.py), which streams the visual latent of every
# control step to the robot over the wired link or Wi-Fi. Run it in the vision environment (requirements-vision.txt).
#
#   bash scripts/run_mirrm_latent_local.sh                    # latent server on all interfaces, port 29720
#   bash scripts/run_mirrm_latent_local.sh --show             # with the camera window
#   bash scripts/run_mirrm_latent_local.sh --host 192.168.2.25 --port 29720   # bind one address only
#   bash scripts/run_mirrm_latent_local.sh --video /path/1.mp4                 # a video file instead of the camera (tests)
# Then on the robot PC (G1 PC2):
#   python scripts/run_mirrm_onboard.py --latent-host <this machine's IP on the robot's network> [--latent-margin-ms 30]
# Env overrides: CAMERA (index, default 0), VIMO_TEMPORAL_TRT (none | auto | engine path; auto for laptop GPUs, needs onnx,
# onnxruntime, onnxconverter-common), YOLO_TRT (TensorRT engine from scripts/export_yolo_trt.py), MIRRORMAN_TRAM_ROOT,
# MIRRORMAN_VIMO_CKPT (default: the weights package, see README). Logs: logs/mirrorman_remote/<time>/{vision,latent}.log.
# Ctrl+C stops both processes.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
set -euo pipefail

CAMERA=${CAMERA:-0}
VIMO_TEMPORAL_TRT=${VIMO_TEMPORAL_TRT:-none}
YOLO_TRT=${YOLO_TRT:-}
TRAM_ROOT=${MIRRORMAN_TRAM_ROOT:-$ROOT/third_party/tram}
VIMO_CKPT=${MIRRORMAN_VIMO_CKPT:-$ROOT/assets/vision/vimo_checkpoint.pth.tar}
HOST=0.0.0.0
PORT=29720
VISION_PORT=29710
SHOW_ARGS=()
SRC_ARGS=(--camera "$CAMERA")

fail() { echo "[remote] ERROR: $*" >&2; exit 1; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --show) SHOW_ARGS=(--show); shift ;;
        --video) SRC_ARGS=(--video "$2"); shift 2 ;;
        -h | --help) sed -n '2,15p' "$0"; exit 0 ;;
        *) fail "unknown option $1" ;;
    esac
done

# ------------------------------------------------------------ checks
if [[ ${#SHOW_ARGS[@]} -gt 0 && -z "${DISPLAY:-}" ]]; then fail "--show needs a display"; fi
if [[ ${SRC_ARGS[0]} == --camera ]]; then [[ -e /dev/video$CAMERA ]] || fail "camera /dev/video$CAMERA not found (camera plugged in?)"; fi
for f in "$TRAM_ROOT/lib/models/hmr_vimo.py" "$TRAM_ROOT/data/smpl/SMPL_NEUTRAL.pkl" "$VIMO_CKPT" \
         "assets/models/g1/mirrm/mirrorman.pt" "assets/models/g1/mirrm/mirrorman_no_imu_fb.pt" \
         "assets/models/g1/mirrm/mirrorman_no_contact_fine.pt" "assets/models/g1/mirrm/mirrorman_mimicnow.pt" \
         "assets/models/g1/mirrm/bp_brplus_g1_head.pt"; do
    [[ -f "$f" ]] || fail "missing $f (weights package linked? scripts/link_weights.sh, see README)"
done
for p in $VISION_PORT $PORT; do
    if ss -ltn | grep -q ":$p "; then
        holder=$(ss -ltnpH "sport = :$p" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
        fail "port $p is in use (a vision process / latent server is already running${holder:+: PID $holder, $(ps -o args= -p "$holder" | cut -c1-80)}); stop it: kill ${holder:-<pid>}"
    fi
done
YOLO_ARGS=()
if [[ -n "$YOLO_TRT" ]]; then [[ -f "$YOLO_TRT" ]] || fail "YOLO_TRT=$YOLO_TRT not found"; YOLO_ARGS=(--yolo "$YOLO_TRT"); fi

LOG_DIR="$ROOT/logs/mirrorman_remote/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
PIDS=()
cleanup() {
    # background jobs of a script ignore SIGINT (Ctrl+C), so they get SIGTERM; a second Ctrl+C or a closed terminal must not
    # cut this short (that left a latent server holding port 29720)
    trap '' INT TERM HUP
    for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for _ in $(seq 1 20); do
        alive=0
        for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
        [[ $alive -eq 0 ]] && break
        sleep 0.25
    done
    for pid in "${PIDS[@]}"; do kill -KILL "$pid" 2>/dev/null || true; done
    echo "[remote] stopped; logs in $LOG_DIR"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP  # run the cleanup above on Ctrl+C / kill / closing the terminal

# ------------------------------------------------------------ vision process (local only) + latent server
echo "[remote] starting the vision process (${SRC_ARGS[*]}), log: $LOG_DIR/vision.log"
python -u scripts/run_mirrm_vision.py "${SRC_ARGS[@]}" --host 127.0.0.1 --port $VISION_PORT --policy-name mirrorman \
    --tram-root "$TRAM_ROOT" --vimo-ckpt "$VIMO_CKPT" --vimo-temporal-trt "$VIMO_TEMPORAL_TRT" ${YOLO_ARGS[@]+"${YOLO_ARGS[@]}"} \
    ${SHOW_ARGS[@]+"${SHOW_ARGS[@]}"} > "$LOG_DIR/vision.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 900); do  # first start on a GPU: the TensorRT engines are built (minutes)
    grep -q "waiting for the robot" "$LOG_DIR/vision.log" && break
    kill -0 "${PIDS[0]}" 2>/dev/null || { tail -n 20 "$LOG_DIR/vision.log"; fail "vision process exited"; }
    sleep 1
done
grep -q "waiting for the robot" "$LOG_DIR/vision.log" || fail "vision process not ready"
python -u scripts/run_mirrm_latent_server.py --host "$HOST" --port "$PORT" --vision-port $VISION_PORT > "$LOG_DIR/latent.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 120); do
    grep -q "waiting for the robot" "$LOG_DIR/latent.log" && break
    kill -0 "${PIDS[1]}" 2>/dev/null || { tail -n 20 "$LOG_DIR/latent.log"; fail "latent server exited"; }
    sleep 1
done

cat <<EOF

============================================================
 MirrorMan remote vision ready: latent server on $HOST:$PORT
 This machine's addresses: $(ip -4 -br addr | awk '$1 != "lo" && $1 != "docker0" {print $1 "=" $3}' | tr '\n' ' ')
 On the robot PC (G1 PC2):
   python scripts/run_mirrm_onboard.py --latent-host <one of the addresses above>
 (Wi-Fi: add --latent-margin-ms 30). Ctrl+C here stops the vision process and the latent server.
============================================================
EOF
tail -n +1 -f "$LOG_DIR/latent.log" | grep --line-buffered "^\[latent\]"
