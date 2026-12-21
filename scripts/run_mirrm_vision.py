"""Vision process of MirrorMan: camera / video -> causal VIMO features (1556-d per frame), streamed over TCP.

Runs on a CUDA machine (torch, ultralytics, einops, timm, yacs, smplx; TensorRT optional); the robot-side RoboJuDo process
connects to it (MirrmPolicyCfg.vision_host / vision_port). All vision models are frozen:
    YOLO11s person box (every --yolo-every processed frames, box held in between)
    -> 256 x 256 crop on the half-resolution frame (BeyondRetarget's crop, as the training features)
    -> TRAM's VIMO: ViT-H backbone (TensorRT fp16 engine, built automatically on the first start; PyTorch fp16 without
       TensorRT) + temporal part on the window of the last 16 processed frames (CUDA graph)
    -> per frame [h6 1024 | motion hidden 384 | pose / shape condition 148] and BRplus' torso heading of the frame
       (only the first one is used by the policy: first-frame heading alignment), see scripts/mirrm_bp_vision.py

One worker processes a frame at a time and, when free, takes the newest captured frame; skipped frames hold the last
feature (the training augmentation models exactly this). Every robot connection that sends the start byte is one
session: the video file restarts from --start-s (the camera keeps running); a new session stops the running one.
Serves until killed.

    # video file played in real time (sim tests)
    python scripts/run_mirrm_vision.py --video /path/1.mp4 --start-s 0 --dur-s 60
    # live camera (real robot)
    python scripts/run_mirrm_vision.py --camera 0 --host 0.0.0.0
    # ... with a camera window (preview between sessions, person box / crop / latency during a session)
    python scripts/run_mirrm_vision.py --camera 0 --show

Camera. No calibration is needed for a static, roughly level camera: VIMO's box condition uses focal = image diagonal and
principal point = image centre (the convention of the training features; on MotionPRO the calibrated focal gives the
same result), and no extrinsics are estimated -- the heading is aligned at the first frame and the camera position never
enters. Options: --camera-json (resolution, intrinsics, tilt; default: the Azure Kinect at 1280 x 720), --focal-mode
calibrated / --focal / --principal, and --cam-pitch-deg / --cam-roll-deg for a clearly tilted camera (the tilt only
changes the person's first-frame heading: 10 deg of pitch -> median 0.1 deg).

Protocol (little endian): the robot connects and later sends one byte b"S" to start the video; then the server sends
hello (float64 t0 = capture time of frame 0 (0.1 s after the start byte) in the server's wall clock, float64 fps,
int32 n_frames, -1 for a camera), then per processed frame (int32 frame, float64 capture time, float64 send time,
float32 torso yaw (twice: torso / pelvis slot of the protocol), 1556 x float16 features); frame = -1 ends the stream.
Start byte b"R" (policies with root-position feedback, robojudo/policy/mirrm_root.py): the same, and every frame's features
are followed by a ROOT block containing the person's position in the gravity-aligned camera frame (VIMO's translation at
the calibrated intrinsics of --camera-json).

The robot side uses its own wall clock against t0, so both processes must share a synchronised clock (same machine,
or NTP / PTP).
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "assets/models/g1/mirrm"
HELLO = struct.Struct("<ddi")
HEAD = struct.Struct("<iddff")
FEAT_DIM = 1556


def _path(p: str) -> str:
    """Paths in the vision json are relative to the deployment root (deploy/), absolute ones are kept."""
    return p if not p or Path(p).is_absolute() else str(ROOT / p)

# ---------------------------------------------------------------- crop (as in BeyondRetarget's prepare_crops)
def crop(frame_half_rgb: np.ndarray, xyxy_full: np.ndarray, size: int = 256) -> np.ndarray:
    cx, cy = (xyxy_full[:2] + xyxy_full[2:]) * 0.5
    w, h = xyxy_full[2:] - xyxy_full[:2]
    extent = max(h, w / 0.75) * 1.2
    cx, cy, extent = cx * 0.5, cy * 0.5, extent * 0.5  # half-resolution frame
    image = frame_half_rgb
    blur = extent / size / 2.0
    if blur > 1.1:
        image = cv2.GaussianBlur(image, (5, 5), (blur - 1.0) / 2.0)
    c = np.array([cx, cy], np.float32)
    half = extent / 2.0
    a = np.empty((3, 2), np.float32)
    a[0], a[1], a[2] = c - half, c.astype(np.float64) + [half, -half], c
    e = float(size - 1)
    m = cv2.getAffineTransform(a, np.array([[0, 0], [e, 0], [e / 2, e / 2]], np.float32))
    return cv2.warpAffine(image, m, (size, size), flags=cv2.INTER_LINEAR)


def _root_protocol():
    """(ROOT struct, pack_root) of robojudo/policy/mirrm_root.py, loaded by path: the vision environment needs no RoboJuDo."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("mirrm_root", ROOT / "robojudo/policy/mirrm_root.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("mirrm_root", m)  # dataclasses look the module up
    spec.loader.exec_module(m)
    return m.ROOT, m.pack_root


def _timed(fn, *a):
    t = time.perf_counter()
    r = fn(*a)
    return r, time.perf_counter() - t


# ---------------------------------------------------------------- camera window (--show)
class Viewer:
    """Camera window, drawn in its own thread: the processing loop only hands over references (``publish``).
    Between robot sessions (live camera) this thread reads the camera itself and shows a preview with the YOLO
    person box, to check the framing; during a session it shows the frames the worker processed, the person box
    used, the crop (top right) and the capture -> send latency. q / Esc closes the window only."""

    WIN = "MirrorMan vision"

    def __init__(self, cap, yolo, live: bool, width: int = 960):
        self.cap, self.yolo, self.live, self.width = cap, yolo, live, width
        self.lock = threading.Lock()  # held by this thread while it reads the camera / runs YOLO for the preview
        self.preview = live
        self.token = 0
        self.state = None  # (frame BGR, person box, crop RGB, frame index, latency ms) from the worker
        self.t_pub: deque[float] = deque(maxlen=30)
        self.closed = False
        threading.Thread(target=self._loop, daemon=True).start()

    def begin_session(self) -> int:
        """Stop the preview (after this returns the camera is not read here any more); returns the session token."""
        with self.lock:
            self.preview = False
            self.token += 1
            self.state = None
            self.t_pub.clear()
            return self.token

    def end_session(self, token: int) -> None:
        with self.lock:
            if token == self.token:  # not taken over by a newer session
                self.preview = self.live
                self.state = None

    def publish(self, frame, box, patch, i: int, lat_ms: float | None) -> None:
        self.state = (frame, None if box is None else box.copy(), patch, i, lat_ms)
        self.t_pub.append(time.time())

    @staticmethod
    def _at_edge(box, shape, margin: int = 4) -> bool:
        """Person box touching the frame border: the body is probably cut off (the policy needs the whole body)."""
        h, w = shape[:2]
        x1, y1, x2, y2 = box
        return x1 <= margin or y1 <= margin or x2 >= w - 1 - margin or y2 >= h - 1 - margin

    def _draw(self, img, box, patch, lines, color):
        s = self.width / img.shape[1]
        out = cv2.resize(img, (self.width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        if box is not None:
            x1, y1, x2, y2 = (np.asarray(box) * s).astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        if patch is not None:
            k = min(192, out.shape[0] // 2)
            out[:k, -k:] = cv2.resize(np.ascontiguousarray(patch[:, :, ::-1]), (k, k))
        for j, t in enumerate(lines):
            org = (10, 28 + 26 * j)
            cv2.putText(out, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        return out

    def _loop(self):
        green, yellow, red = (0, 220, 0), (0, 220, 255), (0, 0, 255)
        n, box, shown = 0, None, False
        while not self.closed:
            out = None
            with self.lock:
                preview, token = self.preview, self.token
                if preview:
                    ok, f = self.cap.read()
                    if ok:
                        if n % 3 == 0:
                            b = self.yolo.predict(f, device=0, half=True, classes=[0], conf=0.5, verbose=False)[0].boxes.xyxy.cpu().numpy()
                            box = b[np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))] if len(b) else None
                        n += 1
                        if box is None:
                            person, color = "person: NOT DETECTED", red
                        elif self._at_edge(box, f.shape):
                            person, color = "person: AT THE FRAME EDGE (whole body must be in view)", red
                        else:
                            person, color = "person: in view", yellow
                        lines = ["IDLE: waiting for the robot (Start / Y on the remote starts a session)", person]
                        out = self._draw(f, box, None, lines, color)
            if not preview:
                st, ts = self.state, list(self.t_pub)
                if st is None:
                    out = np.zeros((int(self.width * 9 / 16), self.width, 3), np.uint8)
                    out = self._draw(out, None, None, [f"SESSION {token}: waiting for the first frame"], yellow)
                else:
                    frame, b, patch, i, lat = st
                    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0
                    stalled = time.time() - ts[-1] > 0.5 if ts else True
                    if b is None:
                        lines, color = [f"SESSION {token}  frame {i}", "NO PERSON: nothing sent, the robot only holds the default pose"], red
                    else:
                        lines = [f"SESSION {token}  frame {i}  {fps:.1f} fps processed  latency {lat:.0f} ms"]
                        edge = self._at_edge(b, frame.shape)
                        color = red if stalled or edge else green
                        if stalled:
                            lines.append("STALLED: no processed frame for > 0.5 s")
                        if edge:
                            lines.append("person AT THE FRAME EDGE (whole body must be in view)")
                    out = self._draw(frame, b, patch, lines, color)
            if out is not None:
                cv2.imshow(self.WIN, out)
                shown = True
            key = cv2.waitKey(1 if preview else 30) & 0xFF
            if key in (ord("q"), 27) or (shown and cv2.getWindowProperty(self.WIN, cv2.WND_PROP_VISIBLE) < 1):
                with self.lock:
                    self.closed = True
                    self.preview = False
                cv2.destroyAllWindows()
                print("[vision] camera window closed (the vision process keeps running)", flush=True)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--video", help="video file, played in real time")
    src.add_argument("--camera", type=int, help="camera index (cv2.VideoCapture)")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--dur-s", type=float, default=1e9)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29710)
    ap.add_argument("--policy-name", default="mirrorman")
    ap.add_argument("--yolo", default="", help="YOLO weights (default: the path in <policy>_vision.json; downloaded if missing)")
    ap.add_argument("--yolo-every", type=int, default=3)
    ap.add_argument("--once", action="store_true", help="exit after one session (default: serve sessions until killed)")
    ap.add_argument("--show", action="store_true", help="camera window: preview between sessions, processed frames + person box + crop + latency in a session (q / Esc closes the window only)")
    ap.add_argument("--camera-json", default=str(MODELS / "camera_azure_kinect_1280x720.json"),
                    help="camera parameters (resolution, intrinsics, tilt); default: Azure Kinect 1280 x 720 (the MotionPRO camera)")
    ap.add_argument("--cam-width", type=int, default=0, help="live camera: capture width (default: the camera json's; -1 = leave the camera's own)")
    ap.add_argument("--cam-height", type=int, default=0, help="live camera: capture height (default: the camera json's)")
    ap.add_argument("--focal-mode", default="policy", choices=["policy", "calibrated", "diagonal"],
                    help="VIMO box condition: the camera json's calibrated intrinsics or TRAM's default (focal = image diagonal, principal = "
                         "centre); policy = <policy>_vision.json camera_defaults (diagonal, the convention of the training features)")
    ap.add_argument("--focal", type=float, default=None, help="focal length [px], overrides --focal-mode")
    ap.add_argument("--principal", type=float, nargs=2, default=None, help="principal point cx cy [px], overrides --focal-mode")
    ap.add_argument("--cam-pitch-deg", type=float, default=None, help="camera pitch, + = looking down (default: the camera json's); only for the first-frame heading")
    ap.add_argument("--cam-roll-deg", type=float, default=None, help="camera roll about the optical axis (default: the camera json's)")
    ap.add_argument("--vimo-trt", default=None, help="TensorRT engine of VIMO's ViT-H backbone: a path, 'auto' (default: cache dir, per GPU model / "
                    "TensorRT version, built from the loaded weights on the first start) or 'none' (PyTorch fp16)")
    ap.add_argument("--no-cuda-graph", action="store_true", help="run VIMO's temporal part eagerly (default: replayed as a CUDA graph)")
    ap.add_argument("--vimo-temporal-trt", default="none", help="VIMO's temporal part (st_module + SMPL head + motion module) as a "
                    "TensorRT fp16 engine: a path, 'auto' (cache dir as --vimo-trt, vimo_temporal_w16_fp16_trt<version>_<gpu>.engine, built on "
                    "the first start; for GPUs where the CUDA graph is too slow for 30 fps, e.g. a laptop RTX 2060) or 'none' (default: CUDA graph)")
    ap.add_argument("--tram-root", default=None, help="TRAM code with data/smpl (default: MIRRORMAN_TRAM_ROOT or tram_root in the vision json)")
    ap.add_argument("--vimo-ckpt", default=None, help="vimo_checkpoint.pth.tar (default: MIRRORMAN_VIMO_CKPT or vimo_checkpoint in the vision json)")
    args = ap.parse_args()

    vm = json.loads((MODELS / f"{args.policy_name}_vision.json").read_text())
    if vm.get("model") != "bp":
        raise SystemExit(f"{args.policy_name}_vision.json: this vision process serves MirrorMan (model = bp) only")
    camj = json.loads(Path(args.camera_json).read_text())
    from ultralytics import YOLO

    dev = "cuda"
    yp = _path(args.yolo or vm["yolo"])
    yolo = YOLO(yp if Path(yp).exists() else "yolo11s.pt")  # missing: ultralytics downloads the official yolo11s.pt

    live = args.camera is not None
    cap = cv2.VideoCapture(args.camera if live else args.video)
    fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if not live else 30.0
    first = 0
    if live:
        cap.set(cv2.CAP_PROP_FPS, 30)
        cw, ch = (args.cam_width, args.cam_height) if args.cam_width else tuple(camj["resolution"])
        if cw > 0 and ch > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cw)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ch)
        n = -1
    else:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        first = int(args.start_s * fps)
        n = int(min(args.dur_s * fps, total - first))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    ok, frame0 = cap.read()
    if not ok:
        raise RuntimeError("no frame from the video source")
    if not live:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    from mirrm_bp_vision import BPFeaturizer, camera_tilt, vimo_engine_path, vimo_temporal_engine_path

    hh, ww = frame0.shape[:2]
    mode = vm.get("camera_defaults", {}).get("focal", "calibrated") if args.focal_mode == "policy" else args.focal_mode
    sx, sy = ww / camj["resolution"][0], hh / camj["resolution"][1]  # the calibration scaled to the frame size
    if mode == "calibrated":
        focal, principal = camj["fx"] * sx, (camj["cx"] * sx, camj["cy"] * sy)
    else:  # TRAM's default
        focal, principal = float(np.hypot(ww, hh)), (ww / 2.0, hh / 2.0)
    focal = args.focal or focal
    principal = tuple(args.principal) if args.principal else principal
    pitch = camj.get("pitch_down_deg", 0.0) if args.cam_pitch_deg is None else args.cam_pitch_deg
    roll = camj.get("roll_deg", 0.0) if args.cam_roll_deg is None else args.cam_roll_deg
    if mode == "calibrated" and (ww, hh) != tuple(camj["resolution"]):
        print(f"[vision] WARNING: frames are {ww} x {hh}, the camera json is for {camj['resolution']} (intrinsics scaled)", flush=True)
    eng = vimo_engine_path(args.vimo_trt or vm.get("vimo_backbone_engine", "auto"))  # built on the first start if missing
    teng = vimo_temporal_engine_path(args.vimo_temporal_trt)
    # the person's translation (root feedback) always at the calibrated intrinsics, whatever the box condition's focal
    K_cal = np.array([[camj["fx"] * sx, 0.0, camj["cx"] * sx], [0.0, camj["fy"] * sy, camj["cy"] * sy], [0.0, 0.0, 1.0]])
    tilt = camera_tilt(pitch, roll)
    bp = BPFeaturizer(vm, str(MODELS), focal, principal, tilt, dev, backbone_engine=eng, cuda_graph=not args.no_cuda_graph,
                      tram_root=args.tram_root, vimo_ckpt=args.vimo_ckpt, temporal_engine=teng,
                      trans_intrinsics=(float(K_cal[0, 0]), (float(K_cal[0, 2]), float(K_cal[1, 2]))))
    temporal = "TensorRT " + teng if teng else ("eager" if args.no_cuda_graph else "CUDA graph")
    print(f"[vision] VIMO backbone: {'TensorRT ' + eng if eng else 'PyTorch fp16'}; temporal part: {temporal}", flush=True)
    print(f"[vision] VIMO {bp.vimo_ckpt}; box condition: {mode} focal {focal:.1f} px, principal "
          f"({principal[0]:.1f}, {principal[1]:.1f}); camera pitch {pitch} roll {roll} deg ({Path(args.camera_json).name})", flush=True)
    with torch.no_grad():  # warm up the GPU paths
        for _ in range(10):
            yolo.predict(frame0, device=0, half=True, classes=[0], conf=0.5, verbose=False)
            bp(np.zeros((256, 256, 3), np.uint8), (frame0.shape[1] / 2, frame0.shape[0] / 2), 400.0)
    torch.cuda.synchronize()
    viewer = Viewer(cap, yolo, live) if args.show else None

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    session = 0
    current = None  # (thread, stop event, conn) of the running session
    while True:  # every robot connection that sends the start byte is a new session; the newest one wins
        print(f"[vision] {'camera ' + str(args.camera) if live else f'{n} frames of {args.video}'}, waiting for the robot on {args.host}:{args.port}", flush=True)
        conn, peer = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(10.0)
        try:
            start = conn.recv(1)
        except OSError:
            start = b""
        if start not in (b"S", b"R"):  # e.g. the robot side checking that the vision process is up
            conn.close()
            continue
        conn.settimeout(None)
        if current is not None:  # a new session takes over: stop the running one
            th, stop, old = current
            stop.set()
            try:
                old.close()
            except OSError:
                pass
            th.join(timeout=5.0)
        print(f"[vision] session {session} from {peer}", flush=True)
        view = (viewer, viewer.begin_session()) if viewer is not None else None  # the preview stops reading the camera
        if not live:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        stop = threading.Event()
        th = threading.Thread(target=serve, args=(conn, cap, live, fps, n, yolo, bp, args.yolo_every, stop, view, start == b"R"),
                              daemon=True)
        th.start()
        current = (th, stop, conn)
        session += 1
        if args.once:
            th.join()
            break


def serve(conn, cap, live, fps, n, yolo, bp, yolo_every, stop_session: threading.Event, view=None, root: bool = False) -> None:
    ROOT_BLOCK, pack_root = _root_protocol()

    viewer, token = view if view is not None else (None, 0)
    bp.reset()  # a new session: the causal window starts again at its first processed frame
    t0 = time.time() + 0.1  # frame 0 is captured 0.1 s after the start command
    conn.sendall(HELLO.pack(t0, fps, n))

    # camera thread: frame k is published at its capture time (newest frame wins)
    latest = {"k": -1, "frame": None, "t": 0.0}
    cond = threading.Condition()
    stop = threading.Event()

    def camera():
        k = 0
        while not stop.is_set() and (live or k < n):
            if live:
                ok, f = cap.read()
                t = time.time()
                if t < t0:
                    continue
                k = int(round((t - t0) * fps))
            else:
                ok, f = cap.read()
                while time.time() < t0 + k / fps:
                    time.sleep(0.0005)
                t = t0 + k / fps
            with cond:
                if ok:
                    latest["k"], latest["frame"], latest["t"] = k, f, t
                cond.notify()
            if not live:
                k += 1
        with cond:
            latest["end"] = True
            cond.notify()

    cam = threading.Thread(target=camera, daemon=True)
    cam.start()
    last_box, n_proc, i = None, 0, 0
    lat, stage = [], []
    torch.cuda.reset_peak_memory_stats()
    try:
        while (live or i < n) and not stop_session.is_set():
            with cond:
                while latest["k"] < i and not latest.get("end") and not stop_session.is_set():
                    cond.wait(timeout=0.1)
                if latest["k"] < i:
                    break
                newest, frame, t_cap = latest["k"], latest["frame"], latest["t"]
            i = newest  # skipped frames: the robot side holds the last feature
            tt = [time.time()]  # stage timing: start, YOLO, crop, features (GPU synchronised), send
            if last_box is None or n_proc % yolo_every == 0:
                r = yolo.predict(frame, device=0, half=True, classes=[0], conf=0.5, verbose=False)[0]
                if len(r.boxes):
                    b = r.boxes.xyxy.cpu().numpy()
                    last_box = b[np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))]
            if last_box is None:  # nobody in view yet
                if viewer is not None:
                    viewer.publish(frame, None, None, i, None)
                i += 1
                continue
            n_proc += 1
            tt.append(time.time())
            half = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            c = crop(np.ascontiguousarray(half), last_box)
            tt.append(time.time())
            centre = (last_box[:2] + last_box[2:]) * 0.5  # full resolution, as crop()
            wh = last_box[2:] - last_box[:2]
            e, yaw = bp(c, centre, max(wh[1], wh[0] / 0.75) * 1.2)  # returns numpy: GPU work done
            tt.append(time.time())
            now = time.time()
            rb = pack_root(bp.person_G, None, now - t_cap) if root else b""
            conn.sendall(HEAD.pack(i, t_cap, now, yaw, bp.human_yaw) + e.astype(np.float16).tobytes() + rb)
            tt.append(time.time())
            stage.append(np.diff(tt) * 1000)
            lat.append((now - t_cap) * 1000)
            if viewer is not None:
                viewer.publish(frame, last_box, c, i, lat[-1])
            i += 1
    except (BrokenPipeError, ConnectionResetError, OSError):
        print("[vision] robot disconnected", flush=True)
    finally:
        stop.set()
        cam.join(timeout=1.0)
        if viewer is not None:
            viewer.end_session(token)  # live camera: back to the preview
        try:
            conn.sendall(HEAD.pack(-1, 0.0, 0.0, 0.0, 0.0) + bytes(2 * FEAT_DIM) + (bytes(ROOT_BLOCK.size) if root else b""))
            conn.close()
        except OSError:
            pass
    if lat:
        lat = np.array(lat)
        print(f"[vision] session end: processed {len(lat)} frames, capture -> send latency median {np.median(lat):.1f} ms p95 {np.percentile(lat, 95):.1f} ms max {lat.max():.1f} ms", flush=True)
        st = np.array(stage)
        if len(st):
            names = ("YOLO (every --yolo-every)", "resize + crop", "features (GPU)", "send")
            print("[vision] per processed frame, median / p95 ms: " + ", ".join(f"{n} {np.median(st[:, j]):.1f} / {np.percentile(st[:, j], 95):.1f}" for j, n in enumerate(names))
                  + f"; total {np.median(st.sum(1)):.1f} / {np.percentile(st.sum(1), 95):.1f}", flush=True)
        print(f"[vision] GPU memory (this process, torch): peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
