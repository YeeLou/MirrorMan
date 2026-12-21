"""Latent server of the remote MirrorMan policy (robojudo/policy/mirrm_latent_policy.py): runs on the vision machine next
to the unchanged vision process (scripts/run_mirrm_vision.py --policy-name mirrorman ...), reads its features as
the wired robot side does (StreamSource over localhost TCP, same delay_s / window offsets), and streams per control step
the visual latent h_k = the actor's visual branch (head -> rnorm -> rproj) of the step's window to the robot.

    python scripts/run_mirrm_vision.py --policy-name mirrorman --camera 0 ...        # vision process (port 29710)
    python scripts/run_mirrm_latent_server.py --host 0.0.0.0                          # this server (port 29720)
    # robot (G1 PC2): python scripts/run_mirrm_onboard.py --latent-host <this machine's IP>

One robot session at a time (the newest connection wins, as the vision process): each session asks the vision process for
a new video session (camera: keeps running, video file: restarts). Serves all MirrorMan policies (mirrorman, mirrorman_no_imu_fb); the robot
names its policy and the sha256 of its weights, which must match the local file.
"""

from __future__ import annotations

import argparse
import select
import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robojudo.policy.mirrm_latent_policy import DEFAULT_PORT, FLAG_END, HELLO, MAGIC, MSG, PROTO, ActorSplit, policy_sha, tail_dim_of  # noqa: E402
from robojudo.policy.mirrm_policy import StreamSource  # noqa: E402
from robojudo.policy.mirrm_root import ROOT as ROOT_BLOCK, pack_root  # noqa: E402

MODELS = ROOT / "assets/models/g1/mirrm"


class Encoder:
    """Visual branch of one MirrorMan policy + its window geometry (from the export json)."""

    def __init__(self, name: str, dev: str):
        meta = json.loads((MODELS / f"{name}.json").read_text())
        if meta["video"].get("feature", "") != "bp":
            raise ValueError(f"{name} is not a MirrorMan (VIMO feature) export")
        self.name, self.dev = name, dev
        self.offsets = [int(o) for o in meta["video"]["window_offsets_control_steps"]]
        self.ratio = float(meta["video"]["fps"]) * float(meta["control_dt"])
        self.fdim = int(meta["video"]["feature_dim"])
        self.heading_body = meta.get("heading", {}).get("body", "torso_link")
        model = torch.jit.load(str(MODELS / f"{name}.pt"), map_location=dev).eval()
        hist = int(meta["obs"]["history_length"])
        self.root = meta.get("root_feedback") is not None  # root-position feedback export: the robot asks for ROOT blocks
        self.split = ActorSplit(model, len(self.offsets), self.fdim, sum(d for _, d in meta["obs"]["terms"]) * hist, hist, tail_dim_of(meta))
        self.split.check()
        self.sha = policy_sha(str(MODELS / f"{name}.pt"))

    def frames(self, k: int, last: int) -> list[int]:
        """Video frames of control step k's window (as MirrmPolicy._window)."""
        return [min(max(int(round(self.ratio * (k + 1 + o))), 0), last) for o in self.offsets]

    @torch.no_grad()
    def __call__(self, rows: list[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(np.concatenate(rows)[None].astype(np.float32)).to(self.dev)
        return self.split.encode(x)[0].float().cpu().numpy()


def read_request(conn) -> dict:
    conn.settimeout(10.0)
    if conn.recv(1) != b"S":
        raise ConnectionError("no start byte")
    (n,) = struct.unpack("<H", conn.recv(2))
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed during the request")
        buf += chunk
    conn.settimeout(None)
    return json.loads(buf.decode())


def session(conn, enc: Encoder, args, stop: threading.Event, stats: dict, root: bool = False, yaw_fb_k: int = 0) -> None:
    """One robot session: a new video session with the vision process, then h_k per control step until the video ends,
    the robot disconnects or a newer session takes over. root: + per step the person's position of step k's offset-0 frame
    and the newest robot fix (the vision process tracks the robot's AprilTags)."""
    src = StreamSource(args.vision_host, args.vision_port, 10.0, args.delay_s, enc.heading_body, enc.fdim, root=root)
    src.connect()
    src.start()
    t_wait, t_note = time.time(), time.time()
    # as the wired robot side: wait for the first processed frame as long as it takes (the vision process sends nothing until
    # YOLO finds a person in view), until the robot disconnects or a newer session takes over
    while not src.ready():
        if stop.is_set():
            raise ConnectionError("a newer session took over")
        if src.ended:
            raise ConnectionError("the vision process ended the video session")
        r, _, _ = select.select([conn], [], [], 0)
        if r and not conn.recv(1, socket.MSG_PEEK):
            raise ConnectionError("the robot disconnected while waiting for the first frame")
        if time.time() - t_note > 5.0:
            print(f"[latent] {enc.name}: no frame yet after {time.time() - t_wait:.0f} s (nobody in the camera view?)", flush=True)
            t_note = time.time()
        time.sleep(0.005)
    k_prev, n_sent, lags, enc_ms = None, 0, [], []
    last = src.frames() - 1
    print(f"[latent] {enc.name}: first frame after {time.time() - t_wait:.2f} s, BR heading {np.degrees(src.br_yaw0):.1f} deg", flush=True)
    try:
        while not stop.is_set():
            now = time.time()
            k = src.video_step(0)  # (now - t0 - delay_s) / 0.02 on this machine's clock, as the wired robot side
            if k != k_prev:
                fr = enc.frames(k, last)
                t = time.perf_counter()
                h = enc([src.get(f) for f in fr])
                enc_ms.append((time.perf_counter() - t) * 1000)
                with src.lock:
                    avail = [g for g in src.order if g <= fr[-1]]
                stale = float(fr[-1] - avail[-1]) if avail else 0.0
                lat = list(src.lat)
                vlat = float(np.median(lat[-30:]) * 1000) if lat else 0.0
                lag = (time.time() - (src.t0 + args.delay_s + 0.02 * k)) * 1000  # send time - nominal time of step k
                end = k >= 0 and src.done(k, max(enc.offsets))
                rb = b""
                if root:
                    fix = src.pop_fix()
                    f0 = min(max(int(round(enc.ratio * (k + 1))), 0), last)  # step k's offset-0 frame (MirrmPolicy._root_inputs)
                    rb = pack_root(src.person(f0), None if fix is None else fix[1:], 0.0 if fix is None else time.time() - fix[0])
                yb = b""
                if yaw_fb_k > 0:
                    dh = src.get_dh_window(fr)
                    dh_arr = np.zeros(yaw_fb_k, np.float32) if dh is None else dh.astype(np.float32)
                    yb = dh_arr.tobytes()
                conn.sendall(MSG.pack(k, FLAG_END if end else 0, src.br_yaw0, lag, vlat, stale) + h.astype(np.float32).tobytes() + rb + yb)
                lags.append(lag)
                n_sent += 1
                k_prev = k
                if end:
                    break
            # next control step boundary on this clock (0.5 ms early: sending is ~0.1 ms)
            t_next = src.t0 + args.delay_s + 0.02 * ((k if k is not None else 0) + 1)
            time.sleep(max(0.0, min(0.02, t_next - time.time() - 0.0005)))
            while time.time() < t_next:
                pass
    finally:  # also when the robot disconnects (switch away, Ctrl+C): print the session's timing
        src.close()
        if lags:
            stats.update(sent=n_sent, lag_ms_p50=float(np.median(lags)), lag_ms_p99=float(np.percentile(lags, 99)),
                         encode_ms_p50=float(np.median(enc_ms)), encode_ms_p99=float(np.percentile(enc_ms, 99)))
            print(f"[latent] session end: {n_sent} latents, send lag behind the nominal step time median {stats['lag_ms_p50']:.2f} "
                  f"ms p99 {stats['lag_ms_p99']:.2f} ms, encode median {stats['encode_ms_p50']:.2f} ms p99 {stats['encode_ms_p99']:.2f} ms",
                  flush=True)


def _discover_policies() -> list[str]:
    names = []
    for jf in sorted(MODELS.glob("*.json")):
        if jf.name.endswith("_vision.json") or jf.name.startswith("camera_"):
            continue
        try:
            meta = json.loads(jf.read_text())
        except Exception:
            continue
        if meta.get("video", {}).get("feature") == "bp" and (MODELS / f"{jf.stem}.pt").exists():
            names.append(jf.stem)
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0", help="address the robot connects to (default: all interfaces)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--vision-host", default="127.0.0.1")
    ap.add_argument("--vision-port", type=int, default=29710)
    ap.add_argument("--delay-s", type=float, default=0.26, help="imitation delay (as MirrmPolicyCfg.delay_s)")
    ap.add_argument("--policies", default="auto", help="comma-separated policy names, or 'auto' to serve all exports in assets/models/g1/mirrm/")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    p_list = _discover_policies() if a.policies == "auto" else [x.strip() for x in a.policies.split(",") if x.strip()]
    encs = {n: Encoder(n, a.device) for n in p_list}
    for e in encs.values():  # warm-up
        e([np.zeros(e.fdim, np.float32)] * len(e.offsets))
    print(f"[latent] policies {list(encs)} on {a.device}; vision process {a.vision_host}:{a.vision_port}", flush=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.host, a.port))
    srv.listen(2)
    current = None
    while True:
        print(f"[latent] waiting for the robot on {a.host}:{a.port}", flush=True)
        conn, peer = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            req = read_request(conn)
        except (OSError, ConnectionError, ValueError, struct.error):
            conn.close()  # e.g. the robot checking that the server is up
            continue
        enc = encs.get(req.get("policy"))
        yaw_fb_k = int(req.get("yaw_fb", 0) or 0)
        err = ""
        if req.get("proto") != PROTO:
            err = f"protocol {req.get('proto')} != {PROTO}"
        elif enc is None:
            err = f"policy {req.get('policy')!r} not served (have {list(encs)})"
        elif req.get("sha256") != enc.sha:
            err = f"{enc.name}: robot weights {req.get('sha256')} != server weights {enc.sha} (same commit on both machines?)"
        elif yaw_fb_k not in (0, len(enc.offsets)):
            err = f"{enc.name}: yaw_fb window {yaw_fb_k} != {len(enc.offsets)}"
        e = err.encode()
        conn.sendall(HELLO.pack(MAGIC, 0 if err else 1, len(e), enc.split.h_dim if enc else 0) + e)
        if err:
            print(f"[latent] refused {peer}: {err}", flush=True)
            conn.close()
            continue
        if current is not None:  # a newer session takes over
            th, stop, old = current
            stop.set()
            try:
                old.close()
            except OSError:
                pass
            th.join(timeout=5.0)
        print(f"[latent] session {enc.name} from {peer}", flush=True)
        stop = threading.Event()

        root = bool(req.get("root", False))

        def run(conn=conn, enc=enc, stop=stop, root=root, yaw_fb_k=yaw_fb_k):
            try:
                session(conn, enc, a, stop, {}, root, yaw_fb_k=yaw_fb_k)
            except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError) as ex:
                print(f"[latent] session ended: {type(ex).__name__}: {ex}", flush=True)
            finally:
                try:
                    conn.sendall(
                        MSG.pack(-1, FLAG_END, 0.0, 0.0, 0.0, 0.0)
                        + bytes(4 * enc.split.h_dim)
                        + (bytes(ROOT_BLOCK.size) if root else b"")
                        + (bytes(4 * yaw_fb_k) if yaw_fb_k > 0 else b"")
                    )
                    conn.close()
                except OSError:
                    pass

        th = threading.Thread(target=run, daemon=True)
        th.start()
        current = (th, stop, conn)


if __name__ == "__main__":
    main()
