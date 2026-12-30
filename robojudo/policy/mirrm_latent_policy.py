"""Remote (split) version of the MirrorMan policies (mirrorman, mirrorman_no_imu_fb, mirrorman_no_contact_fine, mirrorman_mimicnow): the motion control runs on the robot,
the video processing on a GPU machine, connected by one TCP stream (wired or Wi-Fi) of visual latents. The wired version
(MirrmPolicy + scripts/run_mirrm_vision.py) is unchanged.

The exported MirrorMan actor is (TorchScript, see MirrmPolicy):
    p = prop(normalise(proprioception history))                                   # robot state
    h = flatten(rproj(rnorm(head(window))))      window = 6 frames x 1556 VIMO features
    z = tanh(rmlp([h | heading]))                                                 # 32-d latent
    action = dec([z | p])
The visual branch (head / rnorm / rproj) is per frame and does not see the robot, so it runs on the GPU machine
(scripts/run_mirrm_latent_server.py, with the same TorchScript): per control step k it builds the window exactly as the wired
policy does (same delay_s / offsets, on the vision machine's clock) and sends h_k (6 x 256 = 1536 floats, fp32). The robot
(this policy) runs the rest each control step with its own state: heading from its torso yaw, rmlp -> z, decoder -> action.
Same numbers as the wired policy; one-way stream (the robot sends only the start request), no clock synchronisation: the
robot uses the newest h it has (the vision machine sends h_k at its step k's time, ~1 ms over Ethernet).

Protocol (little endian), robot -> server: b"S" + uint16 n + n bytes of json {"proto": 1, "policy": name, "sha256": first 16
hex of the policy .pt}; server -> robot: HELLO (4s magic b"RSL1", uint8 ok, uint16 error length, int32 h_dim) + error text,
then per control step MSG (int32 k, int32 flags (1 = end of the video), float32 heading of the person in the first frame
[rad], float32 lag [ms] = send time - nominal time of step k, float32 vision latency [ms] (median capture -> received at the
server), float32 staleness [frames] of the newest window frame) + h_dim float32.
Root-feedback exports (meta "root_feedback", robojudo/policy/mirrm_root.py): the request json has "root": true and every
MSG + h is followed by a ROOT block (the person's position of step k's offset-0 window frame, the newest robot fix not
sent yet with its age).
"""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from robojudo.policy import policy_registry
from robojudo.policy.mirrm_policy import MirrmPolicy
from robojudo.policy.mirrm_root import ROOT, unpack_root
from robojudo.tools.trt_runtime import TRTRunner, build_or_load_trt_runner, should_use_trt, trt_device_tag

logger = logging.getLogger(__name__)

PROTO = 1
MAGIC = b"RSL1"
HELLO = struct.Struct("<4sBHi")
MSG = struct.Struct("<iiffff")
FLAG_END = 1
DEFAULT_PORT = 29720


def policy_sha(path: str) -> str:
    """First 16 hex digits of the sha256 of the policy TorchScript: both ends must run the same weights."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class _ActFromHExport(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, proprio: torch.Tensor, h: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        return self.m.act_from_h(proprio, h, tail)


class _ActLegacyExport(torch.nn.Module):
    def __init__(self, m, hist: int):
        super().__init__()
        self.m = m
        self.hist = int(hist)

    def forward(self, proprio: torch.Tensor, h: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        o = proprio[:, self.m.idx].reshape(-1, self.hist, proprio.shape[1] // self.hist)
        p = self.m.prop(torch.flatten((o - self.m.mean) / self.m.std, -2))
        z = torch.tanh(self.m.rmlp(torch.cat([h, tail], -1)))
        return self.m.dec(torch.cat([z, p], -1))


class ActorSplit:
    """Encoder / actor split of an exported MirrorMan actor (TorchScript with head, rnorm, rproj, and either act_from_h or rmlp/prop/dec/idx/mean/std).
    encode: window (B, K * F) -> h (B, K * 256) [vision machine]; act: (proprio (B, 930), h, heading (B, 2)) -> raw action
    [robot]. act(encode(window)) is the exported forward (check())."""

    PARTS = ("head", "rnorm", "rproj", "rmlp", "prop", "dec", "idx", "mean", "std")
    SPLIT_PARTS = ("head", "rnorm", "rproj")

    def __init__(self, model, n_frames: int, feature_dim: int, proprio_dim: int = 930, history_length: int = 10, tail_dim: int = 2):
        req = self.SPLIT_PARTS if hasattr(model, "act_from_h") else self.PARTS
        missing = [p for p in req if not hasattr(model, p)]
        if missing:
            raise ValueError(f"not a MirrorMan actor (missing {missing}): the remote split supports MirrorMan policies")
        self.m, self.K, self.F, self.P, self.hist = model, n_frames, feature_dim, proprio_dim, history_length
        self.tail = tail_dim  # inputs after the window: heading (cos, sin), with root feedback [dp (2), cos, sin]
        self.h_dim = n_frames * int(model.rproj.weight.shape[0])
        self.trt_runner: TRTRunner | None = None

    def enable_trt(self, policy_name: str, sha: str) -> bool:
        """Build or load a cached IEEE-FP32 TensorRT GPU engine for the robot-side actor branch."""
        if self.trt_runner is not None:
            return True

        def _export_onnx(onnx_path: Path) -> None:
            dev = self.m.rproj.weight.device
            if dev.type != "cpu":
                self.m.cpu()
            try:
                wrapper = _ActFromHExport(self.m) if hasattr(self.m, "act_from_h") else _ActLegacyExport(self.m, self.hist)
                mod = torch.jit.script(wrapper).eval()
                dummy = (torch.zeros(1, self.P), torch.zeros(1, self.h_dim), torch.zeros(1, self.tail))
                torch.onnx.export(
                    mod,
                    dummy,
                    str(onnx_path),
                    input_names=["proprio", "h", "tail"],
                    output_names=["raw_action"],
                    opset_version=17,
                    dynamo=False,
                )
            finally:
                if dev.type != "cpu":
                    self.m.to(dev)

        probe = self.act(torch.zeros(1, self.P), torch.zeros(1, self.h_dim), torch.zeros(1, self.tail))
        act_dim = int(probe.shape[-1])
        runner = build_or_load_trt_runner(
            cache_prefix=f"bp_act_{policy_name}",
            weights_sha=sha,
            export_onnx_fn=_export_onnx,
            output_shapes={"raw_action": (1, act_dim)},
            fp16=False,
        )
        if runner is None:
            return False

        p_np = np.zeros((1, self.P), dtype=np.float32)
        h_np = np.zeros((1, self.h_dim), dtype=np.float32)
        t_np = np.zeros((1, self.tail), dtype=np.float32)
        t_np[0, -2] = 1.0
        ref = self.act(torch.from_numpy(p_np), torch.from_numpy(h_np), torch.from_numpy(t_np)).cpu().numpy()
        for _ in range(3):
            out = runner.run({"proprio": p_np, "h": h_np, "tail": t_np})["raw_action"]
        err = float(np.abs(out - ref).max())
        if not (np.all(np.isfinite(out)) and err < 1e-3):
            logger.warning(f"[MirrorMan-latent] {policy_name}: TensorRT parity check failed (max |da|={err:.2e}); using CPU")
            runner.close()
            return False
        self.trt_runner = runner
        logger.info(f"[MirrorMan-latent] {policy_name}: TensorRT GPU actor active ({trt_device_tag()}, max |d action| {err:.1e})")
        return True

    def act_np(self, proprio: np.ndarray, h: np.ndarray, tail: np.ndarray) -> np.ndarray:
        assert self.trt_runner is not None
        return self.trt_runner.run({"proprio": proprio, "h": h, "tail": tail})["raw_action"][0]

    @torch.no_grad()
    def encode(self, window: torch.Tensor) -> torch.Tensor:
        m = self.m
        return torch.flatten(m.rproj(m.rnorm(m.head(window.reshape(-1, self.K, self.F)))), -2)

    @torch.no_grad()
    def act(self, proprio: torch.Tensor, h: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
        """heading: the inputs after the window ((cos, sin), or [yaw_fb, dp, cos, sin] with feedback), as the exported forward."""
        m = self.m
        if hasattr(m, "act_from_h"):
            return m.act_from_h(proprio, h, heading)
        o = proprio[:, m.idx].reshape(-1, self.hist, proprio.shape[1] // self.hist)
        p = m.prop(torch.flatten((o - m.mean) / m.std, -2))
        z = torch.tanh(m.rmlp(torch.cat([h, heading], -1)))
        return m.dec(torch.cat([z, p], -1))

    @torch.no_grad()
    def check(self, n: int = 8, tol: float = 1e-4) -> float:
        """act(encode(window)) vs the exported forward on random inputs; raises if they differ."""
        g = torch.Generator().manual_seed(0)
        dev = self.m.rproj.weight.device
        # Traced leg_fk carries a CPU zero-buffer constant, so run the parity check on CPU and restore dev afterwards.
        check_on_cpu = hasattr(self.m, "leg_fk") and dev.type != "cpu"
        if check_on_cpu:
            self.m.cpu()
        try:
            run_dev = torch.device("cpu") if check_on_cpu else dev
            x = torch.randn(n, self.P + self.K * self.F + self.tail, generator=g).to(run_dev)
            x[:, -2:] = torch.nn.functional.normalize(x[:, -2:], dim=-1)
            full = self.m(x)
            split = self.act(x[:, : self.P], self.encode(x[:, self.P : -self.tail]), x[:, -self.tail :])
            err = float((full - split).abs().max())
        finally:
            if check_on_cpu:
                self.m.to(dev)
        if not err < tol:
            raise RuntimeError(f"actor split differs from the exported actor: max |d action| {err:.2e}")
        return err


class LatentSource:
    """Robot-side client of the latent server: a background thread receives (k, h_k); same interface as the wired policy's
    StreamSource (connect / start / video_step / get / ready / done / close), with h_k in place of the window."""

    def __init__(self, host: str, port: int, timeout_s: float, policy_name: str, sha: str, h_dim: int, margin_s: float = 0.005,
                 root: bool = False, yaw_fb_k: int = 0):
        self.addr, self.timeout_s = (host, port), timeout_s
        self.root = root  # root feedback: a ROOT block after every MSG + h
        self.yaw_fb_k = int(yaw_fb_k)  # yaw feedback: K float32 start-aligned human yaw deltas after ROOT
        self.dh_win: dict[int, np.ndarray] = {}
        self.person_xy: dict[int, np.ndarray] = {}
        self.fix, self.fix_new, self.n_fixes = None, False, 0
        self.policy_name, self.sha, self.h_dim = policy_name, sha, h_dim
        # step clock: the server sends h_k at its nominal time of step k; arrival(k) - 0.02 k (robot clock) is the server's
        # step-clock origin + the network delay. The minimum over the last ~2 s (the least delayed messages) + margin_s maps the
        # robot's wall clock to k, so k advances once per 20 ms whatever the network jitter (no clock synchronisation)
        self.margin_s = margin_s
        self.offsets_s: deque[float] = deque(maxlen=100)
        self.k_returned = None
        self.lock = threading.Lock()
        self.h: dict[int, np.ndarray] = {}
        self.order: deque[int] = deque()
        self.br_yaw0: float | None = None
        self.k_latest = -1
        self.ended = False
        self.error: str | None = None
        self.sock = None
        self.lat: deque[float] = deque(maxlen=3000)  # seconds, as StreamSource: vision latency reported by the server
        self.lag_ms: deque[float] = deque(maxlen=3000)
        self.stale: deque[float] = deque(maxlen=3000)
        self.gaps: deque[float] = deque(maxlen=3000)  # robot clock: time between two received messages
        self.n_msgs = 0

    def _open(self, timeout_s: float):
        t0 = time.time()
        t_end, t_note = t0 + timeout_s, t0
        while True:
            try:
                sock = socket.create_connection(self.addr, timeout=2.0)
                break
            except OSError:
                if time.time() > t_end:
                    raise TimeoutError(f"[MirrorMan-latent] no latent server at {self.addr} after {timeout_s:.0f} s "
                                       "(start scripts/run_mirrm_latent_local.sh on the vision machine, check the IP)")
                if time.time() - t_note > 5.0:
                    logger.warning(f"[MirrorMan-latent] waiting for the latent server at {self.addr} ({time.time() - t0:.0f} s; "
                                   "is scripts/run_mirrm_latent_local.sh running on the vision machine?)")
                    t_note = time.time()
                time.sleep(0.5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)
        return sock

    def connect(self):
        self._open(self.timeout_s).close()
        logger.info(f"[MirrorMan-latent] latent server reachable at {self.addr}")

    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def _recv(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("latent stream closed")
            buf += chunk
        return buf

    def _loop(self):
        try:
            self.sock = self._open(5.0)
            req = json.dumps(
                {
                    "proto": PROTO,
                    "policy": self.policy_name,
                    "sha256": self.sha,
                    **({"root": True} if self.root else {}),
                    **({"yaw_fb": self.yaw_fb_k} if self.yaw_fb_k > 0 else {}),
                }
            ).encode()
            self.sock.sendall(b"S" + struct.pack("<H", len(req)) + req)
            magic, ok, n_err, h_dim = HELLO.unpack(self._recv(HELLO.size))
            err = self._recv(n_err).decode() if n_err else ""
            if magic != MAGIC or not ok or h_dim != self.h_dim:
                raise ConnectionError(f"latent server refused the session: {err or (magic, ok, h_dim)} (expected h_dim {self.h_dim})")
            logger.info(f"[MirrorMan-latent] session started ({self.policy_name}, h {self.h_dim})")
            t_prev = None
            while True:
                k, flags, yaw0, lag, vlat, stale = MSG.unpack(self._recv(MSG.size))
                h = np.frombuffer(self._recv(4 * h_dim), dtype=np.float32).copy()
                rb = self._recv(ROOT.size) if self.root else None
                yb = np.frombuffer(self._recv(4 * self.yaw_fb_k), dtype=np.float32).copy() if self.yaw_fb_k > 0 else None
                now = time.time()
                if flags & FLAG_END:
                    break
                with self.lock:
                    self.h[k] = h
                    self.order.append(k)
                    if yb is not None:
                        self.dh_win[k] = yb.astype(np.float64)
                    if rb is not None:
                        person, fix, age = unpack_root(rb)
                        if person is not None:
                            self.person_xy[k] = person
                        if fix is not None:
                            self.fix, self.fix_new = (now - age, *fix), True
                            self.n_fixes += 1
                    while len(self.order) > 300:  # ~6 s
                        old = self.order.popleft()
                        self.h.pop(old, None)
                        self.dh_win.pop(old, None)
                        self.person_xy.pop(old, None)
                    if k < self.k_latest:  # a new step clock (should not happen within a session)
                        self.offsets_s.clear()
                    self.k_latest = k
                    self.offsets_s.append(now - 0.02 * k)
                    if self.br_yaw0 is None:
                        self.br_yaw0 = float(yaw0)
                if t_prev is not None:
                    self.gaps.append(now - t_prev)
                t_prev = now
                self.lat.append(vlat / 1000.0)
                self.lag_ms.append(lag)
                self.stale.append(stale)
                self.n_msgs += 1
        except (ConnectionError, OSError, TimeoutError) as e:
            self.error = str(e)
            logger.warning(f"[MirrorMan-latent] latent stream ended: {e}")
        self.ended = True

    def video_step(self, step_count: int) -> int:
        """Imitated control step on the robot's clock (see __init__), never ahead of the newest k received, never backwards."""
        with self.lock:
            if not self.offsets_s:
                return self.k_latest
            k = int(np.floor((time.time() - min(self.offsets_s) - self.margin_s) / 0.02))
            k = min(k, self.k_latest)
            if self.k_returned is not None:
                k = max(k, self.k_returned)
            self.k_returned = k
            return k

    def frames(self) -> int:
        return 1 << 30

    def get(self, k: int) -> np.ndarray | None:
        with self.lock:
            if k in self.h:
                return self.h[k]
            older = [g for g in self.order if g <= k]
            if older:
                return self.h[older[-1]]
            return self.h[self.order[0]] if self.order else None

    def person_k(self, k: int) -> np.ndarray | None:
        """The person's position (G) sent with step k (or the newest older one)."""
        with self.lock:
            if k in self.person_xy:
                return self.person_xy[k]
            older = [g for g in self.order if g <= k and g in self.person_xy]
            return self.person_xy[older[-1]] if older else None

    def dh_k(self, k: int) -> np.ndarray | None:
        """Start-aligned human yaw window (hy_win - hy0, shape (K,)) sent with step k (or newest older one)."""
        with self.lock:
            if k in self.dh_win:
                return self.dh_win[k]
            older = [g for g in self.order if g <= k and g in self.dh_win]
            return self.dh_win[older[-1]] if older else None

    def pop_fix(self):
        with self.lock:
            if not self.fix_new:
                return None
            self.fix_new = False
            return self.fix

    def ready(self) -> bool:
        with self.lock:
            return self.br_yaw0 is not None

    def wait_ready(self, timeout_s: float = 30.0) -> None:
        t_end = time.time() + timeout_s
        while not self.ready():
            if time.time() > t_end or self.ended:
                raise TimeoutError(f"[MirrorMan-latent] no latent from the server within {timeout_s:.0f} s ({self.error or 'timeout'}): "
                                   "the vision process sends nothing until a person is in the camera view")
            time.sleep(0.005)

    def done(self, k: int, max_offset: int) -> bool:
        return self.ended

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass

    def summary(self) -> dict:
        def q(x, p):
            return round(float(np.percentile(x, p)), 2) if len(x) else None

        gaps = np.array(self.gaps) * 1000
        offs = np.array(self.offsets_s)
        jit = (offs - offs.min()) * 1000 if len(offs) else offs  # last ~2 s: delay of each message vs the fastest one
        return {"latent_msgs": self.n_msgs, "latent_gap_ms_p50": q(gaps, 50), "latent_gap_ms_p99": q(gaps, 99),
                "latent_gap_ms_max": round(float(gaps.max()), 1) if len(gaps) else None,
                "latent_jitter_ms_p50": q(jit, 50), "latent_jitter_ms_p95": q(jit, 95), "latent_jitter_ms_max": q(jit, 100),
                "server_lag_ms_p50": q(list(self.lag_ms), 50), "server_lag_ms_p95": q(list(self.lag_ms), 95),
                "window_stale_frames_mean": round(float(np.mean(self.stale)), 3) if self.stale else None}


@policy_registry.register
class MirrmLatentPolicy(MirrmPolicy):
    """Robot side of the remote MirrorMan policy: as MirrmPolicy (proprioception history, first-frame aligned heading,
    start / pause / switch handling, fall rule), but the visual input is the latent h_k from the latent server and the actor
    runs from the latent on (ActorSplit.act). Config: latent_host / latent_port (the vision machine)."""

    def _make_source(self):
        c = self.cfg_policy
        if getattr(self, "split", None) is None:
            self.split = ActorSplit(self.model, len(self.offsets), self.feature_dim, sum(self.term_dims) * self.hist_len, self.hist_len,
                                    tail_dim=tail_dim_of(self.meta))
            err = self.split.check()
            logger.info(f"[MirrorMan-latent] {c.policy_name}: split actor checked (max |d action| {err:.1e}), h {self.split.h_dim}")
            self.sha = policy_sha(c.policy_file)
            if should_use_trt(self.device):
                self.split.enable_trt(c.policy_name, self.sha)
            else:
                self.split.act(torch.zeros(1, self.split.P), torch.zeros(1, self.split.h_dim), torch.zeros(1, self.split.tail))
            self._win_cache = (None, None)
        return LatentSource(c.latent_host, c.latent_port, c.latent_connect_timeout_s, c.policy_name, self.sha, self.split.h_dim,
                            getattr(c, "latent_margin_s", 0.005), root=self.root_fb is not None, yaw_fb_k=self.yaw_fb_k)

    def _yaw_dh_window(self, k: int) -> np.ndarray | None:
        return self.source.dh_k(k)

    def _root_inputs(self, k: int):
        """The server sends the person's position of step k's offset-0 frame with step k's latent."""
        return self.source.person_k(k), self.source.pop_fix()

    def _window(self, k: int) -> np.ndarray:
        """h_k instead of the window (a pause keeps k fixed: the same h)."""
        if self._win_cache[0] == k:
            return self._win_cache[1]
        h = self.source.get(k)
        h = np.zeros(self.split.h_dim, np.float32) if h is None else h
        self._win_cache = (k, h)
        return h

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        if self.holding:  # zero raw action (default pose) until the first latent; obs is not used
            self.last_action = np.zeros(self.num_actions)
            return self.last_action * self.action_scales
        P, H = self.split.P, self.split.h_dim
        if self.split.trt_runner is not None:
            x_np = np.ascontiguousarray(obs, dtype=np.float32)[None]
            a = self.split.act_np(x_np[:, :P], x_np[:, P : P + H], x_np[:, P + H :])
        else:
            x = torch.from_numpy(obs).unsqueeze(0).to(self.device)
            a = self.split.act(x[:, :P], x[:, P : P + H], x[:, P + H :]).cpu().numpy().squeeze(0)
        a = np.nan_to_num(a)
        if self.action_clip is not None:
            a = np.clip(a, -self.action_clip, self.action_clip)
        a = (1 - self.action_beta) * self.last_action + self.action_beta * a
        self.last_action = a.copy()
        return a * self.action_scales

    def eval_summary(self) -> dict:
        s = super().eval_summary()
        s.update(self.source.summary())
        return s


def tail_dim_of(meta: dict) -> int:
    """Inputs after the window: [yaw_fb (2*K)] + [dp (2)] + [cos, sin (2)]."""
    k_win = len(meta.get("video", {}).get("window_offsets_control_steps", ()))
    yfb = meta.get("yaw_feedback")
    y_dim = 2 * int(yfb.get("window_k", k_win)) if yfb is not None else 0
    r_dim = 2 if meta.get("root_feedback") is not None else 0
    return y_dim + r_dim + 2


def h_dim_of(policy_file: str, meta_file: str) -> int:
    """h_dim of a MirrorMan export without building the policy (tools)."""
    meta = json.loads(Path(meta_file).read_text())
    m = torch.jit.load(policy_file, map_location="cpu")
    return len(meta["video"]["window_offsets_control_steps"]) * int(m.rproj.weight.shape[0])
