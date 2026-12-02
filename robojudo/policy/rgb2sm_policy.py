"""Video-driven SuperMimic policy for RoboJuDo (RGB2Supermimic, real-time version).

The robot imitates the person in an RGB video. A separate vision process (``scripts/run_rgb2sm_vision.py``, GPU)
turns every processed camera frame into BeyondRetarget's causal motion feature u_t (1024-d) and streams it here;
this policy runs at 50 Hz on the robot side and needs only the joint encoders, the pelvis IMU and the torso
orientation from FK -- no reference motion, no state estimation.

Actor input (exported by the MirrorMan training code; layout in ``<policy_name>.json``):
    [proprioception history (930) | u of the visual window (K x 1024) | heading (cos, sin)]
  * proprioception: mjlab ``policy`` group, 10-frame history, term-major -- joint_pos - default (29),
    joint_vel (29), pelvis ang vel in pelvis frame (3), projected gravity in pelvis frame (3), previous raw action (29)
  * visual window: control step k (state at video time 0.02 k) computes the action whose target is time 0.02 (k+1),
    as in training (SuperMimic's command frame is the target frame); for every offset o of the window it uses
    video frame clamp(round(0.6 (k + 1 + o)), 0, last), i.e. the causal u of the newest processed frame <= that frame that has
    arrived (dropped / late frames are held -- the training augmentation covers this). The largest offset is the
    encoder's look-ahead (0.2 s), so the robot imitates the video with a fixed delay ``delay_s``.
  * heading: yaw_in = torso_yaw - torso_yaw(first step) + br_yaw0, br_yaw0 = BR's estimate of the person's torso
    heading in the first video frame (sent by the vision process). First-frame aligned: no absolute heading.
    Official exports (meta heading.body = pelvis) use the pelvis yaw and BR's pelvis heading instead of the torso's.

Visual sources: "stream" (TCP from the vision process, wall-clock timed; real robot / real-time sim) and "replay"
(u from a file, step-indexed; deterministic simulation checks, see tests/test_rgb2sm_policy.py).

Start / stop. Multi-policy pipeline (``start_on_switch``, e.g. g1_switch_rgb2sm_real: PD prepare -> AMO walking ->
video imitation): switching to this policy starts a new video session; switching away leaves it. Single-policy
pipeline -- controller commands: ``[MOTION_FADE_IN]`` starts the video (stream: the vision process starts its
clock, frame 0 is captured 0.3 s later) -- with ``autostart`` at init, waiting for frame 0; ``[MOTION_FADE_OUT]`` pauses (the
policy keeps balancing on the current visual window); ``[MOTION_RESET]`` resets the policy state. Until frame 0
has arrived (before the start and ~0.33 s after it) the raw action is 0, i.e. PD to the default pose: on the real
robot keep it supported (gantry) until then. From frame 0 on the policy runs; before video time 0 (the first
``delay_s``) its window is clamped to frame 0, i.e. it balances on the first frame's pose.

Quaternions from env_data are xyzw; everything inside this file is wxyz like the training code.
"""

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

from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import RGB2SuperMimicPolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig

logger = logging.getLogger(__name__)

_GRAVITY = np.array([0.0, 0.0, -1.0])

# vision stream protocol (little endian), see scripts/run_rgb2sm_vision.py
HELLO = struct.Struct("<ddi")  # t0 (wall time of frame 0), fps, n_frames (-1: live camera)
HEAD = struct.Struct("<iddff")  # frame (-1: end), capture time, send time, BR torso / pelvis yaw of that frame (rad)
U_BYTES = 1024 * 2  # float16, BR's u (meta video.feature_dim overrides: BP exports send 1556-d VIMO features)


def _xyzw_to_wxyz(q):
    return np.asarray(q, dtype=np.float64)[..., [3, 0, 1, 2]]


def _quat_apply_inv(q, v):
    """Rotate v by q^-1 (world -> body)."""
    w = q[..., :1]
    xyz = -q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def _yaw(q) -> float:
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


# ---------------------------------------------------------------- visual sources
class ReplaySource:
    """u from a file; frame f is available at step k iff f <= round(0.6 (k + max_offset)) (no latency)."""

    def __init__(self, path: str):
        d = np.load(path)
        self.u = d["u"].astype(np.float32)
        self.br_yaw0 = float(d["br_yaw0"])
        self.n_frames = len(self.u)

    def connect(self):
        pass

    def start(self):
        self.k0 = None

    def video_step(self, step_count: int) -> int:
        if self.k0 is None:
            self.k0 = step_count
        return step_count - self.k0

    def frames(self) -> int:
        return self.n_frames

    def get(self, f: int) -> np.ndarray | None:
        return self.u[min(max(f, 0), self.n_frames - 1)]

    def ready(self) -> bool:
        return True

    def wait_ready(self, timeout_s: float = 30.0) -> None:
        pass

    def done(self, k: int, max_offset: int) -> bool:
        return round(0.6 * k) >= self.n_frames - 1

    def close(self):
        pass


class StreamSource:
    """TCP client of the vision process. A background thread receives (frame, capture time, BR yaw, u) and keeps
    the newest-first table of processed frames; ``get(f)`` returns the u of the newest received frame <= f."""

    def __init__(self, host: str, port: int, timeout_s: float, delay_s: float, heading_body: str = "torso_link", feature_dim: int = 1024):
        self.addr, self.timeout_s, self.delay_s = (host, port), timeout_s, delay_s
        self.payload_bytes = 2 * feature_dim  # float16 per processed frame
        self.heading_body = heading_body  # which of BR's first-frame headings the policy uses
        self.lock = threading.Lock()
        self.received: dict[int, np.ndarray] = {}
        self.order: list[int] = []
        self.br_yaw0: float | None = None
        self.t0 = None
        self.fps = 30.0
        self.n_frames = -1
        self.ended = False
        self.sock = None
        self.lat: deque[float] = deque(maxlen=3000)

    def _open(self, timeout_s: float):
        t_end = time.time() + timeout_s
        while True:
            try:
                sock = socket.create_connection(self.addr, timeout=2.0)
                break
            except OSError:
                if time.time() > t_end:
                    raise TimeoutError(f"[RGB2SuperMimic] no vision process at {self.addr}")
                time.sleep(0.5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)
        return sock

    def connect(self):
        """Check that the vision process is up (models warmed up there); the session is opened at start()."""
        self._open(self.timeout_s).close()
        logger.info(f"[RGB2SuperMimic] vision process reachable at {self.addr}")

    def start(self):
        """Open a session and ask the vision process to start the video (frame 0 is captured 0.1 s later); the
        connection runs in a background thread, so the control loop never blocks."""
        threading.Thread(target=self._loop, daemon=True).start()

    def _recv(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("vision stream closed")
            buf += chunk
        return buf

    def _loop(self):
        try:
            self.sock = self._open(5.0)
            self.sock.sendall(b"S")
            t0, self.fps, self.n_frames = HELLO.unpack(self._recv(HELLO.size))
            self.t0 = t0
            logger.info(f"[RGB2SuperMimic] video starts in {t0 - time.time():.2f} s ({self.fps:.0f} fps, frames {self.n_frames})")
            while True:
                fr, t_cap, _, br_yaw_torso, br_yaw_pelvis = HEAD.unpack(self._recv(HEAD.size))
                br_yaw = br_yaw_pelvis if self.heading_body == "pelvis" else br_yaw_torso
                payload = self._recv(self.payload_bytes)
                if fr < 0:
                    break
                u = np.frombuffer(payload, dtype=np.float16).astype(np.float32)
                with self.lock:
                    self.received[fr] = u
                    self.order.append(fr)
                    if self.br_yaw0 is None:
                        self.br_yaw0 = float(br_yaw)  # first processed frame = frame 0
                    if len(self.order) > 600:  # keep ~20 s
                        for old in self.order[:-300]:
                            self.received.pop(old, None)
                        self.order = self.order[-300:]
                self.lat.append(time.time() - t_cap)
        except (ConnectionError, OSError, TimeoutError) as e:
            logger.warning(f"[RGB2SuperMimic] vision stream ended: {e}")
        self.ended = True

    def video_step(self, step_count: int) -> int:
        """Control step index imitated now (wall clock): k = (now - t0 - delay) / 0.02, negative before the start."""
        if self.t0 is None:
            return -1
        return int(np.floor((time.time() - self.t0 - self.delay_s) / 0.02))

    def frames(self) -> int:
        return self.n_frames if self.n_frames > 0 else 1 << 30

    def ready(self) -> bool:
        with self.lock:
            return self.br_yaw0 is not None

    def wait_ready(self, timeout_s: float = 30.0) -> None:
        t_end = time.time() + timeout_s
        while not self.ready():
            if time.time() > t_end or self.ended:
                raise TimeoutError("[RGB2SuperMimic] no frame from the vision process")
            time.sleep(0.005)

    def get(self, f: int) -> np.ndarray | None:
        with self.lock:
            avail = [g for g in self.order if g <= f]
            if not avail:
                return self.received[self.order[0]] if self.order else None
            return self.received[avail[-1]]

    def done(self, k: int, max_offset: int) -> bool:
        if self.n_frames > 0:
            return round(0.6 * k) >= self.n_frames - 1
        return self.ended

    def close(self):
        if self.sock is not None:
            self.sock.close()


# ---------------------------------------------------------------- policy
@policy_registry.register
class RGB2SuperMimicPolicy(Policy):
    cfg_policy: RGB2SuperMimicPolicyCfg

    def __init__(self, cfg_policy: RGB2SuperMimicPolicyCfg, device: str = "cpu"):
        with open(cfg_policy.meta_file) as f:
            self.meta = json.load(f)
        meta = self.meta
        dof_cfg = DoFConfig(
            joint_names=meta["joint_names"],
            default_pos=meta["default_joint_pos"],
            stiffness=meta["stiffness"],
            damping=meta["damping"],
            torque_limits=meta["effort_limit"],
        )
        cfg_policy_new = cfg_policy.model_copy()
        cfg_policy_new.obs_dof = dof_cfg
        cfg_policy_new.action_dof = dof_cfg
        super().__init__(cfg_policy=cfg_policy_new, device=device)  # loads the TorchScript actor

        if meta.get("position_input", False):
            raise NotImplementedError("odometry versions (position input) are not supported by this policy yet")
        self.action_scales = np.asarray(meta["action_scale"], dtype=np.float64)
        self.term_dims = [d for _, d in meta["obs"]["terms"]]
        self.hist_len = int(meta["obs"]["history_length"])
        self.offsets = [int(o) for o in meta["video"]["window_offsets_control_steps"]]
        self.ratio = float(meta["video"]["fps"]) * float(meta["control_dt"])  # video frames per control step (0.6)
        # per-frame visual feature: BR's causal u (1024) or, BP exports (video.feature = "bp"), VIMO's [h6 | h | cond] (1556)
        self.feature_dim = int(meta["video"].get("feature_dim", meta["video"].get("u_dim", 1024)))
        self.term_height = float(meta["termination"]["root_height"])
        self.term_tilt = float(meta["termination"]["root_tilt"])
        # body whose yaw is the heading input: torso_link (SMR / vibed exports) or pelvis (official exports)
        self.heading_body = meta.get("heading", {}).get("body", "torso_link")
        assert self.heading_body in ("torso_link", "pelvis"), self.heading_body

        c = self.cfg_policy
        self.source = self._make_source()
        self.source.connect()
        self.started = False
        self._n_resets = 0
        self._armed = False
        if c.autostart:  # sim: start the video now and wait for frame 0, so the policy balances from the first step
            self._start()
            self.source.wait_ready()
        self.eval_ref = None
        if c.eval_ref_path:
            d = np.load(c.eval_ref_path)
            bn = [str(n) for n in d["body_names"]]
            self.eval_ref = {"pos": d["body_pos_w"][:, bn.index(meta["root_body"])], "quat": d["body_quat_w"][:, bn.index(meta["root_body"])]}
        self.reset()

    def _make_source(self):
        c = self.cfg_policy
        if c.visual_source == "replay":
            return ReplaySource(c.replay_path)
        if c.visual_source == "stream":
            return StreamSource(c.vision_host, c.vision_port, c.vision_connect_timeout_s, c.delay_s, self.heading_body, self.feature_dim)
        raise ValueError(f"unknown visual_source {c.visual_source!r}")

    # ------------------------------------------------------------------ lifecycle
    def reset(self):
        """Called at init and by the multi-policy pipeline whenever this policy is switched to. With
        ``start_on_switch`` every switch-in starts a new video session (the vision process restarts the video file /
        keeps the camera running)."""
        n = getattr(self, "_n_resets", None)
        if n is not None:
            self._n_resets = n + 1
            if self.cfg_policy.start_on_switch and n >= 1:  # n == 0: the reset at init (not a switch)
                if self.started:  # a previous session: new connection, new video clock
                    self.source.close()
                    self.source = self._make_source()
                    self.source.connect()
                    self.started = False
                self._armed = True
        self.step_count = 0  # policy steps run so far
        self.k = -(1 << 30)  # imitated control step (video time 0.02 k); < 0 before the video's time 0
        self.holding = True
        self.last_action = np.zeros(self.num_actions)
        self.history = None
        self.torso_yaw0 = None
        self.flag_done = False
        self.failed = False
        self.stats = {"steps": 0, "hold_steps": 0, "stale": 0, "z_min": np.inf, "k_jumps": 0}
        self.result_written = False
        self.paused = False
        self.k_paused = None

    def post_step_callback(self, commands: list[str] | None = None):
        for command in commands or []:
            match command:
                case "[MOTION_FADE_IN]":  # start imitating the video (or resume after a pause)
                    if not self.started:
                        self._start()
                    self.paused = False
                case "[MOTION_FADE_OUT]":  # pause: keep balancing on the current visual window
                    self.paused = True
                case "[MOTION_RESET]":
                    logger.warning("[RGB2SuperMimic] reset: restart the vision process for a new video")
                    self.reset()
                    return
        self.step_count += 1
        if self.flag_done or self.failed:
            self._finish()

    # ------------------------------------------------------------------ observation
    def _window(self, k: int) -> np.ndarray:
        last = self.source.frames() - 1
        rows = []
        for o in self.offsets:
            f = min(max(int(round(self.ratio * (k + 1 + o))), 0), last)
            u = self.source.get(f)
            rows.append(np.zeros(self.feature_dim, np.float32) if u is None else u)
        return np.concatenate(rows)

    def get_observation(self, env_data, ctrl_data):
        if self.heading_body == "torso_link" and env_data.torso_quat is None:
            raise ValueError("RGB2SuperMimicPolicy needs torso_quat (set update_with_fk=True in the env config)")
        if not self.started and (self.cfg_policy.autostart or self._armed):
            self._start()
            self._armed = False
        base_quat = _xyzw_to_wxyz(env_data.base_quat)
        heading_quat = _xyzw_to_wxyz(env_data.torso_quat) if self.heading_body == "torso_link" else base_quat
        proprio = np.concatenate(
            [
                np.asarray(env_data.dof_pos) - self.default_dof_pos,
                np.asarray(env_data.dof_vel),
                np.asarray(env_data.base_ang_vel),
                _quat_apply_inv(base_quat, _GRAVITY),
                self.last_action,
            ]
        )
        if self.history is None:  # mjlab fills the whole history with the first observation after reset
            self.history = deque([proprio] * self.hist_len, maxlen=self.hist_len)
        else:
            self.history.append(proprio)
        hist = np.stack(self.history)
        chunks, start = [], 0
        for d in self.term_dims:
            chunks.append(hist[:, start : start + d].reshape(-1))
            start += d

        # passive hold (raw action 0 = PD to the default pose) until frame 0 has arrived; from then on the policy runs,
        # also for k < 0 (before video time 0 the window clamps at frame 0: balancing on the first frame's pose)
        holding = not self.started or not self.source.ready()
        k = self.source.video_step(self.step_count) if not holding else -1
        if self.paused:
            self.k_paused = self.k if self.k_paused is None else self.k_paused
            k = self.k_paused
        elif self.k_paused is not None:  # resumed: the video kept running, the robot jumps to the current time
            self.k_paused = None
        self.holding = holding
        if holding:
            self.stats["hold_steps"] += 1
            win, head = np.zeros(self.feature_dim * len(self.offsets), np.float32), np.array([1.0, 0.0])
        else:
            if self.k > -1 and k > self.k + 1:
                self.stats["k_jumps"] += 1  # the control loop fell behind the wall clock
            self.k = k
            yaw = _yaw(heading_quat)
            if self.torso_yaw0 is None:
                self.torso_yaw0 = yaw
            yaw_in = yaw - self.torso_yaw0 + self.source.br_yaw0
            head = np.array([np.cos(yaw_in), np.sin(yaw_in)])
            win = self._window(k)
            self.stats["steps"] += int(k >= 0)
            if k >= 0 and self.source.done(k, max(self.offsets)):
                self.flag_done = True
            if k >= 0 and self.eval_ref is not None and env_data.base_pos is not None:
                self._check_fall(env_data, base_quat, k)
        obs = np.concatenate(chunks + [win, head]).astype(np.float32)
        return obs, {"holding": holding, "CALLBACK": ["[MOTION_DONE]"] if self.flag_done else []}

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        if self.holding:  # zero raw action (default pose), the history keeps zero actions
            self.last_action = np.zeros(self.num_actions)
            return self.last_action * self.action_scales
        with torch.no_grad():
            a = self.model(torch.from_numpy(obs).unsqueeze(0).to(self.device)).cpu().numpy().squeeze(0)
        a = np.nan_to_num(a)
        if self.action_clip is not None:
            a = np.clip(a, -self.action_clip, self.action_clip)
        a = (1 - self.action_beta) * self.last_action + self.action_beta * a
        self.last_action = a.copy()
        return a * self.action_scales

    def _start(self):
        self.source.start()
        self.started = True
        logger.info("[RGB2SuperMimic] imitation started")

    def get_init_dof_pos(self) -> np.ndarray:
        return self.default_dof_pos.copy()

    # ------------------------------------------------------------------ simulation evaluation
    def _check_fall(self, env_data, base_quat, k: int):
        f = min(k, len(self.eval_ref["pos"]) - 1)
        z = float(env_data.base_pos[2])
        self.stats["z_min"] = min(self.stats["z_min"], z)
        dz = abs(float(self.eval_ref["pos"][f, 2]) - z)
        g_ref = _quat_apply_inv(self.eval_ref["quat"][f], _GRAVITY)[2]
        g_rob = _quat_apply_inv(base_quat, _GRAVITY)[2]
        if dz > self.term_height or abs(g_ref - g_rob) > self.term_tilt:
            self.failed = True
            logger.warning(f"[RGB2SuperMimic] fall rule at step {k} (dz={dz:.3f}, dg={g_ref - g_rob:.3f})")

    def eval_summary(self) -> dict:
        lat = list(getattr(self.source, "lat", []))
        return {
            "policy": self.cfg_policy.policy_name,
            "source": self.cfg_policy.visual_source,
            "steps": self.stats["steps"],
            "hold_steps": self.stats["hold_steps"],
            "failed": self.failed,
            "last_k": self.k,
            "control_loop_jumps": self.stats["k_jumps"],
            "pelvis_z_min": None if not np.isfinite(self.stats["z_min"]) else self.stats["z_min"],
            "vision_latency_ms_median": float(np.median(lat) * 1000) if lat else None,
        }

    def _finish(self):
        if self.result_written:
            return
        self.result_written = True
        s = self.eval_summary()
        logger.info(f"[RGB2SuperMimic] {'failed' if self.failed else 'done'}: {s}")
        if self.cfg_policy.eval_result_dir:
            out = Path(self.cfg_policy.eval_result_dir) / f"{self.cfg_policy.policy_name}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(s, indent=1))
        self.source.close()
        if self.cfg_policy.exit_on_done:
            raise SystemExit(0)
