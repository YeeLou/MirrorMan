"""BP backend of the MirrorMan vision process (scripts/run_mirrm_vision.py --model bp, 11-24).

Per processed camera frame: BR's 256 x 256 crop (the same crop function as the BR backend, = the MotionPRO crops BP's
features were computed on) -> TRAM's VIMO (frozen, PyTorch fp16): ViT-H backbone of the crop, then the temporal part
(st_module + SMPL head + motion module) on the window of the last 16 processed frames (first frames: the first one
repeated), output at position 15 -> the 1556-d BP feature [h6 1024 | motion hidden 384 | bp_condition(pose, shape) 148],
plus BRplus' torso heading of the frame in the gravity-aligned camera frame (BRplus' original G1 head + dof readout for
the waist, VIMO's root orientation rotated by the camera tilt), which the policy uses for the first-frame alignment.

The VIMO window pass and the G1 head are self-contained copies (scripts/bp_vimo.py) of the functions the training features
were made with, on TRAM's repo (tram_root) and the VIMO checkpoint; it needs torch, einops, timm, yacs, smplx (+ TensorRT
for the fast backbone). The VIMO bbox condition needs the camera intrinsics (--focal, --principal).
"""

from __future__ import annotations

import math
import os
import sys
from collections import deque

import numpy as np
import torch

R_LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # level camera (x right, y down, z forward) -> z-up, axis at yaw 0


def camera_tilt(pitch_down_deg: float, roll_deg: float) -> np.ndarray:
    """Camera -> gravity-aligned frame (optical axis at yaw 0): Ry(pitch down) Rx(roll) R_LEVEL."""
    p, r = math.radians(pitch_down_deg), math.radians(roll_deg)
    Ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    return Ry @ Rx @ R_LEVEL


def _rz(t):
    return np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])


def _rx(t):
    return np.array([[1.0, 0.0, 0.0], [0.0, math.cos(t), -math.sin(t)], [0.0, math.sin(t), math.cos(t)]])


def _ry(t):
    return np.array([[math.cos(t), 0.0, math.sin(t)], [0.0, 1.0, 0.0], [-math.sin(t), 0.0, math.cos(t)]])


class TRTBackbone:
    """VIMO's ViT-H backbone as a TensorRT fp16 engine (as the training code's TensorRT export): (1, 3, 256, 192) ->
    (1, 1280, 16, 12), the same weights (features vs PyTorch fp16: cosine 0.99999)."""

    def __init__(self, path: str):
        import tensorrt as trt

        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(path, "rb").read())
        self.ctx = self.engine.create_execution_context()
        self.x = torch.empty(tuple(self.engine.get_tensor_shape("img")), dtype=torch.float16, device="cuda")
        self.y = torch.empty(tuple(self.engine.get_tensor_shape("feat")), dtype=torch.float16, device="cuda")
        self.ctx.set_tensor_address("img", self.x.data_ptr())
        self.ctx.set_tensor_address("feat", self.y.data_ptr())

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.x.copy_(x)
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.y


def vimo_engine_path(spec: str | None) -> str | None:
    """Engine file of the ViT-H backbone: "auto" = $MIRRORMAN_CACHE (or the former $RGB2SM_CACHE) or
    $XDG_CACHE_HOME/rgb2sm or ~/.cache/rgb2sm / vimo_vith_b1_fp16_trt<version>_<gpu>.engine (an engine only runs on the
    GPU model / TensorRT version it was built with), a path, or None / "none" (PyTorch fp16)."""
    if not spec or spec == "none":
        return None
    if spec != "auto":
        return os.path.expanduser(spec)
    try:
        import tensorrt as trt
    except ImportError:
        print("[vision] WARNING: no TensorRT in this environment: VIMO's ViT-H runs in PyTorch fp16 (~16 ms instead of ~3 ms per frame)", flush=True)
        return None
    gpu = torch.cuda.get_device_name(0).replace(" ", "_").replace("/", "_")
    # the cache directory keeps its former name (rgb2sm) so that engines built by earlier versions are reused
    cache = (os.environ.get("MIRRORMAN_CACHE") or os.environ.get("RGB2SM_CACHE")
             or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "rgb2sm"))
    return os.path.join(cache, f"vimo_vith_b1_fp16_trt{trt.__version__}_{gpu}.engine")


def build_vimo_engine(backbone: torch.nn.Module, engine: str) -> None:
    """ONNX (fp16, batch 1, 1 x 3 x 256 x 192) of the loaded ViT-H -> strongly typed TensorRT engine (as
    the training code's export; ~1 min on the first start on a new GPU)."""
    import copy
    import tempfile

    import tensorrt as trt

    os.makedirs(os.path.dirname(engine), exist_ok=True)
    print(f"[vision] building the VIMO ViT-H TensorRT engine {engine} (first start on this GPU / TensorRT, ~1 min)", flush=True)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(engine)) as tmp:
        onnx = os.path.join(tmp, "vimo_vith.onnx")
        bb = copy.deepcopy(backbone)
        bb.half()  # TRAM's ViT overrides half() / eval() without returning self
        bb.eval()
        with torch.no_grad():
            torch.onnx.export(bb, (torch.randn(1, 3, 256, 192, device="cuda", dtype=torch.float16),), onnx, input_names=["img"],
                              output_names=["feat"], opset_version=17, dynamo=False)
        del bb
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(net, logger)
        if not parser.parse_from_file(onnx):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
        plan = builder.build_serialized_network(net, cfg)
        if plan is None:
            raise RuntimeError("VIMO engine build failed")
        with open(engine + ".tmp", "wb") as fh:
            fh.write(bytes(plan))
        os.replace(engine + ".tmp", engine)
    torch.cuda.empty_cache()


def _smpl_head_forward(self, x, **kwargs):
    """= TRAM lib.models.modules SMPL head forward, with the zero query made on the GPU (the original builds it on the CPU and
    copies it, which a CUDA graph cannot capture); same values."""
    import einops

    b = x.shape[0]
    x = einops.rearrange(x, "b c h w -> b (h w) c")
    t = self.transformer(torch.zeros(b, 1, 1, device=x.device), context=x).squeeze(1)
    return self.decpose(t) + self.init_body_pose.expand(b, -1), self.decshape(t) + self.init_betas.expand(b, -1), self.deccam(t) + self.init_cam.expand(b, -1)


class BPFeaturizer:
    """Causal VIMO features of a stream of processed frames (one call per processed frame, in order).
    backbone_engine: TensorRT engine of the ViT-H backbone (default: PyTorch fp16); cuda_graph: the temporal part (16-frame
    window: st_module + SMPL head + motion module + feature assembly) replayed as a CUDA graph (same kernels, ~4x faster)."""

    def __init__(self, vision: dict, models_dir: str, focal: float, principal: tuple[float, float], tilt: np.ndarray, dev: str = "cuda",
                 backbone_engine: str | None = None, cuda_graph: bool = False, tram_root: str | None = None, vimo_ckpt: str | None = None):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import bp_vimo as vf  # self-contained copies of the VIMO window pass and the BRplus G1 head
        from bp_vimo import G1Head, bp_condition, rot6d_hmr2

        self.vf, self.bp_condition, self.rot6d = vf, bp_condition, rot6d_hmr2
        self.dev = dev
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # deploy/: relative paths in the vision json
        tram_root = tram_root or os.environ.get("MIRRORMAN_TRAM_ROOT") or vision["tram_root"]
        vimo_ckpt = vimo_ckpt or os.environ.get("MIRRORMAN_VIMO_CKPT") or vision["vimo_checkpoint"]
        tram_root, vimo_ckpt = (p if os.path.isabs(p) else os.path.join(root, p) for p in (tram_root, vimo_ckpt))
        for p, what in ((tram_root, "TRAM code (--tram-root / MIRRORMAN_TRAM_ROOT; deploy/third_party/tram + data/smpl from the weights package)"), (vimo_ckpt, "VIMO checkpoint (--vimo-ckpt / MIRRORMAN_VIMO_CKPT; assets/vision/ of the weights package)")):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{what} not found: {p}")
        self.model = vf.load_vimo(dev, tram_root, vimo_ckpt)
        self.vimo_ckpt = vimo_ckpt
        self.head = G1Head().to(dev).eval()  # BRplus' original G1 head (first-frame torso heading, as the training targets)
        g = torch.load(os.path.join(models_dir, os.path.basename(vision["g1_head"].split()[0])), map_location="cpu", weights_only=True)
        self.head.load_state_dict({k: v for k, v in g["model"].items() if k.split(".")[0] in ("layer_fusion", "pose_proj", "fusion", "dof_adapter", "dof_norm")})
        self.W_dof, self.b_dof, self.neutral = (g["model"][k].float().to(dev) for k in ("dof_head.weight", "dof_head.bias", "neutral_dof"))
        wi = vision["waist_model_index"]
        self.waist = [wi["waist_yaw_joint"], wi["waist_roll_joint"], wi["waist_pitch_joint"]]
        self.robot_in_smpl = np.asarray(vision["robot_in_smpl"])
        self.focal, self.principal, self.tilt = float(focal), tuple(principal), np.asarray(tilt, np.float64)
        import types

        self.model.smpl_head.forward = types.MethodType(_smpl_head_forward, self.model.smpl_head)
        if backbone_engine and not os.path.exists(backbone_engine):
            build_vimo_engine(self.model.backbone, backbone_engine)
        self.trt = TRTBackbone(backbone_engine) if backbone_engine else None
        if self.trt is not None:  # the engine holds its own (fp16) weights: drop the PyTorch ViT-H (2.5 GB fp32)
            self.model.backbone = None
            torch.cuda.empty_cache()
        self.mean, self.std = vf.MEAN.to(dev), vf.STD.to(dev)
        W = vf.W
        # static buffers of the temporal window (the CUDA graph reads / writes these addresses)
        self.b_feat = torch.zeros(W, 1280, 16, 12, dtype=torch.float16, device=dev)
        self.b_box = torch.zeros(W, 3, device=dev)  # centre x, y, scale
        self.b_focal = torch.full((W,), self.focal, device=dev)
        self.b_imgc = torch.tensor([self.principal], dtype=torch.float32, device=dev).expand(W, 2).contiguous()
        self.b_win = torch.arange(W, device=dev)[None]
        self.graph = None
        if cuda_graph:
            with torch.no_grad():
                self.b_box[:, 2] = 2.0
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(3):
                        self._temporal()
                torch.cuda.current_stream().wait_stream(st)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.g_out = self._temporal()
        self.reset()

    def _temporal(self):
        """The 16-frame window on the static buffers -> (feature (1, 1556), root pose 6D (1, 6))."""
        vf = self.vf
        c, sc = self.b_box[:, :2], self.b_box[:, 2]
        binfo = self.model.bbox_est(c, sc, self.b_focal, self.b_imgc)
        o = vf.windows(self.model, self.b_feat, binfo, self.b_win, vf.W - 1, c, sc, self.b_focal, self.b_imgc)
        e = torch.cat((o["h6"].float(), o["h"].float(), self.bp_condition(o["pose"].float(), o["shape"].float())), -1)
        return e, o["pose"].float()[:, :6]

    def reset(self):
        self.feats: deque = deque(maxlen=self.vf.W)  # ViT-H features (1280, 16, 12) of the last 16 processed frames
        self.boxes: deque = deque(maxlen=self.vf.W)  # (centre x, centre y, scale = extent / 200), full resolution
        self.yaw0 = 0.0

    @torch.no_grad()
    def __call__(self, crop_rgb: np.ndarray, centre: tuple[float, float], extent: float) -> tuple[np.ndarray, float]:
        """crop_rgb (256, 256, 3) uint8 RGB (BR crop), box centre / extent in full-resolution pixels ->
        (feature (1556,) float32, BRplus torso yaw of the first processed frame in the gravity-aligned camera frame [rad])."""
        vf, dev = self.vf, self.dev
        x = torch.from_numpy(crop_rgb).to(dev).permute(2, 0, 1)[None].float().div(255.0)
        x = ((x - self.mean) / self.std)[:, :, :, 32:-32]
        if self.trt is not None:
            f = self.trt(x.half())[0].clone()
        else:
            with torch.autocast("cuda", dtype=torch.float16):
                f = self.model.backbone(x).half()[0]
        self.feats.append(f)
        self.boxes.append((float(centre[0]), float(centre[1]), float(extent) / 200.0))
        n = len(self.feats)
        idx = [0] * (vf.W - n) + list(range(n))  # the first processed frame repeated at the start (as the offline extraction's clamp)
        torch.stack([self.feats[i] for i in idx], out=self.b_feat)
        self.b_box.copy_(torch.tensor([self.boxes[i] for i in idx], dtype=torch.float32), non_blocking=False)
        if self.graph is not None:
            self.graph.replay()
            e, pose6 = self.g_out
        else:
            e, pose6 = self._temporal()
        if n > 1:  # the policy uses the heading of the first processed frame only (first-frame alignment): computed once per session
            return e[0].cpu().numpy().astype(np.float32), self.yaw0
        dof = (self.head(e) @ self.W_dof.T + self.b_dof + self.neutral)[0].cpu().numpy()
        R_cam = self.rot6d(pose6).cpu().numpy()[0].astype(np.float64)
        R = self.tilt @ R_cam @ self.robot_in_smpl
        wy, wr, wp = (float(dof[i]) for i in self.waist)
        T = R @ _rz(wy) @ _rx(wr) @ _ry(wp)
        self.yaw0 = float(math.atan2(T[1, 0], T[0, 0]))
        return e[0].cpu().numpy().astype(np.float32), self.yaw0
