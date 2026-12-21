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
        self.stream = torch.cuda.Stream()  # TensorRT on the legacy default stream adds synchronisations (TensorRT warns)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.x.copy_(x)
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        cur.wait_stream(self.stream)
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
        # copy on the CPU, only the fp16 copy goes to the GPU (6 GB GPUs: the fp32 ViT-H on the GPU + a GPU copy + the build
        # do not fit); the caller drops the PyTorch backbone once the engine exists
        backbone.cpu()
        torch.cuda.empty_cache()
        bb = copy.deepcopy(backbone)
        bb.half()  # TRAM's ViT overrides half() / eval() without returning self
        bb.eval()
        bb.to("cuda")
        with torch.no_grad():
            torch.onnx.export(bb, (torch.randn(1, 3, 256, 192, device="cuda", dtype=torch.float16),), onnx, input_names=["img"],
                              output_names=["feat"], opset_version=17, dynamo=False)
        del bb
        torch.cuda.empty_cache()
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


class TRTTemporal:
    """VIMO's temporal part (bp_vimo.TemporalWindow: st_module + SMPL head + motion module on the 16-frame window) as a
    TensorRT fp16 engine. Reads the featurizer's static window buffer in place; outputs h6 / h / pose / shape at position 15."""

    def __init__(self, path: str, feat: torch.Tensor):
        import tensorrt as trt

        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(path, "rb").read())
        if self.engine is None:
            raise RuntimeError(f"cannot load {path} (other GPU / TensorRT version? delete it to rebuild)")
        self.ctx = self.engine.create_execution_context()
        tmap = {trt.float32: torch.float32, trt.float16: torch.float16}
        dt = {n: tmap[self.engine.get_tensor_dtype(n)] for n in ("feat", "binfo", "h6", "h", "pose", "shape")}  # I/O types as exported
        self.binfo = torch.zeros(tuple(self.engine.get_tensor_shape("binfo")), dtype=dt["binfo"], device="cuda")
        self.out = {n: torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=dt[n], device="cuda") for n in ("h6", "h", "pose", "shape")}
        assert feat.dtype == dt["feat"] and feat.is_contiguous(), (feat.dtype, dt["feat"])
        self.ctx.set_tensor_address("feat", feat.data_ptr())
        self.ctx.set_tensor_address("binfo", self.binfo.data_ptr())
        for n, t in self.out.items():
            self.ctx.set_tensor_address(n, t.data_ptr())
        self.stream = torch.cuda.Stream()  # not the legacy default stream (see TRTBackbone)

    def __call__(self, binfo: torch.Tensor) -> dict:
        self.binfo.copy_(binfo)
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        cur.wait_stream(self.stream)
        return {n: t.float()[None] for n, t in self.out.items()}


def vimo_temporal_engine_path(spec: str | None) -> str | None:
    """Engine file of the temporal part: "auto" = the ViT-H engine's cache dir / vimo_temporal_w16_fp16_trt<version>_<gpu>.engine,
    a path, or None / "none" (PyTorch fp16 eager, or replayed as a CUDA graph)."""
    if not spec or spec == "none":
        return None
    if spec != "auto":
        return os.path.expanduser(spec)
    p = vimo_engine_path("auto")
    return None if p is None else p.replace("vimo_vith_b1_fp16_", "vimo_temporal_w16_fp16_")


def build_temporal_engine(model, engine: str) -> None:
    """ONNX (fp32) of bp_vimo.TemporalWindow on the loaded weights -> fp32 constant folding (onnxruntime) -> fp16 graph (I/O
    as given) -> strongly typed TensorRT engine; ~1-2 min on the first start on a GPU. Needs onnx, onnxruntime,
    onnxconverter-common. Against the PyTorch fp16 path: features cosine >= 0.99999 (RTX 2060, 11-25)."""
    import tempfile

    import onnx
    import onnxruntime as ort
    import tensorrt as trt
    from onnxconverter_common import float16

    import bp_vimo

    os.makedirs(os.path.dirname(engine), exist_ok=True)
    print(f"[vision] building the VIMO temporal-part TensorRT engine {engine} (first start on this GPU / TensorRT, ~1-2 min)", flush=True)
    W = bp_vimo.W
    with tempfile.TemporaryDirectory(dir=os.path.dirname(engine)) as tmp:
        f32, fold = os.path.join(tmp, "temporal_fp32.onnx"), os.path.join(tmp, "temporal_fp32_folded.onnx")
        net = bp_vimo.TemporalWindow(model).eval()
        args = (torch.randn(W, 1280, 16, 12, device="cuda", dtype=torch.float16), torch.randn(W, 3, device="cuda") * 0.3)
        with torch.no_grad():
            torch.onnx.export(net, args, f32, dynamo=False, opset_version=17, input_names=["feat", "binfo"],
                              output_names=["h6", "h", "pose", "shape"], do_constant_folding=False)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC  # standard ONNX ops only
        so.optimized_model_filepath = fold
        ort.InferenceSession(f32, so, providers=["CPUExecutionProvider"])
        m16 = float16.convert_float_to_float16(onnx.load(fold), keep_io_types=True, disable_shape_infer=True, check_fp16_ready=False)
        for n in m16.graph.node:  # feat.float() of the fp32 graph: the fp16 graph takes the fp16 input as it is
            if n.op_type == "Cast" and n.input[0] == "feat":
                n.attribute[0].i = onnx.TensorProto.FLOAT16
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        net_trt = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(net_trt, logger)
        if not parser.parse(m16.SerializeToString()):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        plan = builder.build_serialized_network(net_trt, cfg)
        if plan is None:
            raise RuntimeError("VIMO temporal engine build failed")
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
    window: st_module + SMPL head + motion module + feature assembly) replayed as a CUDA graph (same kernels, ~4x faster);
    temporal_engine: the temporal part as a TensorRT fp16 engine instead (built if missing; on GPUs where the CUDA graph is
    not enough, e.g. RTX 2060: 10.6 vs 18.9 ms)."""

    def __init__(self, vision: dict, models_dir: str, focal: float, principal: tuple[float, float], tilt: np.ndarray, dev: str = "cuda",
                 backbone_engine: str | None = None, cuda_graph: bool = False, tram_root: str | None = None, vimo_ckpt: str | None = None,
                 temporal_engine: str | None = None, trans_intrinsics: tuple[float, tuple[float, float]] | None = None):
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
        import copy
        import types

        self.model.smpl_head.forward = types.MethodType(_smpl_head_forward, self.model.smpl_head)
        # the person's translation (root-position feedback): VIMO's camera head on h6 of the window's newest frame, then
        # TRAM's get_trans (CLIFF) with the CALIBRATED intrinsics (trans_intrinsics = (focal, principal); the training's person
        # positions are VIMO translations at the calibrated focal; the same
        # pass's camera at the box-condition focal, rescaled so, is within 11 mm median of it on MotionPRO eval).
        # Kept before the TensorRT path drops the SMPL head.
        self.deccam = copy.deepcopy(self.model.smpl_head.deccam).float().to(dev).eval()
        self.init_cam = self.model.smpl_head.init_cam.detach().clone().float().to(dev).reshape(1, 3)
        self.trans_focal, self.trans_principal = trans_intrinsics if trans_intrinsics is not None else (self.focal, self.principal)
        self.person_G = None  # (2,) the person's position in G of the newest processed frame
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
        self.trt_t = None
        if temporal_engine:  # TensorRT temporal part (replaces the eager / CUDA-graph PyTorch path)
            if not os.path.exists(temporal_engine):
                build_temporal_engine(self.model, temporal_engine)
            self.trt_t = TRTTemporal(temporal_engine, self.b_feat)
            self.model.st_module = self.model.smpl_head = self.model.motion_module = None  # weights live in the engine
            torch.cuda.empty_cache()
            cuda_graph = False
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
        if self.trt_t is not None:
            o = self.trt_t(binfo)
        else:
            o = vf.windows(self.model, self.b_feat, binfo, self.b_win, vf.W - 1, c, sc, self.b_focal, self.b_imgc)
        e = torch.cat((o["h6"].float(), o["h"].float(), self.bp_condition(o["pose"].float(), o["shape"].float())), -1)
        return e, o["pose"].float()[:, :6]

    def _person(self, e: torch.Tensor) -> np.ndarray:
        """VIMO's SMPL translation of the newest frame (= pelvis - J0(betas): its displacement is the pelvis') -> xy in G."""
        cam = (self.deccam(e[:, : self.vf.H6]) + self.init_cam)[0].double().cpu().numpy()  # (s, tx, ty)
        cx, cy, sc = self.boxes[-1]
        bs = sc * 200.0 * cam[0]
        if abs(bs) < 1e-6:
            return None
        t = np.array([cam[1] + 2.0 * (cx - self.trans_principal[0]) / bs, cam[2] + 2.0 * (cy - self.trans_principal[1]) / bs,
                      2.0 * self.trans_focal / bs])
        return (self.tilt @ t)[:2]

    def reset(self):
        self.feats: deque = deque(maxlen=self.vf.W)  # ViT-H features (1280, 16, 12) of the last 16 processed frames
        self.boxes: deque = deque(maxlen=self.vf.W)  # (centre x, centre y, scale = extent / 200), full resolution
        self.yaw0 = 0.0
        self.human_yaw = 0.0
        self.person_G = None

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
        self.person_G = self._person(e)
        R_cam = self.rot6d(pose6).cpu().numpy()[0].astype(np.float64)
        v_fwd = (self.tilt @ R_cam)[:, 2]
        self.human_yaw = float(math.atan2(v_fwd[1], v_fwd[0]))
        if n > 1:  # the policy uses the torso heading of the first processed frame only (first-frame alignment): computed once per session
            return e[0].cpu().numpy().astype(np.float32), self.yaw0
        dof = (self.head(e) @ self.W_dof.T + self.b_dof + self.neutral)[0].cpu().numpy()
        R = self.tilt @ R_cam @ self.robot_in_smpl
        wy, wr, wp = (float(dof[i]) for i in self.waist)
        T = R @ _rz(wy) @ _rx(wr) @ _ry(wp)
        self.yaw0 = float(math.atan2(T[1, 0], T[0, 0]))
        return e[0].cpu().numpy().astype(np.float32), self.yaw0
