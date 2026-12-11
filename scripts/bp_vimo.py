"""Self-contained VIMO / BRplus pieces of the BP vision backend (11-25: deployment on other machines without the
training code). Verbatim copies of
  the training code's tools/vimo_features.py   motion_hidden, windows, _windows (the causal-window VIMO pass the training
                                                 features were made with) + TRAM loading (stubs for modules VIMO inference
                                                 does not use)
  the training code's brplus_head.py    G1Head, bp_condition, rot6d_hmr2 (BRplus' G1 head, decoder6_motion_v6)
Needs TRAM's repo (lib.models.hmr_vimo; github.com/RGB2robo/BR_plus or upstream TRAM) with its data/smpl files, given by
``tram_root`` (env MIRRORMAN_TRAM_ROOT / --tram-root), and the VIMO checkpoint.
"""

from __future__ import annotations

import math
import os
import sys
import types

import einops
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
W = 16


def load_vimo(dev: str, tram_root: str, ckpt: str):
    """TRAM's HMR_VIMO with the given checkpoint (weights only, no pickle code), as vimo_features.load_vimo."""
    if tram_root not in sys.path:
        sys.path.insert(0, tram_root)
    try:  # lib.utils.imutils imports scikit-image for functions VIMO inference does not use
        import skimage.transform  # noqa: F401
    except ImportError:
        sk = types.ModuleType("skimage")
        sk.transform = types.ModuleType("skimage.transform")
        sk.transform.rotate = sk.transform.resize = None
        sys.modules["skimage"], sys.modules["skimage.transform"] = sk, sk.transform
    pl = types.ModuleType("lib.pipeline")  # tracking / SLAM (SAM, DEVA, DROID): offline helpers only
    # its __init__ (heavy imports) is skipped, light submodules stay importable from disk: BR_plus' BRplus branch imports
    # parse_chunks from lib.pipeline.chunking (pure numpy), upstream TRAM / BR_plus main from lib.pipeline.tools (stub below)
    pl.__path__ = [os.path.join(tram_root, "lib", "pipeline")]
    plt = types.ModuleType("lib.pipeline.tools")
    plt.parse_chunks = None
    sys.modules.setdefault("lib.pipeline", pl)
    sys.modules.setdefault("lib.pipeline.tools", plt)
    cwd = os.getcwd()
    os.chdir(tram_root)  # VIMO reads data/smpl/* relative to its repo
    try:
        from lib.models import get_default_config
        from lib.models.hmr_vimo import HMR_VIMO

        cfg = get_default_config()
        cfg.device = dev
        model = HMR_VIMO(cfg)
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        missing, _ = model.load_state_dict(ck["model"], strict=False)
        assert not [k for k in missing if not k.startswith("smpl.")], missing
    finally:
        os.chdir(cwd)
    return model.to(dev).eval()


def motion_hidden(mm, x: torch.Tensor) -> torch.Tensor:
    """temporal_attention.forward up to (not including) its last layer l2: (b, t, 147) -> (b, t, 384)."""
    h = mm.l1(x.permute(1, 0, 2))
    h = mm.pos_embedding(h)
    return mm.trans(h).permute(1, 0, 2)


@torch.no_grad()
def windows(model, feat: torch.Tensor, binfo: torch.Tensor, win: torch.Tensor, pos: int, center, scale, focal, img_c):
    """VIMO on windows win (n, 16) of frame indices into feat / binfo; outputs at window position pos."""
    n = win.shape[0]
    with torch.autocast("cuda", dtype=torch.float16, enabled=AMP_WINDOWS):
        return _windows(model, feat, binfo, win, pos, center, scale, focal, img_c, n)


AMP_WINDOWS = True  # fp16 temporal modules / head (VIMO's own forward runs only the backbone in fp16)


def _windows(model, feat, binfo, win, pos, center, scale, focal, img_c, n):
    f = feat[win.flatten()].float()  # (n*16, 1280, 16, 12)
    bb = binfo[win.flatten()]  # (n*16, 3)
    x = torch.cat([f, einops.repeat(bb, "b c -> b c h w", h=16, w=12)], 1)
    x = einops.rearrange(x, "(b t) c h w -> (b h w) t c", t=W)
    x = model.st_module(x)
    x = einops.rearrange(x, "(b h w) t c -> (b t) c h w", h=16, w=12)
    cap = {}  # decoder output token = BRplus "decoder_layer6" (depth 6), the input of the G1 head's decoder branch
    hk = model.smpl_head.transformer.register_forward_hook(lambda m, i, o: cap.__setitem__("h6", o))
    try:
        pose0, shape, cam = model.smpl_head(x)
    finally:
        hk.remove()
    m_in = torch.cat([einops.rearrange(pose0, "(b t) c -> b t c", t=W), einops.rearrange(bb, "(b t) c -> b t c", t=W)], 2)
    h = motion_hidden(model.motion_module, m_in)  # (n, 16, 384)
    pose = model.motion_module.l2(h)  # (n, 16, 144): VIMO's final pose (its last layer)
    sel = lambda a: einops.rearrange(a, "(b t) c -> b t c", t=W)[:, pos] if a.dim() == 2 else a[:, pos]
    c, s = center[win[:, pos]], scale[win[:, pos]]
    trans = model.get_trans(sel(cam), c, s, focal[: n], img_c[: n])
    h6 = einops.rearrange(cap["h6"].squeeze(1), "(b t) c -> b t c", t=W)[:, pos]
    return {"h": h[:, pos].float(), "h6": h6.float(), "pose": pose[:, pos].float(), "shape": sel(shape).float(), "cam": sel(cam).float(), "trans": trans.reshape(n, 3).float()}


class TemporalWindow(nn.Module):
    """_windows for one window of 16 frames (output position 15), as a graph for ONNX / TensorRT: (feat (16, 1280, 16, 12) fp16,
    binfo (16, 3)) -> h6 (1024), motion hidden h (384), VIMO pose (144), shape (10). The same ops as _windows (st_module, SMPL
    head with its GPU zero query, motion module up to its hidden state, then l2)."""

    def __init__(self, model):
        super().__init__()
        self.st, self.head, self.mm = model.st_module, model.smpl_head, model.motion_module

    def forward(self, feat: torch.Tensor, binfo: torch.Tensor):
        x = torch.cat([feat.float(), binfo[:, :, None, None].expand(-1, -1, 16, 12)], 1)
        x = einops.rearrange(x, "(b t) c h w -> (b h w) t c", t=W)
        x = self.st(x)
        ctx = einops.rearrange(x, "(b h w) t c -> (b t) (h w) c", h=16, w=12)
        b = ctx.shape[0]
        t = self.head.transformer(torch.zeros(b, 1, 1, device=ctx.device), context=ctx).squeeze(1)  # (16, 1024): h6 per frame
        pose0 = self.head.decpose(t) + self.head.init_body_pose.expand(b, -1)
        shape = self.head.decshape(t) + self.head.init_betas.expand(b, -1)
        h = motion_hidden(self.mm, torch.cat([pose0[None], binfo[None]], 2))  # (1, 16, 384)
        pose = self.mm.l2(h)
        return t[W - 1], h[0, W - 1], pose[0, W - 1], shape[W - 1]


# ---------------------------------------------------------------- BRplus G1 head
H6, HM, COND = 1024, 384, 148
IN_DIM = H6 + HM + COND  # per-frame feature layout of the "bp:" video features: [h6 | h | cond]
HIDDEN, ADAPTER = 512, 192


def rot6d_hmr2(x: torch.Tensor) -> torch.Tensor:
    """(..., 6) HMR2-convention 6D -> (..., 3, 3) (rot6d_to_rotmat_hmr2: the two columns are stored as rows)."""
    sh = x.shape[:-1]
    x = x.reshape(-1, 2, 3).transpose(1, 2)
    a1, a2 = x[:, :, 0], x[:, :, 1]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-1).reshape(*sh, 3, 3)


def bp_condition(pose: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """(T, 144) raw VIMO pose 6D (24 joints) + (T, 10) betas -> (T, 148), as BRplus' _decode."""
    T = pose.shape[0]
    x = pose.float().reshape(T, 24, 6)[:, 1:].reshape(-1, 2, 3).transpose(1, 2)  # rot6d_to_rotmat_hmr2
    a1, a2 = x[:, :, 0], x[:, :, 1]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    R = torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-1)
    six = R[:, :2, :].reshape(T, 23 * 6)  # pytorch3d.transforms.matrix_to_rotation_6d
    return torch.cat((six, shape.float()), -1)


class DecoderMotionFusion(nn.Module):
    def __init__(self, hidden: int = HIDDEN, motion_weight: float = 0.85):
        super().__init__()
        self.decoder_proj = nn.Sequential(nn.LayerNorm(H6), nn.Linear(H6, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.motion_proj = nn.Sequential(nn.LayerNorm(HM), nn.Linear(HM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.motion_logit = nn.Parameter(torch.tensor(math.log(motion_weight / (1 - motion_weight))))

    def forward(self, h6, motion):
        w = self.motion_logit.sigmoid()
        return (1 - w) * self.decoder_proj(h6) + w * self.motion_proj(motion)


class G1Head(nn.Module):
    """[h6 | h | cond] (..., 1556) -> (..., 512) = dof_norm(e + dof_adapter(e)), e = fusion(visual, pose_proj(cond))."""

    def __init__(self):
        super().__init__()
        self.layer_fusion = DecoderMotionFusion()
        self.pose_proj = nn.Sequential(nn.LayerNorm(COND), nn.Linear(COND, HIDDEN), nn.GELU())
        self.fusion = nn.Sequential(nn.LayerNorm(2 * HIDDEN), nn.Linear(2 * HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.dof_adapter = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, ADAPTER), nn.GELU(), nn.Linear(ADAPTER, HIDDEN))
        self.dof_norm = nn.LayerNorm(HIDDEN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        visual = self.layer_fusion(x[..., :H6], x[..., H6 : H6 + HM])
        e = self.fusion(torch.cat((visual, self.pose_proj(x[..., H6 + HM :])), -1))
        return self.dof_norm(e + self.dof_adapter(e))
