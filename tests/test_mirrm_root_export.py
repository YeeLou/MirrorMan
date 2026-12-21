"""Root-feedback exports on the robot side, verified using a synthetic root-feedback actor built from mirrorman_no_imu_fb:
the actor's readout MLP gets 2 input columns for dp before the heading (new inputs start at zero weights).
  * zero dp weights: the same actions as the original export for any dp;
  * the remote split (ActorSplit with the 4-d tail [dp, cos, sin]) equals the exported forward;
  * the vision stream (StreamSource, root mode) and the latent stream (LatentSource, root mode) parse the ROOT blocks.

    python tests/test_mirrm_root_export.py
"""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robojudo.config import ASSETS_DIR  # noqa: E402
from robojudo.policy.mirrm_latent_policy import FLAG_END, HELLO as L_HELLO, MAGIC, MSG, ActorSplit, LatentSource  # noqa: E402
from robojudo.policy.mirrm_policy import HEAD, HELLO, StreamSource  # noqa: E402
from robojudo.policy.mirrm_root import ROOT, pack_root  # noqa: E402

NAME = "mirrorman_no_imu_fb"
D = ASSETS_DIR / "models/g1/mirrm"


class FakeRFActor(nn.Module):
    """Exported MirrorMan actor with the readout MLP's first
    layer widened by 2 dp columns before the heading: [proprio | window | dp (2) | cos, sin] -> raw action."""

    def __init__(self, base, k: int, in_dim: int, w_dp: torch.Tensor | None = None):
        super().__init__()
        self.k, self.in_dim = k, in_dim
        self.head, self.rnorm, self.rproj, self.prop, self.dec = base.head, base.rnorm, base.rproj, base.prop, base.dec
        self.register_buffer("idx", base.idx.clone())
        self.register_buffer("mean", base.mean.clone())
        self.register_buffer("std", base.std.clone())
        layers = list(base.rmlp.children())
        l0 = layers[0]
        W, b = l0.weight.detach(), l0.bias.detach()
        first = nn.Linear(W.shape[1] + 2, W.shape[0])
        with torch.no_grad():
            first.weight.copy_(torch.cat([W[:, :-2], torch.zeros(W.shape[0], 2) if w_dp is None else w_dp, W[:, -2:]], 1))
            first.bias.copy_(b)
        self.rmlp = nn.Sequential(first, *layers[1:])
        self.obs_dim = int(base.idx.numel())
        self.hist = 10

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o = x[:, : self.obs_dim][:, self.idx].reshape(-1, self.hist, self.obs_dim // self.hist)
        o = self.prop(((o - self.mean) / self.std).flatten(-2))
        w = x[:, self.obs_dim : self.obs_dim + self.k * self.in_dim].reshape(-1, self.k, self.in_dim)
        h = self.rproj(self.rnorm(self.head(w))).flatten(-2)
        z = torch.tanh(self.rmlp(torch.cat([h, x[:, self.obs_dim + self.k * self.in_dim :]], -1)))
        return self.dec(torch.cat([z, o], -1))


def _export(m: nn.Module, n_in: int):
    """Traced and reloaded, as an export file (the submodules of a loaded TorchScript are callable: ActorSplit)."""
    import io

    buf = io.BytesIO()
    torch.jit.save(torch.jit.trace(m.eval(), torch.zeros(1, n_in)), buf)
    buf.seek(0)
    return torch.jit.load(buf, map_location="cpu").eval()


def _load():
    meta = json.loads((D / f"{NAME}.json").read_text())
    base = torch.jit.load(str(D / f"{NAME}.pt"), map_location="cpu").eval()
    K, F = len(meta["video"]["window_offsets_control_steps"]), int(meta["video"]["feature_dim"])
    return meta, base, K, F


def test_zero_dp_weights_reproduce_the_base():
    meta, base, K, F = _load()
    fx = np.load(D / f"{NAME}_check.npz")
    rf = _export(FakeRFActor(base, K, F), 930 + K * F + 4)
    u = fx["u"].astype(np.float32)
    g = torch.Generator().manual_seed(0)
    err = 0.0
    with torch.no_grad():
        for t in range(0, len(fx["action"]), 25):
            win = torch.from_numpy(u[fx["window_rows"][t] - int(fx["video_first_frame"])].reshape(1, -1))
            prop = torch.from_numpy(fx["obs_policy"][t][None])
            head = torch.from_numpy(fx["heading_cs"][t][None]).float()
            dp = torch.rand(1, 2, generator=g) * 2 - 1
            a0 = base(torch.cat([prop, win, head], 1))
            a1 = rf(torch.cat([prop, win, dp, head], 1))
            err = max(err, float((a0 - a1).abs().max()))
    print(f"zero dp weights vs the original export: max |d action| {err:.2e}")
    assert err < 1e-5


def test_split_with_root_tail():
    meta, base, K, F = _load()
    w_dp = torch.randn(list(base.rmlp.children())[0].weight.shape[0], 2) * 0.1
    rf = _export(FakeRFActor(base, K, F, w_dp), 930 + K * F + 4)
    split = ActorSplit(rf, K, F, 930, 10, tail_dim=4)
    err = split.check()
    # the dp columns matter (non-zero weights): changing dp changes the action
    x = torch.zeros(1, 930 + K * F + 4)
    x[:, -2] = 1.0
    a0 = rf(x)
    x[:, -4] = 0.5
    assert float((rf(x) - a0).abs().max()) > 1e-4
    print(f"split with the [dp, cos, sin] tail vs the exported forward: max |d action| {err:.2e}")


def _serve_once(payload_fn):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]

    def run():
        while True:
            conn, _ = srv.accept()
            first = conn.recv(1)
            if not first:  # connect() probe
                conn.close()
                continue
            payload_fn(conn, first)
            conn.close()
            break
        srv.close()

    threading.Thread(target=run, daemon=True).start()
    return port


def test_stream_root_blocks():
    F = 1556
    got = {}

    def vision(conn, first):
        got["start"] = first
        conn.sendall(HELLO.pack(time.time() + 0.05, 30.0, -1))
        for fr in range(5):
            conn.sendall(HEAD.pack(fr, time.time(), time.time(), 0.3, 0.3) + np.full(F, fr, np.float16).tobytes()
                         + pack_root((fr * 0.1, 1.0), (2.0, -0.5, 3.0) if fr % 2 == 0 else None, 0.04))
        conn.sendall(HEAD.pack(-1, 0.0, 0.0, 0.0, 0.0) + bytes(2 * F) + bytes(ROOT.size))
        time.sleep(0.2)

    port = _serve_once(vision)
    src = StreamSource("127.0.0.1", port, 5.0, 0.26, "torso_link", F, root=True)
    src.start()
    t_end = time.time() + 5
    while not src.ended and time.time() < t_end:
        time.sleep(0.01)
    assert got["start"] == b"R"
    assert np.allclose(src.person(3), (0.3, 1.0)) and np.allclose(src.person(100), (0.4, 1.0))
    fix = src.pop_fix()
    assert fix is not None and np.allclose(fix[1:], (2.0, -0.5, 3.0)) and abs(time.time() - fix[0]) < 2.0
    assert src.pop_fix() is None and src.n_fixes == 3
    assert float(src.get(4)[0]) == 4.0


def test_latent_root_blocks():
    h_dim = 8
    got = {}

    def server(conn, first):
        (n,) = struct.unpack("<H", conn.recv(2))
        got["req"] = json.loads(conn.recv(n).decode())
        conn.sendall(L_HELLO.pack(MAGIC, 1, 0, h_dim))
        for k in range(4):
            conn.sendall(MSG.pack(k, 0, 0.2, 0.0, 30.0, 0.0) + np.full(h_dim, k, np.float32).tobytes()
                         + pack_root((k * 0.2, 0.0), (1.0, 2.0, 0.5) if k == 2 else None, 0.05))
        conn.sendall(MSG.pack(-1, FLAG_END, 0.0, 0.0, 0.0, 0.0) + bytes(4 * h_dim) + bytes(ROOT.size))
        time.sleep(0.2)

    port = _serve_once(server)
    src = LatentSource("127.0.0.1", port, 5.0, NAME, "0" * 16, h_dim, root=True)
    src.start()
    t_end = time.time() + 5
    while not src.ended and time.time() < t_end:
        time.sleep(0.01)
    assert got["req"].get("root") is True
    assert np.allclose(src.person_k(3), (0.6, 0.0)) and np.allclose(src.person_k(10), (0.6, 0.0))
    fix = src.pop_fix()
    assert fix is not None and np.allclose(fix[1:], (1.0, 2.0, 0.5))
    assert float(src.get(2)[0]) == 2.0


if __name__ == "__main__":
    for f in (test_zero_dp_weights_reproduce_the_base, test_split_with_root_tail, test_stream_root_blocks, test_latent_root_blocks):
        f()
        print(f.__name__, "ok")
