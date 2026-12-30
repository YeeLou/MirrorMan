"""Remote split of the MirrorMan policies (robojudo/policy/mirrm_latent_policy.py): the vision machine's part (ActorSplit.encode of the
window) + the robot's part (ActorSplit.act with proprioception and heading) must reproduce the export fixture recorded in the
training simulator, like the wired policy does (tests/test_mirrm_policy.py), and the exported forward itself.

    python tests/test_mirrm_latent_policy.py      # or: pytest tests/test_mirrm_latent_policy.py
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

try:
    import pytest
except ImportError:  # allow direct `python tests/test_mirrm_latent_policy.py` without pytest
    pytest = None

from robojudo.config import ASSETS_DIR
from robojudo.policy.mirrm_latent_policy import ActorSplit, tail_dim_of

POLICY_NAMES = ["mirrorman", "mirrorman_no_imu_fb", "mirrorman_no_contact_fine", "mirrorman_mimicnow"]


def _parametrize(*args, **kwargs):
    return pytest.mark.parametrize(*args, **kwargs) if pytest is not None else (lambda fn: fn)


@_parametrize("policy_name", POLICY_NAMES)
def test_split_matches_fixture(policy_name):
    d = ASSETS_DIR / "models/g1/mirrm"
    meta = json.loads((d / f"{policy_name}.json").read_text())
    fx = np.load(d / f"{policy_name}_check.npz")
    model = torch.jit.load(str(d / f"{policy_name}.pt"), map_location="cpu").eval()
    hist = int(meta["obs"]["history_length"])
    K, F = len(meta["video"]["window_offsets_control_steps"]), int(meta["video"]["feature_dim"])
    tail = tail_dim_of(meta)
    split = ActorSplit(model, K, F, sum(n for _, n in meta["obs"]["terms"]) * hist, hist, tail_dim=tail)
    split.check()
    u = fx["u"].astype(np.float32)
    clip = float(meta.get("action_clip", 20.0))
    err_fix = err_full = 0.0
    with torch.no_grad():
        for t in range(len(fx["action"])):
            win = torch.from_numpy(u[fx["window_rows"][t] - int(fx["video_first_frame"])].reshape(1, -1))
            prop = torch.from_numpy(fx["obs_policy"][t][None])
            tail_parts = []
            if meta.get("yaw_feedback") is not None:
                tail_parts.append(torch.from_numpy(fx["yaw_fb"][t][None]).float())
            if meta.get("root_feedback") is not None:
                tail_parts.append(torch.from_numpy(fx["root_fb"][t][None]).float())
            tail_parts.append(torch.from_numpy(fx["heading_cs"][t][None]).float())
            head = torch.cat(tail_parts, 1)
            h = split.encode(win)
            h = torch.from_numpy(h.numpy().astype(np.float32))  # as sent over the network (float32)
            a = split.act(prop, h, head).numpy()[0]
            full = model(torch.cat([prop, win, head], 1)).numpy()[0]
            err_fix = max(err_fix, float(np.abs(np.clip(a, -clip, clip) - fx["action"][t]).max()))
            err_full = max(err_full, float(np.abs(a - full).max()))
    print(f"{policy_name}: {len(fx['action'])} steps, h {split.h_dim}: max |d action| vs fixture {err_fix:.2e}, vs exported forward {err_full:.2e}")
    assert err_fix < 1e-3 and err_full < 1e-4


if __name__ == "__main__":
    for name in POLICY_NAMES:
        test_split_matches_fixture(name)
