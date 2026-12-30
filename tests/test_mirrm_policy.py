"""Check the MirrorMan policy against a rollout recorded in the training simulator.

The fixture ``assets/models/g1/mirrm/<policy_name>_check.npz`` (weights package) holds, per control step, the robot
state, the proprioceptive observation, the video frames of the visual window, the heading input and the action of the
training-side policy, plus the clip's causal VIMO features and BRplus' first-frame torso heading. Feeding the recorded
states through this policy (replay source) must reproduce the observation and the actions.

    python tests/test_mirrm_policy.py      # or: pytest tests/test_mirrm_policy.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from box import Box

try:
    import pytest
except ImportError:  # allow direct `python tests/test_mirrm_policy.py` without pytest
    pytest = None

from robojudo.config import ASSETS_DIR
from robojudo.config.g1.policy.g1_mirrm_policy_cfg import (
    G1MirrorManMimicNowPolicyCfg,
    G1MirrorManNoContactFinePolicyCfg,
    G1MirrorManNoImuFbPolicyCfg,
    G1MirrorManPolicyCfg,
)
from robojudo.policy.mirrm_policy import MirrmPolicy

POLICY_NAMES = ["mirrorman", "mirrorman_no_imu_fb", "mirrorman_no_contact_fine", "mirrorman_mimicnow"]
CFGS = {
    "mirrorman": G1MirrorManPolicyCfg,
    "mirrorman_no_imu_fb": G1MirrorManNoImuFbPolicyCfg,
    "mirrorman_no_contact_fine": G1MirrorManNoContactFinePolicyCfg,
    "mirrorman_mimicnow": G1MirrorManMimicNowPolicyCfg,
}


def _parametrize(*args, **kwargs):
    return pytest.mark.parametrize(*args, **kwargs) if pytest is not None else (lambda fn: fn)


@_parametrize("policy_name", POLICY_NAMES)
def test_mirrm_policy_matches_training_env(policy_name):
    fx = np.load(ASSETS_DIR / f"models/g1/mirrm/{policy_name}_check.npz")
    cfg = CFGS[policy_name](policy_name=policy_name, visual_source="replay", autostart=True)
    policy = MirrmPolicy(cfg_policy=cfg, device="cpu")

    n_obs = fx["obs_policy"].shape[1]
    k = len(policy.offsets)
    u = fx["u"].astype(np.float32)
    err_obs = err_win = err_head = err_act = 0.0
    for t in range(len(fx["action"])):
        env_data = Box(
            dof_pos=fx["joint_pos"][t],
            dof_vel=fx["joint_vel"][t],
            base_quat=fx["root_quat"][t][[1, 2, 3, 0]],  # wxyz -> xyzw
            base_ang_vel=fx["root_ang_vel_b"][t],
            base_pos=fx["root_pos"][t],
            torso_quat=fx["torso_quat"][t][[1, 2, 3, 0]],
            torso_pos=None,
            fk_info=None,
        )
        obs, _ = policy.get_observation(env_data, Box())
        policy.get_action(obs)
        win_ref = u[fx["window_rows"][t] - int(fx["video_first_frame"])].reshape(-1)
        err_obs = max(err_obs, float(np.abs(obs[:n_obs] - fx["obs_policy"][t]).max()))
        err_win = max(err_win, float(np.abs(obs[n_obs : n_obs + k * policy.feature_dim] - win_ref).max()))
        tail_parts = []
        if "yaw_fb" in fx.files:
            tail_parts.append(fx["yaw_fb"][t])
        if "root_fb" in fx.files:
            tail_parts.append(fx["root_fb"][t])
        tail_parts.append(fx["heading_cs"][t])
        tail_ref = np.concatenate(tail_parts)
        err_head = max(err_head, float(np.abs(obs[n_obs + k * policy.feature_dim :] - tail_ref).max()))
        err_act = max(err_act, float(np.abs(policy.last_action - fx["action"][t]).max()))
        policy.post_step_callback([])
    n = len(fx["action"])
    print(f"{policy_name}: {n} steps: max |d obs| {err_obs:.2e}, |d window| {err_win:.2e}, |d heading| {err_head:.2e}, |d action| {err_act:.2e}")
    assert err_obs < 1e-3 and err_win < 1e-3 and err_head < 1e-4 and err_act < 1e-3


if __name__ == "__main__":
    for name in POLICY_NAMES:
        test_mirrm_policy_matches_training_env(name)
