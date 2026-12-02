"""Checks of PhpWalkPolicy (G1 PHP walking policy, TienKung-Lab DWAQ; default D2 model_20997, former C model_19998)
against its training environment's definitions (legged_lab/envs/g1/g1_dwaq_env.py, tasks
g1_dwaq_yaw_v2_php_d2_upper_stable / g1_dwaq_yaw_v2_php_c_staged_yaw):

  * the default config uses the D2 weights, which share layout, gains and scales with C; the TorchScript export equals
    the checkpoint's ActorCritic_DWAQ forward (encoder means), when PHP_WALK_CKPT points at the (unreleased) D2
    training checkpoint;
  * observation layout: [ang vel, projected gravity, command, q - q0, qd, last raw action, sin(2 pi phase_L, R),
    cos(2 pi phase_L, R)], gait clock t = k * 0.02 s from k = 0, right leg offset 0.5; 5-frame history oldest first,
    filled with the first frame after a reset;
  * action = raw * per-joint scale, raw action fed back; command mapping of the sticks / keyboard;
  * the switch configs use AMO as policy 0 and PHP walking as policy 2 (backup).

    pytest tests/test_php_walk_policy.py
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from box import Box

from robojudo.config import ASSETS_DIR
from robojudo.config.g1.policy.g1_php_walk_policy_cfg import G1PhpWalkPolicyCfg
from robojudo.policy.php_walk_policy import PhpWalkPolicy

CKPT = Path(os.environ.get("PHP_WALK_CKPT", "/nonexistent"))  # training checkpoint (not released): export check only
META = json.loads((ASSETS_DIR / "models/g1/php_walk/php_walk_d2.json").read_text())


def env_data(rng, n=29):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return Box({"dof_pos": rng.normal(size=n), "dof_vel": rng.normal(size=n), "base_quat": q, "base_ang_vel": rng.normal(size=3),
                "base_pos": np.zeros(3)})  # fmt: skip


def make():
    return PhpWalkPolicy(cfg_policy=G1PhpWalkPolicyCfg(), device="cpu")


def test_default_is_d2():
    assert G1PhpWalkPolicyCfg().policy_name == "php_walk_d2" and META["source"]["iteration"] == 20997
    c = json.loads((ASSETS_DIR / "models/g1/php_walk/php_walk_c.json").read_text())
    for k in ("joint_names", "default_joint_pos", "stiffness", "damping", "effort_limit", "action_scale", "gait_phase"):
        assert c[k] == META[k], k  # C and D2 share layout, gains and scales: switching weights changes nothing else


@pytest.mark.skipif(not CKPT.exists(), reason="training checkpoint not on this machine (PHP_WALK_CKPT)")
def test_export_matches_checkpoint():
    assert hashlib.sha256(CKPT.read_bytes()).hexdigest() == META["source"]["sha256"]
    sd = {k: v.float() for k, v in torch.load(CKPT, map_location="cpu", weights_only=False)["model_state_dict"].items()}
    elu = torch.nn.functional.elu
    lin = lambda x, k: x @ sd[f"{k}.weight"].T + sd[f"{k}.bias"]  # noqa: E731
    x = torch.randn(64, 500, generator=torch.Generator().manual_seed(1)) * 0.5
    h = elu(lin(elu(lin(x, "encoder.0")), "encoder.2"))
    y = torch.cat((lin(h, "encode_mean_vel"), lin(h, "encode_mean_latent"), x[:, -100:]), -1)
    for i in (0, 2, 4):
        y = elu(lin(y, f"actor.{i}"))
    ref = lin(y, "actor.6")
    model = torch.jit.load(str(ASSETS_DIR / "models/g1/php_walk/php_walk_d2.pt"))
    with torch.no_grad():
        assert float((model(x) - ref).abs().max()) < 1e-5


def test_observation_layout_history_and_clock():
    p = make()
    rng = np.random.default_rng(0)
    frames = []
    for k in range(12):
        d = env_data(rng)
        p.cmd_override = np.array([0.3, -0.2, 0.5])
        obs, extras = p.get_observation(d, Box({}))
        hist = obs.reshape(5, 100)
        f = hist[-1]
        frames.append(f)
        np.testing.assert_allclose(f[0:3], d.base_ang_vel, atol=1e-6)
        x, y, z, w = d.base_quat  # xyzw; projected gravity = R^T (0, 0, -1)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip
        np.testing.assert_allclose(f[3:6], R.T @ np.array([0, 0, -1.0]), atol=1e-5)
        np.testing.assert_allclose(f[6:9], [0.3, -0.2, 0.5], atol=1e-6)
        np.testing.assert_allclose(f[9:38], d.dof_pos - np.asarray(META["default_joint_pos"]), atol=1e-5)
        np.testing.assert_allclose(f[38:67], d.dof_vel, atol=1e-5)
        ph_l = (k * 0.02 % 0.8) / 0.8
        ph = np.array([ph_l, (ph_l + 0.5) % 1.0])
        np.testing.assert_allclose(f[96:100], np.r_[np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)], atol=1e-5)
        if k == 0:  # history filled with the first frame
            np.testing.assert_allclose(hist, np.repeat(f[None], 5, 0))
        else:
            np.testing.assert_allclose(hist[-2], frames[-2])
        a = p.get_action(obs)
        # returned target offset = clip(raw, +-action_clip) * scale; the observation keeps the raw action
        np.testing.assert_allclose(
            a, np.clip(p.last_action, -10.0, 10.0) * np.asarray(META["action_scale"]), rtol=1e-5, atol=1e-6
        )
        if k > 0:
            np.testing.assert_allclose(f[67:96], prev_raw, atol=1e-6)  # noqa: F821 (raw action of the previous step)
        else:
            np.testing.assert_allclose(f[67:96], 0.0)
        prev_raw = p.last_action.copy()  # noqa: F841
    p.reset()
    obs, _ = p.get_observation(env_data(rng), Box({}))
    assert p.k == 1 and np.allclose(obs.reshape(5, 100)[-1][67:96], 0.0)


def test_commands():
    p = make()
    r = p.ranges
    ax = lambda lx, ly, rx: Box({"UnitreeCtrl": {"axes": {"LeftX": lx, "LeftY": ly, "RightX": rx, "RightY": 0.0}}})  # noqa: E731
    np.testing.assert_allclose(p._get_commands(ax(0.0, 1.0, 0.0)), [r[0, 1], 0, 0], atol=1e-6)  # stick forward
    np.testing.assert_allclose(p._get_commands(ax(0.0, -1.0, 0.0)), [r[0, 0], 0, 0], atol=1e-6)
    np.testing.assert_allclose(
        p._get_commands(ax(1.0, 0.0, 0.0)), [0, r[1, 0], 0], atol=1e-6
    )  # stick right -> move right (-y)
    np.testing.assert_allclose(
        p._get_commands(ax(0.0, 0.0, -1.0)), [0, 0, r[2, 1]], atol=1e-6
    )  # right stick left -> turn left (+yaw)
    np.testing.assert_allclose(p._get_commands(ax(0.01, 0.0, 0.0)), [0, 0, 0], atol=1e-6)  # dead zone
    kb = lambda name: Box({"KeyboardCtrl": {"keyboard_event": [{"type": "keyboard", "name": name, "pressed": True}]}})  # noqa: E731
    for _ in range(3):
        p._get_commands(kb("w"))
    np.testing.assert_allclose(p._get_commands(kb("q")), [0.3, 0, 0.1], atol=1e-6)
    np.testing.assert_allclose(p._get_commands(kb("x")), [0, 0, 0])
    p.cmd_override = np.array([5.0, -5.0, 5.0])
    np.testing.assert_allclose(p._get_commands(Box({})), [r[0, 1], r[1, 0], r[2, 1]])
    assert np.all(r[:, 0] >= np.array([-0.8, -0.6, -1.0])) and np.all(
        r[:, 1] <= np.array([1.1, 0.6, 1.0])
    )  # inside training


def test_switch_configs_default_walking():
    from robojudo.config.config_manager import ConfigManager

    for name in ("mirrorman_switch", "mirrorman_switch_real"):
        cfg = ConfigManager(config_name=name).get_cfg()
        names = [type(c).__name__ for c in cfg.policies]
        assert names == ["G1AmoPolicyCfg", "G1MirrorManPolicyCfg", "G1PhpWalkPolicyCfg"], names
        trig = cfg.ctrl[0].triggers_extra
        assert trig.get("2" if name == "mirrorman_switch" else "Start") == "[POLICY_SWITCH],1"
        assert trig.get("3" if name == "mirrorman_switch" else "Right") == "[POLICY_SWITCH],2"
        # same PD gains as the video policy (no gain change on a switch)
        walk = cfg.policies[2].obs_dof
        assert np.allclose(walk.stiffness, META["stiffness"]) and np.allclose(
            walk.default_pos, META["default_joint_pos"]
        )


if __name__ == "__main__":
    test_default_is_d2()
    test_export_matches_checkpoint()
    test_observation_layout_history_and_clock()
    test_commands()
    test_switch_configs_default_walking()
    print("ok")
