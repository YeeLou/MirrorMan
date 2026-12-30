"""Unit tests for robojudo/tools/imu_net_odometry.py and MujocoEnv(odometry_type='IMU_NET')."""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pytest
import torch
import torch.nn as nn

from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.config.g1.policy import G1AmoPolicyCfg
from robojudo.environment.mujoco_env import MujocoEnv
from robojudo.policy.amo_policy import AMOPolicy
from robojudo.policy.mirrm_latent_policy import ActorSplit, policy_sha, tail_dim_of
from robojudo.tools.imu_net_odometry import G1ImuNetOdometry, H_IMU, IMU_FEAT_DIM
from robojudo.tools.trt_runtime import trt_available


ROOT = Path(__file__).resolve().parents[1]


class _DummyExportedTrajNet(nn.Module):
    def __init__(self, const_vx: float = 0.5):
        super().__init__()
        self.register_buffer("default_q", torch.zeros(29, dtype=torch.float32))
        self.const_vx = const_vx

    def forward(self, u_hist: torch.Tensor) -> torch.Tensor:
        # Return [const_vx, 0.0, 0.0] m/s in current heading frame
        B = u_hist.shape[0]
        out = torch.zeros(B, 3, dtype=u_hist.dtype)
        out[:, 0] = self.const_vx
        return out


def test_imu_net_odometry_integration_and_rotation(tmp_path):
    pt = tmp_path / "dummy_traj.pt"
    traced = torch.jit.trace(_DummyExportedTrajNet(0.5).eval(), torch.zeros(1, H_IMU, IMU_FEAT_DIM))
    torch.jit.save(traced, str(pt))

    odom = G1ImuNetOdometry(str(pt), dt=0.02)
    q = np.zeros(29, dtype=np.float32)
    qd = np.zeros(29, dtype=np.float32)
    # 90-deg yaw quaternion: w = cos(pi/4), z = sin(pi/4) -> forward (+x local) points along +y world!
    quat90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=np.float64)

    # First step initializes history and keeps pos at (0, 0, 0)
    p0, _ = odom.step_sensors(np.zeros(3), np.array([0.0, 0.0, 9.81]), q, qd, quat90)
    assert np.allclose(p0, 0.0)

    # Next 50 steps (1.0 s) at 0.5 m/s along +y world -> y = +0.50 m
    for _ in range(50):
        odom.push_imu_acc(np.array([0.0, 0.0, 9.81]))
        p, vw = odom.step_sensors(np.zeros(3), np.array([0.0, 0.0, 9.81]), q, qd, quat90)
    assert abs(p[0]) < 1e-4 and abs(p[1] - 0.5) < 1e-4
    assert abs(vw[1] - 0.5) < 1e-4


def test_mujoco_env_imu_net_odometry(tmp_path):
    pt = tmp_path / "dummy_traj.pt"
    traced = torch.jit.trace(_DummyExportedTrajNet(0.25).eval(), torch.zeros(1, H_IMU, IMU_FEAT_DIM))
    torch.jit.save(traced, str(pt))

    cfg = G1MujocoEnvCfg(headless=True, odometry_type="IMU_NET", imu_net_path=str(pt))
    env = MujocoEnv(cfg)
    env.reset()
    q_def = np.array(cfg.dof.default_pos, dtype=np.float32)
    for _ in range(10):
        env.step(q_def)
    assert env.imu_net_odometry is not None and env.imu_net_odometry.is_valid
    assert env.imu_net_odometry.steps >= 10
    env.shutdown()


def test_imunet_hot_switch_between_mirrorman_and_mimicnow():
    traj_main = ROOT / "assets/models/g1/mirrm/mirrorman_traj.pt"
    traj_mn = ROOT / "assets/models/g1/mirrm/mirrorman_mimicnow_traj.pt"
    odom = G1ImuNetOdometry(str(traj_main), dt=0.02, use_trt=False)
    odom.register_model(str(traj_mn))

    q = odom.default_q.copy()
    qd = np.zeros(29, dtype=np.float32)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for _ in range(5):
        p, vw = odom.step_sensors(np.zeros(3), np.array([0.0, 0.0, 9.81]), q, qd, quat)
    assert odom.steps == 5 and np.all(np.isfinite(p)) and np.all(np.isfinite(vw))

    odom.switch_model(str(traj_mn))
    assert odom.steps == 0 and not odom.is_valid
    assert Path(odom.model_path).name == "mirrorman_mimicnow_traj.pt"
    for _ in range(5):
        p2, vw2 = odom.step_sensors(np.zeros(3), np.array([0.0, 0.0, 9.81]), q, qd, quat)
    assert odom.steps == 5 and np.all(np.isfinite(p2)) and np.all(np.isfinite(vw2))


@pytest.mark.skipif(not trt_available(), reason="TensorRT GPU backend not available on this host")
def test_trt_gpu_numerical_parity(monkeypatch):
    monkeypatch.setenv("MIRRORMAN_TRT", "1")
    rng = np.random.default_rng(42)

    # 1. G1ImuNetOdometry parity on both mirrorman_traj.pt and mirrorman_mimicnow_traj.pt
    for name in ("mirrorman_traj.pt", "mirrorman_mimicnow_traj.pt"):
        pt = str(ROOT / "assets/models/g1/mirrm" / name)
        odom_cpu = G1ImuNetOdometry(pt, dt=0.02, use_trt=False)
        odom_trt = G1ImuNetOdometry(pt, dt=0.02, device="cuda", use_trt=True)
        assert odom_trt._trt_runner is not None, f"Expected TensorRT runner for {name}"
        hist = rng.standard_normal((1, H_IMU, IMU_FEAT_DIM), dtype=np.float32) * 0.2
        with torch.no_grad():
            ref = odom_cpu.net(torch.from_numpy(hist)).numpy()
        out = odom_trt._trt_runner.run({"hist": hist})["v_loc"]
        assert np.max(np.abs(out - ref)) < 1e-4, f"{name} TRT parity error too high: {np.max(np.abs(out - ref))}"

    # 2. ActorSplit parity on both legacy rmlp (mirrorman) and act_from_h with leg_fk (mirrorman_mimicnow)
    for policy_name in ("mirrorman", "mirrorman_mimicnow"):
        d = ROOT / "assets/models/g1/mirrm"
        pt = str(d / f"{policy_name}.pt")
        meta = json.loads((d / f"{policy_name}.json").read_text())
        model = torch.jit.load(pt, map_location="cpu").eval()
        hist = int(meta["obs"]["history_length"])
        K, F = len(meta["video"]["window_offsets_control_steps"]), int(meta["video"]["feature_dim"])
        p_dim = sum(n for _, n in meta["obs"]["terms"]) * hist
        tail = tail_dim_of(meta)
        split = ActorSplit(model, K, F, p_dim, hist, tail_dim=tail)
        assert split.enable_trt(policy_name, policy_sha(pt)), f"Expected ActorSplit TensorRT runner for {policy_name}"
        proprio = rng.standard_normal((1, p_dim), dtype=np.float32) * 0.1
        h = rng.standard_normal((1, split.h_dim), dtype=np.float32) * 0.1
        heading = rng.standard_normal((1, tail), dtype=np.float32) * 0.1
        with torch.no_grad():
            ref = split.act(
                torch.from_numpy(proprio),
                torch.from_numpy(h),
                torch.from_numpy(heading),
            ).numpy()[0]
        out = split.act_np(proprio, h, heading)
        assert np.max(np.abs(out - ref)) < 1e-4, f"{policy_name} ActorSplit TRT parity error: {np.max(np.abs(out - ref))}"

    # 3. AMOPolicy parity (adapter + model engines, comparing pure CPU vs TensorRT GPU)
    monkeypatch.setenv("MIRRORMAN_TRT", "0")
    amo_cpu = AMOPolicy(G1AmoPolicyCfg(), device="cpu")
    monkeypatch.setenv("MIRRORMAN_TRT", "1")
    amo_trt = AMOPolicy(G1AmoPolicyCfg(), device="cpu")
    assert amo_trt._trt_adapter is not None and amo_trt._trt_model is not None
    obs_dim = amo_cpu.n_proprio + len(amo_cpu.demo_obs_template) + amo_cpu.n_priv + amo_cpu.history_len * amo_cpu.n_proprio
    obs_amo = rng.standard_normal(obs_dim, dtype=np.float32) * 0.05
    a_cpu = amo_cpu.get_action(obs_amo)
    a_trt = amo_trt.get_action(obs_amo)
    assert np.max(np.abs(a_trt - a_cpu)) < 1e-4, f"AMO TRT parity error: {np.max(np.abs(a_trt - a_cpu))}"


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        test_imu_net_odometry_integration_and_rotation(Path(td))
        test_mujoco_env_imu_net_odometry(Path(td))
    print("test_imu_net_odometry ok")
