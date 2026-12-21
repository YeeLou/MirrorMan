"""Unit tests for robojudo/tools/imu_net_odometry.py and MujocoEnv(odometry_type='IMU_NET')."""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn

from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.environment.mujoco_env import MujocoEnv
from robojudo.tools.imu_net_odometry import G1ImuNetOdometry, H_IMU, IMU_FEAT_DIM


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


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        test_imu_net_odometry_integration_and_rotation(Path(td))
        test_mujoco_env_imu_net_odometry(Path(td))
    print("test_imu_net_odometry ok")
