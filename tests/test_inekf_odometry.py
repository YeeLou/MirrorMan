"""Unit tests for robojudo/tools/inekf_odometry.py and MujocoEnv(odometry_type='INEKF') + RootFeedback integration."""
from __future__ import annotations

import time

import numpy as np

from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.environment.mujoco_env import MujocoEnv
from robojudo.tools.inekf_odometry import ContactInEKF, G1InEKFOdometry, InEKFCfg, exp_so3


def test_contact_inekf_static_and_constant_walk():
    # 1. Static robot: zero velocity, constant height
    ekf = ContactInEKF(InEKFCfg(dt=0.005))
    fc = np.array([[[-0.05, 0.1, -0.78], [0.12, 0.1, -0.78], [-0.05, 0.06, -0.78], [0.12, 0.06, -0.78]],
                   [[-0.05, -0.1, -0.78], [0.12, -0.1, -0.78], [-0.05, -0.06, -0.78], [0.12, -0.06, -0.78]]])
    rho = np.full((2, 4), 0.005)
    jv = np.zeros((2, 4, 3))
    for _ in range(200):
        p, v, _ = ekf.step(np.zeros(3), np.array([0.0, 0.0, 9.81]), fc, rho, jv)
    assert np.linalg.norm(p) < 1e-4 and np.linalg.norm(v) < 1e-4

    # 2. Constant-velocity walk (0.6 m/s forward): stance foot moves backward at -0.6 m/s in body frame
    ekf2 = ContactInEKF(InEKFCfg(dt=0.005), v0=np.array([0.0, 0.0, 0.0]))
    jv_walk = np.zeros((2, 4, 3))
    jv_walk[0, :, 0] = -0.6
    fc_walk = fc.copy()
    fc_walk[1, :, 2] = -0.70  # right foot in swing
    for _ in range(400):  # 2.0 s
        p, v, _ = ekf2.step(np.zeros(3), np.array([0.0, 0.0, 9.81]), fc_walk, rho, jv_walk)
    assert abs(v[0] - 0.6) < 0.02
    assert abs(p[0] - 1.2) < 0.08


def test_inekf_polling_thread():
    cfg = G1MujocoEnvCfg(headless=True)
    odom = G1InEKFOdometry(cfg.xml, hz=200.0)
    q0 = np.zeros(29, dtype=np.float64)
    qd0 = np.zeros(29, dtype=np.float64)
    odom.start_polling(lambda: (np.zeros(3), np.array([0.0, 0.0, 9.81]), q0, qd0, np.array([1.0, 0.0, 0.0, 0.0])))
    time.sleep(0.12)
    odom.stop()
    assert odom.is_valid and odom.steps >= 10
    assert np.linalg.norm(odom.pos[:2]) < 0.01
    assert 0.65 < odom.pos[2] < 0.90


def test_mujoco_env_inekf_odometry_tracks_pelvis():
    cfg = G1MujocoEnvCfg(headless=True, odometry_type="INEKF", inekf_hz=200)
    env = MujocoEnv(cfg_env=cfg)
    try:
        env.reset()
        pd_target = env.default_pos.copy()
        for k in range(100):  # 2.0 s standing + slight knee bend
            t = k * 0.02
            tgt = pd_target.copy()
            tgt[3] += 0.12 * np.sin(2.0 * np.pi * 0.5 * t)
            tgt[9] += 0.12 * np.sin(2.0 * np.pi * 0.5 * t)
            env.step(tgt)
        est_xy = env.base_pos[:2]
        true_quat = env.data.qpos.astype(np.float32)[3:7][[1, 2, 3, 0]]
        _, true_pos = env.base_align.align_transform(true_quat, env.data.qpos.astype(np.float32)[:3])
        err_xy = float(np.linalg.norm(est_xy - true_pos[:2]))
        assert err_xy < 0.05, f"InEKF standing/squat xy drift too large: {err_xy:.4f} m"
    finally:
        env.shutdown()


if __name__ == "__main__":
    test_contact_inekf_static_and_constant_walk()
    test_inekf_polling_thread()
    test_mujoco_env_inekf_odometry_tracks_pelvis()
    print("test_inekf_odometry ok")
