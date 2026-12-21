"""Tests of robojudo/policy/mirrm_root.py (robot side of the root-position feedback):
  * with exact inputs it equals the training root-feedback formula (`train_rfb` below);
  * the camera version recovers the robot's displacement from noisy, late fixes fused with a drifting odometry;
  * the protocol block round-trips.

    python tests/test_mirrm_root.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robojudo.policy.mirrm_root import ROOT, RootFeedback, RootFeedbackCfg, pack_root, rot, unpack_root  # noqa: E402


def train_rfb(p_r, yaw_r, p_r0, yaw_r0, p_h, p_h0, yaw_h0):
    """= rgb2sm.human_reward.root_feedback with exact robot observation (rot_z_inv(v, a) = Rz(-a) v)."""
    d_r = rot(np.asarray(p_r) - p_r0, -yaw_r0)
    d_h = rot(np.asarray(p_h) - p_h0, -yaw_h0)
    return np.clip(rot(d_h - d_r, -(yaw_r - yaw_r0)), -1.0, 1.0)


def trajectory(T=500, seed=0):
    """A robot walking / turning in G (50 Hz) and a person ahead of it, G yaw of the IMU frame = 0.7 rad."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) * 0.02
    yaw_G = 2.6 + 0.6 * np.sin(0.4 * t)  # robot pelvis heading in G
    v = 0.4 + 0.2 * np.sin(0.7 * t)
    p = np.cumsum(np.stack([v * np.cos(yaw_G), v * np.sin(yaw_G)], 1) * 0.02, 0) + [3.0, 0.4]
    ph = p + 0.3 * np.stack([np.sin(0.3 * t), np.cos(0.2 * t)], 1) + rng.normal(0, 0.0, (T, 2))
    return t, p, yaw_G, ph


def test_exact_equals_training():
    t, p, yaw_G, ph = trajectory()
    o = 0.7  # IMU yaw = G yaw - o
    yaw_h0 = yaw_G[0] - 0.2  # the person's first-frame heading (BRplus' estimate), ~ the robot's
    rf = RootFeedback(RootFeedbackCfg(robot_source="camera", cam_smooth_s=0.0, init_s=0.0))
    rf.reset(yaw_h0)
    err = 0.0
    for k in range(len(t)):
        dp = rf.step(t[k], yaw_G[k] - o, ph[k], (t[k], p[k, 0], p[k, 1], yaw_G[k]), None)
        ref = train_rfb(p[k], yaw_G[k], p[0], yaw_G[0], ph[k], ph[0], yaw_h0)
        err = max(err, float(np.abs(dp - ref).max()))
    print(f"exact camera fixes vs training formula: max |d| {err:.2e} m")
    assert err < 1e-5
    # version B with exact odometry (its frame's yaw = the IMU's: odometry = Rz(-o) (p - c))
    rf = RootFeedback(RootFeedbackCfg(robot_source="odometry"))
    rf.reset(yaw_h0)
    err = 0.0
    for k in range(len(t)):
        dp = rf.step(t[k], yaw_G[k] - o, ph[k], None, rot(p[k] - [5.0, -2.0], -o))
        ref = train_rfb(p[k], yaw_G[k], p[0], yaw_G[0], ph[k], ph[0], yaw_h0)
        err = max(err, float(np.abs(dp - ref).max()))
    print(f"exact odometry vs training formula: max |d| {err:.2e} m")
    assert err < 1e-5


def test_camera_fusion():
    """Fixes at ~25 Hz, 60 ms late, 5 cm noise, 0.15 s gaps; tags lost for 1.5 s; odometry with a 2 cm/s bias."""
    t, p, yaw_G, ph = trajectory(T=1500, seed=1)
    rng = np.random.default_rng(2)
    o, yaw_h0 = 0.7, yaw_G[0] + 0.05
    res = {}
    for name, use_odo in (("camera + odometry", True), ("camera only", False)):
        rf = RootFeedback(RootFeedbackCfg(robot_source="camera"))
        rf.reset(yaw_h0)
        odo = rot(p[0], -o)
        errs = []
        for k in range(len(t)):
            if k:
                odo = odo + rot(p[k] - p[k - 1], -o) + np.array([0.02, -0.01]) * 0.02
            lag = 3
            seen = not (600 <= k < 675) and rng.random() < 0.8 and k >= lag
            fix = None
            if seen:
                j = k - lag
                z = p[j] + rng.normal(0, 0.05, 2)
                fix = (t[j], z[0], z[1], yaw_G[j] + rng.normal(0, 0.03))
            dp = rf.step(t[k], yaw_G[k] - o, ph[k], fix, odo if use_odo else None)
            ref = train_rfb(p[k], yaw_G[k], p[0], yaw_G[0], ph[k], ph[0], yaw_h0)
            assert np.abs(ref).max() < 1.0, "test trajectory must stay inside the clip range"
            if k > 100:
                errs.append(np.linalg.norm(dp - ref))
        e = np.array(errs)
        res[name] = e
        print(f"{name}: |dp - exact| median {np.median(e) * 100:.1f} cm, p90 {np.percentile(e, 90) * 100:.1f} cm, max {e.max() * 100:.1f} cm")
    assert np.median(res["camera + odometry"]) < 0.04 and np.percentile(res["camera + odometry"], 90) < 0.08
    # camera only: + the latency (the training models it, the reference here does not) and the hold during the 1.5 s loss
    assert np.median(res["camera only"]) < 0.09


def test_no_input_yet():
    rf = RootFeedback()
    rf.reset(0.3)
    assert np.all(rf.step(0.0, 0.1, None, None, None) == 0)
    assert np.all(rf.step(0.02, 0.1, (1.0, 2.0), None, None) == 0)  # no robot fix yet


def test_protocol():
    b = pack_root((1.5, -0.25), (3.0, 0.5, 2.9), 0.042)
    assert len(b) == ROOT.size == 25
    ph, fix, age = unpack_root(b)
    assert np.allclose(ph, (1.5, -0.25)) and np.allclose(fix, (3.0, 0.5, 2.9), atol=1e-6) and abs(age - 0.042) < 1e-6
    ph, fix, _ = unpack_root(pack_root(None, None))
    assert ph is None and fix is None


if __name__ == "__main__":
    for f in (test_exact_equals_training, test_camera_fusion, test_no_input_yet, test_protocol):
        f()
        print(f.__name__, "ok")
