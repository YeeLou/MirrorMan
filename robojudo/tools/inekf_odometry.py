"""Proprioceptive contact-aided right-invariant EKF odometry for Unitree G1 (pelvis IMU + joint encoders, >= 200 Hz).

Proprioceptive contact-aided InEKF for deployment in RoboJuDo / MirrorMan
(version B root-position feedback when the robot is outside the camera view, and version A dead-reckoning during
AprilTag dropouts).

  * ContactInEKF: 15-state right-invariant EKF on SE_2(3) + gyro / accelerometer biases with world-z yaw lock
    (unobservable yaw and vertical gyro bias gains zeroed via Joseph-form covariance update) and velocity recapture.
  * G1FootFK: MuJoCo forward kinematics & Jacobian of the 4 contact spheres per foot relative to site imu_in_pelvis.
  * G1InEKFOdometry: converts IMU-site state to pelvis position / world velocity, supports synchronous stepping in
    MujocoEnv (every 5 sim steps at 1 kHz -> 200 Hz) and a >= 200 Hz background polling thread in UnitreeCppEnv.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

logger = logging.getLogger(__name__)

G = np.array([0.0, 0.0, -9.81], dtype=np.float64)
EZ = np.array([0.0, 0.0, 1.0], dtype=np.float64)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


# ------------------------------------------------------------------ SO(3) helpers
def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def exp_so3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    K = skew(w)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * (K @ K)
    return np.eye(3) + (np.sin(th) / th) * K + ((1.0 - np.cos(th)) / (th * th)) * (K @ K)


def jl_so3(w: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3)."""
    th = float(np.linalg.norm(w))
    K = skew(w)
    if th < 1e-8:
        return np.eye(3) + 0.5 * K + (K @ K) / 6.0
    return np.eye(3) + ((1.0 - np.cos(th)) / (th * th)) * K + ((th - np.sin(th)) / (th * th * th)) * (K @ K)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def gravity_align_R0(acc: np.ndarray) -> np.ndarray:
    """Initial roll/pitch rotation matrix with zero yaw from specific force acc (at rest acc ~ R^T [0, 0, +g])."""
    a = np.asarray(acc, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-3:
        return np.eye(3)
    up_b = a / n
    axis = np.cross(up_b, EZ)
    s = float(np.linalg.norm(axis))
    c = float(np.clip(np.dot(up_b, EZ), -1.0, 1.0))
    if s < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    angle = float(np.arctan2(s, c))
    return exp_so3(axis / s * angle)


# ------------------------------------------------------------------ Foot FK
class G1FootFK:
    """Positions and joint-induced velocities of the 4 contact spheres per foot relative to site imu_in_pelvis."""

    def __init__(self, xml_path: str):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis")
        if self.site < 0:
            raise ValueError(f"site 'imu_in_pelvis' not found in {xml_path}")
        self.site_local = m.site_pos[self.site].astype(np.float64).copy()
        self.bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in FEET]
        self.geoms = [
            [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
            for b in self.bodies
        ]
        if not all(len(g) == 4 for g in self.geoms):
            raise ValueError(f"expected 4 contact spheres per foot in {xml_path}, got {[len(g) for g in self.geoms]}")
        self.rho = np.array([[m.geom_size[g][0] for g in gs] for gs in self.geoms], dtype=np.float64)
        self.nq = m.nq - 7
        self.jacp = np.zeros((3, m.nv), dtype=np.float64)

    def __call__(self, q: np.ndarray, qd: np.ndarray):
        m, d = self.m, self.d
        d.qpos[:3] = 0.0
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[7 : 7 + self.nq] = q[: self.nq]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        o = d.site_xpos[self.site].copy()
        c = np.zeros((2, 4, 3), dtype=np.float64)
        jv = np.zeros((2, 4, 3), dtype=np.float64)
        qd_ = np.asarray(qd[: self.nq], dtype=np.float64)
        for f, gs in enumerate(self.geoms):
            for j, g in enumerate(gs):
                pt = d.geom_xpos[g].copy()
                c[f, j] = pt - o
                mujoco.mj_jac(m, d, self.jacp, None, pt, self.bodies[f])
                jv[f, j] = self.jacp[:, 6 : 6 + self.nq] @ qd_
        return c, self.rho, jv


# ------------------------------------------------------------------ Right-Invariant EKF
@dataclass
class InEKFCfg:
    dt: float = 0.005
    gyro_nd: float = 0.004
    acc_nd: float = 0.04
    gyro_rw: float = 1e-4
    acc_rw: float = 1e-3
    pos_nd: float = 1e-4
    P0_rp: float = 0.01
    P0_yaw: float = 1e-6
    P0_v: float = 0.05
    P0_p: float = 1e-6
    P0_bg: float = 0.003
    P0_ba: float = 0.05
    eps_softmin: float = 0.0015
    h_tol: float = 0.025
    h_slope: float = 0.09
    d20_tol: float = 0.14
    d60_tol: float = 0.22
    score_min: float = 0.34
    n_consec: int = 3
    resid_max: float = 0.40
    w_e: float = 0.09
    sigma_v0: float = 0.07
    rc_score: float = 0.58
    rc_spread: float = 0.22
    rc_frames: int = 10
    rc_wait: float = 0.05
    rc_dev: float = 0.16
    rc_min: float = 0.35
    rc_max: float = 3.0
    rc_clip: float = 1.5
    rc_var: float = 0.10 ** 2
    use_recapture: bool = True
    use_updates: bool = True
    lock_yaw: bool = True


class ContactInEKF:
    def __init__(self, cfg: InEKFCfg | None = None, R0=None, v0=None, p0=None, n_feet: int = 2):
        self.cfg = c = cfg or InEKFCfg()
        self.R = np.eye(3) if R0 is None else np.array(R0, dtype=np.float64)
        self.v = np.zeros(3) if v0 is None else np.array(v0, dtype=np.float64)
        self.p = np.zeros(3) if p0 is None else np.array(p0, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)
        self.ba = np.zeros(3, dtype=np.float64)
        self.P = np.diag(
            np.r_[
                [c.P0_rp ** 2] * 2,
                c.P0_yaw ** 2,
                [c.P0_v ** 2] * 3,
                [c.P0_p ** 2] * 3,
                [c.P0_bg ** 2] * 3,
                [c.P0_ba ** 2] * 3,
            ]
        )
        self.Q = np.diag(
            np.r_[
                [c.gyro_nd ** 2] * 3,
                [c.acc_nd ** 2] * 3,
                [c.pos_nd ** 2] * 3,
                [c.gyro_rw ** 2] * 3,
                [c.acc_rw ** 2] * 3,
            ]
        )
        self.t = 0.0
        self.t_upd = 0.0
        self.v_inert = np.zeros(3, dtype=np.float64)
        self.q_hist = [deque(maxlen=13) for _ in range(n_feet)]
        self.consec = np.zeros(n_feet, dtype=int)
        self.rc_buf: deque = deque(maxlen=c.rc_frames)
        self.n_feet = n_feet
        self.diag: dict = {}

    def propagate(self, w_m: np.ndarray, f_m: np.ndarray, dt: float | None = None):
        h = self.cfg.dt if dt is None else float(dt)
        w = w_m - self.bg
        a = self.R @ (f_m - self.ba) + G
        R_old = self.R
        A = np.zeros((15, 15), dtype=np.float64)
        A[0:3, 9:12] = -R_old
        A[3:6, 0:3] = skew(G)
        A[3:6, 9:12] = -skew(self.v) @ R_old
        A[3:6, 12:15] = -R_old
        A[6:9, 3:6] = np.eye(3)
        A[6:9, 9:12] = -skew(self.p) @ R_old
        Gm = np.zeros((15, 15), dtype=np.float64)
        Gm[0:3, 0:3] = -R_old
        Gm[3:6, 0:3] = -skew(self.v) @ R_old
        Gm[3:6, 3:6] = -R_old
        Gm[6:9, 0:3] = -skew(self.p) @ R_old
        Gm[6:9, 6:9] = np.eye(3)
        Gm[9:12, 9:12] = np.eye(3)
        Gm[12:15, 12:15] = np.eye(3)
        Phi = np.eye(15) + h * A
        PG = Phi @ Gm
        self.P = Phi @ self.P @ Phi.T + h * (PG @ self.Q @ PG.T)
        self.p = self.p + h * self.v + 0.5 * h * h * a
        self.v = self.v + h * a
        self.R = R_old @ exp_so3(h * w)
        self.v_inert = self.v_inert + h * a
        self.t += h
        return a

    def _apply(self, dx: np.ndarray):
        D = exp_so3(dx[0:3])
        J = jl_so3(dx[0:3])
        self.R = D @ self.R
        self.v = D @ self.v + J @ dx[3:6]
        self.p = D @ self.p + J @ dx[6:9]
        self.bg = self.bg + dx[9:12]
        self.ba = self.ba + dx[12:15]

    def _lock(self, K: np.ndarray) -> np.ndarray:
        K = K.copy()
        K[2, :] = 0.0
        n = self.R.T @ EZ
        K[9:12, :] = (np.eye(3) - np.outer(n, n)) @ K[9:12, :]
        return K

    def candidates(self, w_m: np.ndarray, feet_c: np.ndarray, feet_rho: np.ndarray, feet_jv: np.ndarray):
        c = self.cfg
        n = self.R.T @ EZ
        s = feet_c - feet_rho[..., None] * n
        z = s @ n
        zi = z.min(-1)
        a = np.exp((zi[:, None] - z) / c.eps_softmin)
        a = a / a.sum(-1, keepdims=True)
        r = (a[..., None] * s).sum(1)
        jv = (a[..., None] * feet_jv).sum(1)
        u = np.cross(w_m, r) + jv
        ut = u - np.cross(self.bg, r)
        e = -(self.R @ ut.T).T - self.v
        ia = int(np.argmin(zi))
        hrel = zi - zi[ia]
        ell = np.sqrt(np.maximum(0.0, ((r - r[ia]) ** 2).sum(-1) - hrel ** 2))
        hp = np.maximum(0.0, hrel - np.minimum(c.h_slope, c.h_slope * ell))
        q = (self.R @ ut.T).T + self.v_inert
        d20, d60 = np.zeros(self.n_feet), np.zeros(self.n_feet)
        for i in range(self.n_feet):
            hq = self.q_hist[i]
            hq.append(q[i].copy())
            d20[i] = np.linalg.norm(hq[-1] - hq[-5]) if len(hq) >= 5 else 0.0
            d60[i] = np.linalg.norm(hq[-1] - hq[0]) if len(hq) >= 13 else d20[i] * 3.0
        pi = np.exp(-0.5 * (hp ** 2 / c.h_tol ** 2 + d20 ** 2 / c.d20_tol ** 2 + d60 ** 2 / c.d60_tol ** 2))
        return r, e, pi, {"h": hrel, "d20": d20, "d60": d60}

    def update(self, w_m: np.ndarray, feet_c: np.ndarray, feet_rho: np.ndarray, feet_jv: np.ndarray):
        c = self.cfg
        r, e, score, _ = self.candidates(w_m, feet_c, feet_rho, feet_jv)
        self.consec = np.where(score >= c.score_min, self.consec + 1, 0)
        en = np.linalg.norm(e, axis=-1)
        ok = (self.consec >= c.n_consec) & (en < c.resid_max)
        self.diag = {"score": score, "ok": ok, "e": e, "r": r, "upd": False, "recap": False, "w": np.zeros(self.n_feet)}
        if not c.use_updates:
            return
        if ok.any():
            wt = np.where(ok, score ** 3 / (1.0 + (en / c.w_e) ** 2), 0.0)
            wt = wt / wt.sum()
            eb, rb, sb = (wt[:, None] * e).sum(0), (wt[:, None] * r).sum(0), float((wt * score).sum())
            sig = c.sigma_v0 * np.sqrt(1.0 + (np.linalg.norm(eb) / c.w_e) ** 2) / max(0.2, sb)
            H = np.zeros((3, 15), dtype=np.float64)
            H[:, 3:6] = np.eye(3)
            H[:, 9:12] = self.R @ skew(rb)
            S = H @ self.P @ H.T + (sig ** 2) * np.eye(3)
            K = self.P @ H.T @ np.linalg.inv(S)
            if c.lock_yaw:
                K = self._lock(K)
            self._apply(K @ eb)
            IKH = np.eye(15) - K @ H
            self.P = IKH @ self.P @ IKH.T + (sig ** 2) * (K @ K.T)
            self.P = 0.5 * (self.P + self.P.T)
            self.t_upd = self.t
            self.rc_buf.clear()
            self.diag.update(upd=True, w=wt)
            return
        if not c.use_recapture:
            return
        hi = score >= c.rc_score
        if not hi.any():
            self.rc_buf.clear()
            return
        wt = np.where(hi, score ** 3, 0.0)
        wt = wt / wt.sum()
        em = (wt[:, None] * e).sum(0)
        if np.all(np.linalg.norm(e[hi] - em, axis=-1) <= c.rc_spread):
            self.rc_buf.append(em)
        else:
            self.rc_buf.clear()
            return
        if len(self.rc_buf) == c.rc_frames and self.t - self.t_upd >= c.rc_wait:
            E = np.array(self.rc_buf)
            dev = float(np.linalg.norm(np.diff(E, axis=0), axis=-1).max())
            mean = E.mean(0)
            mn = float(np.linalg.norm(mean))
            if dev < c.rc_dev and c.rc_min <= mn <= c.rc_max:
                self.v = self.v + mean * min(1.0, c.rc_clip / mn)
                self.P[3:6, 3:6] += c.rc_var * np.eye(3)
                self.rc_buf.clear()
                self.diag["recap"] = True

    def step(self, w_m: np.ndarray, f_m: np.ndarray, feet_c=None, feet_rho=None, feet_jv=None, dt: float | None = None):
        self.propagate(w_m, f_m, dt=dt)
        if feet_c is not None:
            self.update(w_m, feet_c, feet_rho, feet_jv)
        return self.p, self.v, self.R


# ------------------------------------------------------------------ RoboJuDo Wrapper (sim & real thread)
class G1InEKFOdometry:
    """High-rate (>= 200 Hz) pelvis odometry wrapper for MujocoEnv (synchronous) and UnitreeCppEnv (background thread)."""

    def __init__(self, xml_path: str, hz: float = 200.0, cfg: InEKFCfg | None = None):
        self.xml_path = xml_path
        self.hz = float(hz)
        self.cfg = cfg or InEKFCfg(dt=1.0 / self.hz)
        self.fk = G1FootFK(xml_path)
        self._lock = threading.Lock()
        self._ekf: ContactInEKF | None = None
        self._pos = np.zeros(3, dtype=np.float32)
        self._vel_world = np.zeros(3, dtype=np.float32)
        self._R = np.eye(3, dtype=np.float64)
        self._valid = False
        self._steps = 0
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def reset(self):
        with self._lock:
            self._ekf = None
            self._pos = np.zeros(3, dtype=np.float32)
            self._vel_world = np.zeros(3, dtype=np.float32)
            self._R = np.eye(3, dtype=np.float64)
            self._valid = False
            self._steps = 0

    def step_sensors(
        self,
        gyro: np.ndarray,
        acc: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        quat_wxyz: np.ndarray | None = None,
        dt: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        w_m = np.asarray(gyro, dtype=np.float64)
        f_m = np.asarray(acc, dtype=np.float64)
        q_ = np.asarray(q, dtype=np.float64)
        qd_ = np.asarray(qd, dtype=np.float64)
        feet_c, feet_rho, feet_jv = self.fk(q_, qd_)

        with self._lock:
            if self._ekf is None:
                R0 = quat_wxyz_to_mat(quat_wxyz) if quat_wxyz is not None else gravity_align_R0(f_m)
                n0 = R0.T @ EZ
                s0 = feet_c - feet_rho[..., None] * n0
                min_z_imu = float((s0 @ n0).min())
                # pelvis position relative to IMU site in world is -R0 @ site_local; choose p0_imu so lowest foot sphere is at z = 0
                p0_imu = np.array([0.0, 0.0, -min_z_imu], dtype=np.float64) + (R0 @ self.fk.site_local)
                p0_imu[:2] = (R0 @ self.fk.site_local)[:2]
                self._ekf = ContactInEKF(self.cfg, R0=R0, v0=np.zeros(3), p0=p0_imu)
                p_imu, v_imu, R = self._ekf.p, self._ekf.v, self._ekf.R
            else:
                p_imu, v_imu, R = self._ekf.step(w_m, f_m, feet_c, feet_rho, feet_jv, dt=dt)

            site_w = R @ self.fk.site_local
            p_pelvis = p_imu - site_w
            w_corr = w_m - self._ekf.bg
            v_pelvis = v_imu - R @ np.cross(w_corr, self.fk.site_local)
            self._pos = p_pelvis.astype(np.float32)
            self._vel_world = v_pelvis.astype(np.float32)
            self._R = R.copy()
            self._valid = True
            self._steps += 1
            return self._pos.copy(), self._vel_world.copy()

    def start_polling(self, sample_fn) -> None:
        """Start a daemon thread calling sample_fn() -> (gyro, acc, q, qd, quat_wxyz) at self.hz (>= 200 Hz)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        period = 1.0 / self.hz

        def _loop():
            t_prev = None
            t_next = time.perf_counter()
            while not self._stop_evt.is_set():
                now = time.perf_counter()
                try:
                    sample = sample_fn()
                    if sample is not None:
                        gyro, acc, q, qd, quat_wxyz = sample
                        dt = period if t_prev is None else float(np.clip(now - t_prev, 0.001, 0.05))
                        t_prev = now
                        self.step_sensors(gyro, acc, q, qd, quat_wxyz=quat_wxyz, dt=dt)
                except Exception as exc:
                    logger.warning(f"[G1InEKFOdometry] polling error: {exc}")
                t_next += period
                rem = t_next - time.perf_counter()
                if rem > 0:
                    self._stop_evt.wait(rem)
                else:
                    t_next = time.perf_counter()

        self._thread = threading.Thread(target=_loop, name="g1_inekf_odom", daemon=True)
        self._thread.start()
        logger.info(f"[G1InEKFOdometry] started background filter thread at {self.hz:.0f} Hz")

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    @property
    def is_valid(self) -> bool:
        with self._lock:
            return self._valid

    @property
    def pos(self) -> np.ndarray:
        with self._lock:
            return self._pos.copy()

    @property
    def vel_world(self) -> np.ndarray:
        with self._lock:
            return self._vel_world.copy()

    @property
    def steps(self) -> int:
        with self._lock:
            return self._steps
