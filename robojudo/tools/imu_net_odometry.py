"""Neural IMU + proprioception history trajectory estimator for Unitree G1 (pelvis IMU + joint encoders, 50 Hz).

Loads an exported TorchScript ``<name>_traj.pt`` (50 Hz causal neural IMU trajectory estimator)
and integrates its 50 Hz local chord velocity predictions into the robot's
global trajectory without analytical foot-contact thresholds or runtime MuJoCo FK.

High-rate (200-500 Hz) IMU accelerometer readings arriving between 50 Hz ticks are averaged over each 20 ms control
interval to match the exact 20 ms anti-aliased specific force used during training.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import torch


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert a (w, x, y, z) quaternion to a 3x3 rotation matrix."""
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

H_IMU = 63
IMU_FEAT_DIM = 98
GRAV = 9.81
CONTROL_DT = 0.02


class G1ImuNetOdometry:
    """Thread-safe 50 Hz neural IMU-history trajectory estimator compatible with MujocoEnv, UnitreeEnv, and UnitreeCppEnv."""

    def __init__(self, model_path: str, dt: float = CONTROL_DT):
        self.model_path = str(model_path)
        self.dt = float(dt)
        self.hz = 1.0 / self.dt
        self.net = torch.jit.load(self.model_path, map_location="cpu").eval()
        if hasattr(self.net, "default_q"):
            self.default_q = self.net.default_q.detach().cpu().numpy().astype(np.float32).reshape(29)
        else:
            self.default_q = np.zeros(29, dtype=np.float32)

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._hist = np.zeros((H_IMU, IMU_FEAT_DIM), dtype=np.float32)
            self._pos = np.zeros(3, dtype=np.float32)
            self._vel_w = np.zeros(3, dtype=np.float32)
            self._a_prev = np.zeros(29, dtype=np.float32)
            self._yaw0: float | None = None
            self._acc_sum = np.zeros(3, dtype=np.float64)
            self._acc_n = 0
            self._steps = 0
            self._valid = False

    def set_prev_action(self, a_prev: np.ndarray) -> None:
        """Optional hook for the policy/env to pass the exact previous raw 29-d action."""
        with self._lock:
            self._a_prev = np.asarray(a_prev, dtype=np.float32).reshape(29).copy()

    def push_imu_acc(self, acc: np.ndarray) -> None:
        """Accumulate a high-rate (200-500 Hz) accelerometer sample for 20 ms anti-aliased averaging."""
        a = np.asarray(acc, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(a)):
            with self._lock:
                self._acc_sum += a
                self._acc_n += 1

    def step_sensors(
        self,
        gyro: np.ndarray,
        acc: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        quat_wxyz: np.ndarray,
        a_prev: np.ndarray | None = None,
        dt: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance one 50 Hz (20 ms) step and update integrated global position and world velocity."""
        step_dt = self.dt if dt is None else float(np.clip(dt, 1e-3, 0.1))
        gyro_f = np.asarray(gyro, dtype=np.float32).reshape(3)
        acc_f = np.asarray(acc, dtype=np.float32).reshape(3)
        q_f = np.asarray(q, dtype=np.float32).reshape(29)
        qd_f = np.asarray(qd, dtype=np.float32).reshape(29)
        quat_f = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
        if not (
            np.all(np.isfinite(gyro_f))
            and np.all(np.isfinite(acc_f))
            and np.all(np.isfinite(q_f))
            and np.all(np.isfinite(qd_f))
            and np.all(np.isfinite(quat_f))
        ):
            with self._lock:
                return self._pos.copy(), self._vel_w.copy()

        R = quat_wxyz_to_mat(quat_f)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))

        with self._lock:
            if a_prev is not None:
                self._a_prev = np.asarray(a_prev, dtype=np.float32).reshape(29).copy()
            if self._acc_n > 0:
                acc_mean = ((self._acc_sum + acc_f.astype(np.float64)) / (self._acc_n + 1)).astype(np.float32)
                self._acc_sum[:] = 0.0
                self._acc_n = 0
            else:
                acc_mean = acc_f

            is_first = self._steps == 0
            if self._yaw0 is None or is_first:
                self._yaw0 = yaw
            dyaw = yaw - self._yaw0

            acc_n = np.clip(acc_mean / GRAV, -6.0, 6.0)
            gyr_n = np.clip(0.25 * gyro_f, -6.0, 6.0)
            grav_n = np.clip(-R[2, :].astype(np.float32), -1.5, 1.5)
            yaw_cs = np.array([np.cos(dyaw), np.sin(dyaw)], dtype=np.float32)
            q_n = np.clip(q_f - self.default_q, -6.0, 6.0)
            qd_n = np.clip(0.05 * qd_f, -6.0, 6.0)
            ap_n = np.clip(self._a_prev, -10.0, 10.0)
            u = np.concatenate([acc_n, gyr_n, grav_n, yaw_cs, q_n, qd_n, ap_n], axis=0).astype(np.float32)

            if is_first:
                self._hist[:] = u[None, :]
                self._pos[:] = 0.0
                self._vel_w[:] = 0.0
            else:
                self._hist[:-1] = self._hist[1:]
                self._hist[-1] = u
                with torch.no_grad():
                    v_loc = self.net(torch.from_numpy(self._hist).unsqueeze(0)).squeeze(0).cpu().numpy().astype(np.float32)
                c, s = float(np.cos(yaw)), float(np.sin(yaw))
                vx_w = c * float(v_loc[0]) - s * float(v_loc[1])
                vy_w = s * float(v_loc[0]) + c * float(v_loc[1])
                vz_w = float(v_loc[2])
                self._vel_w[:] = (vx_w, vy_w, vz_w)
                self._pos[0] += vx_w * step_dt
                self._pos[1] += vy_w * step_dt
                self._pos[2] += vz_w * step_dt

            self._steps += 1
            self._valid = True
            return self._pos.copy(), self._vel_w.copy()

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
            return self._vel_w.copy()

    @property
    def steps(self) -> int:
        with self._lock:
            return self._steps

    def start_polling(self, read_fn) -> None:
        """Background 50 Hz polling thread (accumulates 200 Hz IMU acc between 20 ms ticks) for UnitreeCppEnv."""
        self.stop()
        self._stop_evt.clear()

        def _loop():
            sub_period = 0.005  # 200 Hz anti-alias sampling, stepping network every 4 samples (50 Hz)
            t_next = time.perf_counter()
            t_last_step = None
            sub = 0
            while not self._stop_evt.is_set():
                now = time.perf_counter()
                sample = read_fn()
                if sample is not None:
                    gyro, acc, q, qd, quat_wxyz = sample
                    sub += 1
                    if sub >= 4 or t_last_step is None:
                        dt = self.dt if t_last_step is None else (now - t_last_step)
                        t_last_step = now
                        sub = 0
                        self.step_sensors(gyro, acc, q, qd, quat_wxyz, dt=dt)
                    else:
                        self.push_imu_acc(acc)
                t_next += sub_period
                rem = t_next - time.perf_counter()
                if rem > 0:
                    self._stop_evt.wait(rem)
                else:
                    t_next = time.perf_counter()

        self._thread = threading.Thread(target=_loop, name="g1-imunet-odom", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
