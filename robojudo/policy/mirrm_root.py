"""Root-position feedback of the MirrorMan policies trained with it (export meta "root_feedback").
Every control step the actor gets 2 more inputs,
before the heading (cos, sin):

    dp = Rz(-(yaw - yaw0)) [ d_person - d_robot ],  clipped to +-1 m
    d_person = Rz(-yaw_h0) (p_person - p_person(0))    the person's displacement in its first-frame heading frame
    d_robot  = Rz(-yaw_r0) (p_robot  - p_robot(0))     the robot's displacement in its own first-frame heading frame

i.e. how far the robot is behind the person since the start, in the robot's current heading frame. yaw = the robot's
pelvis yaw from its IMU (training: the hip-line heading, fixed to the pelvis), yaw0 its first value.

Person: VIMO's translation in the vision machine's gravity-aligned camera frame G (camera tilt removed, optical axis at
yaw 0), sent per processed frame; yaw_h0 = BRplus' first-frame heading of the person (the heading input's br_yaw0).

Robot root displacement sources:
  * "odometry" (mainline default, robot does not need to be in camera view): d_robot comes directly from onboard
    neural IMU-history odometry (robojudo/tools/imu_net_odometry.py), whose frame yaw matches the pelvis IMU.
  * "camera" (optional external camera fix fusion): fuses external robot torso fixes (x, y, yaw, age_s) in G with
    onboard odometry via time constant fuse_tau_s.

Wire format of the per-frame / per-step root block (little endian, after HEAD + features or MSG + h when the robot asked
for it): ROOT = uint8 flags (1 person valid, 2 robot valid) + float32 person x, y [m, G] + float32 robot torso x, y [m, G],
torso yaw [rad, G] + float32 age of the robot fix at send time [s].
"""

from __future__ import annotations

import math
import struct
from collections import deque
from dataclasses import dataclass

import numpy as np

ROOT = struct.Struct("<Bffffff")
F_PERSON, F_ROBOT = 1, 2


def pack_root(person_xy, robot_fix, age_s: float = 0.0) -> bytes:
    """person_xy (2,) or None; robot_fix (x, y, torso yaw) or None."""
    f = (F_PERSON if person_xy is not None else 0) | (F_ROBOT if robot_fix is not None else 0)
    px, py = (float(person_xy[0]), float(person_xy[1])) if person_xy is not None else (0.0, 0.0)
    rx, ry, ryaw = (float(robot_fix[0]), float(robot_fix[1]), float(robot_fix[2])) if robot_fix is not None else (0.0, 0.0, 0.0)
    return ROOT.pack(f, px, py, rx, ry, ryaw, float(age_s))


def unpack_root(b: bytes):
    """-> (person_xy (2,) or None, robot_fix (x, y, torso yaw) or None, age_s)."""
    f, px, py, rx, ry, ryaw, age = ROOT.unpack(b)
    return (np.array([px, py]) if f & F_PERSON else None), ((rx, ry, ryaw) if f & F_ROBOT else None), age


def rot(v, a: float) -> np.ndarray:
    """Rz(a) v for 2-d v."""
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class RootFeedbackCfg:
    robot_source: str = "camera"  # camera (version A) | odometry (version B)
    clip: float = 1.0  # m, as training
    fuse_tau_s: float = 1.0  # camera + odometry: a fix corrects q by 1 - exp(-dt_fix / fuse_tau_s) of its innovation
    cam_smooth_s: float = 0.05  # camera without odometry: exponential smoothing of the fixes (adds to the latency)
    gate_m: float = 0.5  # camera + odometry: fixes farther than this from the prediction are dropped
    gate_yaw: float = 0.26  # rad: fixes whose yaw disagrees with the IMU's by more (after 10 fixes) are dropped
    init_s: float = 0.5  # camera: the first position is the mean of the fixes of the first init_s (moved back by the odometry)
    history_s: float = 1.0  # predictions kept to compare a fix at its capture time


class RootFeedback:
    """Robot side. reset(yaw_h0) at the start of a video session; then per control step
        dp = step(t, yaw, person_xy, fix, odo_xy)
    t: robot wall clock [s]; yaw: pelvis yaw from the IMU [rad]; person_xy: the person's newest position in G (None:
    unknown yet / unchanged); fix: a NEW camera fix (t_capture on the robot clock, x, y, pelvis yaw in G) or None;
    odo_xy: onboard odometry position (its frame's yaw = the IMU yaw) or None."""

    def __init__(self, cfg: RootFeedbackCfg | None = None):
        self.cfg = cfg or RootFeedbackCfg()
        assert self.cfg.robot_source in ("camera", "odometry"), self.cfg.robot_source
        self.reset()

    def reset(self, yaw_h0: float | None = None):
        self.yaw_h0 = yaw_h0
        self.p_h0 = None
        self.d_h = np.zeros(2)
        self.yaw0 = None
        self.o_sum, self.n_o = np.zeros(2), 0  # circular sum of (pelvis yaw in G - IMU yaw) over the camera fixes
        self.odo0 = self.odo = None  # odometry: first / newest position (its frame's yaw = the IMU's)
        self.odo_hist: deque = deque()  # (t, odometry position): the odometry at a fix's capture time
        # camera: the robot's position in G is p(t) = q0 + rot(odo(t) - odo0, o) + corr with odometry, q (smoothed fixes)
        # without; q0 = p at the first step, from the fixes of the first init_s (moved back by the odometry, or a line fit)
        self.q0, self.q0_sum, self.q0_n, self.t_first, self.init = None, np.zeros(2), 0, None, []
        self.t_start = None  # robot clock at the first step
        self.corr = np.zeros(2)
        self.q = None
        self.t_fix = None
        self.n = {"steps": 0, "fixes": 0, "gated": 0, "gated_yaw": 0, "no_robot": 0}

    def _dt_fix(self, t_cap: float) -> float:
        """Time since the previous fix (capped: after a gap a fix counts as one 0.2 s step)."""
        return 1.0 / 30.0 if self.t_fix is None else min(max(t_cap - self.t_fix, 1e-3), 0.2)

    @property
    def o(self) -> float | None:
        return None if not self.o_sum.any() else math.atan2(self.o_sum[1], self.o_sum[0])

    def _odo_at(self, t_cap: float) -> np.ndarray:
        for tt, oo in reversed(self.odo_hist):
            if tt <= t_cap:
                return oo
        return self.odo_hist[0][1]

    def _odometry(self, t: float, odo_xy) -> None:
        if odo_xy is None:
            return
        self.odo = np.asarray(odo_xy, np.float64)
        if self.odo0 is None:
            self.odo0 = self.odo.copy()
        self.odo_hist.append((t, self.odo.copy()))
        while self.odo_hist[0][0] < t - self.cfg.history_s:
            self.odo_hist.popleft()

    def _camera(self, yaw: float, fix) -> None:
        c = self.cfg
        if fix is None:
            return
        t_cap, fx, fy, fyaw = fix
        z = np.array([fx, fy], np.float64)
        off = wrap(fyaw - yaw)  # the fix's yaw is a few frames old: negligible in the mean over many fixes
        if self.n_o >= 10 and abs(wrap(off - self.o)) > c.gate_yaw:
            # a small tag's other pose solution (normal mirrored about the line of sight): its torso origin is off too
            self.n["gated_yaw"] += 1
            return
        self.o_sum += np.array([math.cos(off), math.sin(off)])
        self.n_o += 1
        odo = self.odo0 is not None
        D = rot(self._odo_at(t_cap) - self.odo0, self.o) if odo else np.zeros(2)  # odometry displacement since the start, in G
        smooth = 1.0 if c.cam_smooth_s <= 0 else 1.0 - math.exp(-self._dt_fix(t_cap) / c.cam_smooth_s)
        if self.t_first is None:
            self.t_first = t_cap
        if t_cap - self.t_first <= c.init_s:
            if odo:  # each fix moved back to the start by the odometry
                self.q0_sum += z - D
                self.q0_n += 1
                self.q0 = self.q0_sum / self.q0_n
            else:  # no odometry: a straight line through the first fixes, at the first step's time
                self.init.append((t_cap - self.t_start, z))
                ts = np.array([a for a, _ in self.init])
                zs = np.stack([b for _, b in self.init])
                if len(ts) >= 3 and np.ptp(ts) > 0.05:
                    A = np.stack([np.ones_like(ts), ts], 1)
                    self.q0 = np.linalg.lstsq(A, zs, rcond=None)[0][0]
                else:
                    self.q0 = zs.mean(0)
        elif odo:  # a slow correction of the odometry's drift, compared at the fix's capture time
            innov = z - (self.q0 + D + self.corr)
            if np.linalg.norm(innov) > c.gate_m:
                self.n["gated"] += 1
            else:
                self.corr = self.corr + (1.0 - math.exp(-self._dt_fix(t_cap) / c.fuse_tau_s)) * innov
        if not odo:
            self.q = z.copy() if self.q is None else self.q + smooth * (z - self.q)
        self.t_fix = t_cap
        self.n["fixes"] += 1

    def d_robot(self) -> np.ndarray | None:
        """The robot's displacement since the first step in its first-frame heading frame (None: not known yet)."""
        if self.cfg.robot_source == "camera":
            if self.q0 is None:
                return None
            if self.odo0 is not None:  # = rot(p - q0, -(yaw0 + o)) with p = q0 + rot(odo - odo0, o) + corr
                return rot(self.odo - self.odo0, -self.yaw0) + rot(self.corr, -(self.yaw0 + self.o))
            return rot(self.q - self.q0, -(self.yaw0 + self.o))
        if self.odo0 is None:
            return None
        return rot(self.odo - self.odo0, -self.yaw0)

    def step(self, t: float, yaw: float, person_xy=None, fix=None, odo_xy=None) -> np.ndarray:
        c = self.cfg
        self.n["steps"] += 1
        if self.yaw0 is None:
            self.yaw0, self.t_start = yaw, t
        if person_xy is not None and self.yaw_h0 is not None:
            p = np.asarray(person_xy, np.float64)
            if self.p_h0 is None:
                self.p_h0 = p.copy()
            self.d_h = rot(p - self.p_h0, -self.yaw_h0)
        self._odometry(t, odo_xy)
        if c.robot_source == "camera":
            self._camera(yaw, fix)
        d_r = self.d_robot()
        if self.p_h0 is None or d_r is None:
            self.n["no_robot"] += int(d_r is None)
            return np.zeros(2, np.float32)  # nothing to compare yet: "on track"
        return np.clip(rot(self.d_h - d_r, -(yaw - self.yaw0)), -c.clip, c.clip).astype(np.float32)
