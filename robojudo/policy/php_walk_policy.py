"""G1 velocity-command walking policy from the PHP gait experiments (TienKung-Lab DWAQ), exported by
the training repository. Default weights: D2 model_20997 (php_walk_d2: C fine-tuned with upper-body /
waist smoothness rewards); before: group C model_19998 (php_walk_c, B rewards + staged yaw curriculum). Same network and
observation for both.

Observation (training env legged_lab/envs/g1/g1_dwaq_env.py, all scales 1.0, IsaacLab joint order), 100 per frame:
    base angular velocity (pelvis frame, 3), projected gravity (3), command (vx, vy, yaw rate; 3),
    joint_pos - default (29), joint_vel (29), last raw action (29),
    sin(2 pi phase_L), sin(2 pi phase_R), cos(2 pi phase_L), cos(2 pi phase_R)
with the gait clock phase_L = (t % 0.8) / 0.8, phase_R = (phase_L + 0.5) % 1, t = k * 0.02 s since reset (k = 0 for the
first observation). The model input is the last 5 frames, oldest first (the DWAQ encoder's history; the actor reads the
newest frame); after a reset the history is filled with the first frame (IsaacLab CircularBuffer). Action: joint
target = default + action * per-joint scale, no clipping in training (``action_clip`` here is a safety bound only).

Commands: Unitree remote / joystick sticks (LeftY = forward, LeftX = lateral, RightX = yaw, as UnitreePolicy), or
keyboard steps in simulation (w / s: vx +- 0.1, a / d: vy +- 0.1, q / e: yaw +- 0.1, x: stop), clipped to the
configured ranges (inside the training ranges vx [-0.8, 1.1], vy [-0.6, 0.6], yaw [-1, 1]). ``cmd_override`` (3,)
replaces them (scripted evaluation).
"""

from __future__ import annotations

import json
import logging

import numpy as np
import torch

from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import PhpWalkPolicyCfg
from robojudo.utils.util_func import command_remap, get_gravity_orientation

logger = logging.getLogger(__name__)


@policy_registry.register
class PhpWalkPolicy(Policy):
    cfg_policy: PhpWalkPolicyCfg

    NUM_OBS = 100
    HIST = 5

    def __init__(self, cfg_policy: PhpWalkPolicyCfg, device: str = "cpu"):
        super().__init__(cfg_policy=cfg_policy, device=device)
        self.meta = json.loads(open(self.cfg_policy.policy_meta_file).read())
        names = list(self.cfg_policy.obs_dof.joint_names)
        if names != self.meta["joint_names"] or list(self.cfg_policy.action_dof.joint_names) != names:
            raise ValueError("PhpWalkPolicy: DoF config joint order differs from the exported policy's")
        if not np.allclose(self.default_dof_pos, self.meta["default_joint_pos"], atol=1e-6):
            raise ValueError("PhpWalkPolicy: default pose differs from the exported policy's")
        self.action_scales = np.asarray(self.meta["action_scale"], dtype=np.float32)
        self.period = float(self.meta["gait_phase"]["period_s"])
        self.offset = float(self.meta["gait_phase"]["offset"])
        self.ranges = np.asarray(
            [self.cfg_policy.vx_range, self.cfg_policy.vy_range, self.cfg_policy.wz_range], dtype=np.float32
        )
        self.cmd_override: np.ndarray | None = None
        self.key_cmd = np.zeros(3, dtype=np.float32)
        self.reset()

    def reset(self):
        self.k = 0  # control steps since reset (gait clock)
        self.hist: np.ndarray | None = None
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.cmd = np.zeros(3, dtype=np.float32)

    def post_step_callback(self, commands=None):
        pass

    # ------------------------------------------------------------------ commands
    def _get_commands(self, ctrl_data) -> np.ndarray:
        if self.cmd_override is not None:
            return np.clip(np.asarray(self.cmd_override, dtype=np.float32), self.ranges[:, 0], self.ranges[:, 1])
        best, best_n = None, 1e-3
        for key in ("UnitreeCtrl", "JoystickCtrl"):
            if key in ctrl_data:
                ax = ctrl_data[key]["axes"]
                c = np.array(
                    [
                        command_remap(ax["LeftY"], [self.ranges[0, 0], 0.0, self.ranges[0, 1]]),
                        command_remap(ax["LeftX"], [self.ranges[1, 1], 0.0, self.ranges[1, 0]]),
                        command_remap(ax["RightX"], [self.ranges[2, 1], 0.0, self.ranges[2, 0]]),
                    ],
                    dtype=np.float32,
                )
                if float(np.linalg.norm(c)) > best_n:
                    best, best_n = c, float(np.linalg.norm(c))
        if best is not None:
            return best
        if "KeyboardCtrl" in ctrl_data:
            step = {"w": (0, 0.1), "s": (0, -0.1), "a": (1, 0.1), "d": (1, -0.1), "q": (2, 0.1), "e": (2, -0.1)}
            for ev in ctrl_data["KeyboardCtrl"].get("keyboard_event", []):
                if ev.get("type") == "keyboard" and ev.get("pressed"):
                    name = ev.get("name")
                    if name in step:
                        i, d = step[name]
                        self.key_cmd[i] = np.clip(self.key_cmd[i] + d, self.ranges[i, 0], self.ranges[i, 1])
                    elif name == "x":
                        self.key_cmd[:] = 0.0
        return self.key_cmd.copy()

    # ------------------------------------------------------------------ observation / action
    def _frame(self, env_data) -> np.ndarray:
        t = self.k * self.dt
        ph_l = (t % self.period) / self.period
        ph = np.array([ph_l, (ph_l + self.offset) % 1.0])
        obs = np.concatenate(
            [
                np.asarray(env_data.base_ang_vel, dtype=np.float64),
                get_gravity_orientation(env_data.base_quat),
                self.cmd,
                np.asarray(env_data.dof_pos) - self.default_dof_pos,
                np.asarray(env_data.dof_vel),
                self.last_action,
                np.sin(2 * np.pi * ph),
                np.cos(2 * np.pi * ph),
            ]
        ).astype(np.float32)
        return np.clip(obs, -100.0, 100.0)

    def get_observation(self, env_data, ctrl_data):
        self.cmd = self._get_commands(ctrl_data)
        f = self._frame(env_data)
        if self.hist is None:
            self.hist = np.repeat(f[None], self.HIST, 0)
        else:
            self.hist = np.concatenate([self.hist[1:], f[None]], 0)
        self.k += 1
        return self.hist.reshape(-1).copy(), {"commands": self.cmd.copy(), "gait_step": self.k - 1}

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            a = self.model(torch.from_numpy(obs).float().unsqueeze(0).to(self.device)).cpu().numpy().squeeze(0)
        if not np.all(np.isfinite(a)):
            logger.error("[PhpWalkPolicy] non-finite action, holding the default pose")
            a = np.zeros_like(a)
        self.last_action = a.astype(np.float32)  # the observation uses the raw action (training: no clipping)
        if self.action_clip is not None:
            a = np.clip(a, -self.action_clip, self.action_clip)
        return a * self.action_scales

    def debug_viz(self, visualizer, env_data, ctrl_data, extras):
        c = extras.get("commands")
        if c is None or env_data.get("base_pos") is None:
            return
        visualizer.draw_arrow(env_data["base_pos"], env_data["base_quat"], [c[0], c[1], 0], color=[1, 0, 0, 1], scale=2,
                              horizontal_only=True, id=0)  # fmt: skip
