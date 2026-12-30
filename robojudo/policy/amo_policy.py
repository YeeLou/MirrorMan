from collections import deque

import numpy as np
import torch

from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import AMOPolicyCfg
from robojudo.tools.trt_runtime import TRTRunner, build_or_load_trt_runner, file_sha16, should_use_trt, trt_device_tag
from robojudo.utils.util_func import command_remap, quatToEuler

import logging

logger = logging.getLogger(__name__)


@policy_registry.register
class AMOPolicy(Policy):
    """
    Only Unitree G1 supported now.
    """

    cfg_policy: AMOPolicyCfg

    def __init__(self, cfg_policy, device):
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        super().__init__(cfg_policy=cfg_policy, device=device)

        # if cpu device:
        if self.device == "cpu":
            for node in self.model.graph.nodes():  # type: ignore
                if node.kind() == "prim::Constant":
                    node: torch.Node
                    if "value" in node.attributeNames():
                        value = node.output().toIValue()
                        if isinstance(value, torch.device):
                            node.removeAttribute("value")
                            node.s_("value", "cpu")

        self.scales_ang_vel = self.cfg_policy.obs_scales.ang_vel
        self.scales_dof_vel = self.cfg_policy.obs_scales.dof_vel
        self.control_dt = 1.0 / self.cfg_policy.freq
        self.commands_map = self.cfg_policy.commands_map

        # TODO: move robot specific to cfg
        self.nj = 23
        self.n_priv = 3
        self.n_proprio = 3 + 2 + 2 + 23 * 3 + 2 + 15
        self.history_len = 10
        self.extra_history_len = 25
        self._n_demo_dof = 8

        self.arm_action = self.default_dof_pos[-self._n_demo_dof :]

        self.demo_obs_template = np.zeros((8 + 3 + 3 + 3,))
        self.demo_obs_template[: self._n_demo_dof] = self.default_dof_pos[-self._n_demo_dof :]
        self.demo_obs_template[self._n_demo_dof + 6 : self._n_demo_dof + 9] = 0.75

        self.target_yaw = 0.0
        self._in_place_stand_flag = True
        self.gait_cycle = np.array([0.25, 0.25])
        self.gait_freq = 1.3

        self.proprio_history_buf = deque(maxlen=self.history_len)
        self.extra_history_buf = deque(maxlen=self.extra_history_len)
        for _ in range(self.history_len):
            self.proprio_history_buf.append(np.zeros(self.n_proprio))
        for _ in range(self.extra_history_len):
            self.extra_history_buf.append(np.zeros(self.n_proprio))

        self.cmd = np.zeros(8, dtype=np.float32)
        self.cmd[0:4] = [map[1] for map in self.commands_map]

        self.adapter = torch.jit.load(self.cfg_policy.policy_adapter_file, map_location=self.device)
        self.adapter.eval()
        for param in self.adapter.parameters():
            param.requires_grad = False

        norm_stats = torch.load(self.cfg_policy.policy_adapter_norm_file, weights_only=False)
        self.input_mean = torch.tensor(norm_stats["input_mean"], device=self.device, dtype=torch.float32)
        self.input_std = torch.tensor(norm_stats["input_std"], device=self.device, dtype=torch.float32)
        self.output_mean = torch.tensor(norm_stats["output_mean"], device=self.device, dtype=torch.float32)
        self.output_std = torch.tensor(norm_stats["output_std"], device=self.device, dtype=torch.float32)

        self.adapter_input = torch.zeros((1, 8 + 4), device=self.device, dtype=torch.float32)
        self.adapter_output = torch.zeros((1, 15), device=self.device, dtype=torch.float32)
        self.input_mean_np = self.input_mean.detach().cpu().numpy().astype(np.float32)
        self.input_std_np = self.input_std.detach().cpu().numpy().astype(np.float32)
        self.output_mean_np = self.output_mean.detach().cpu().numpy().astype(np.float32)
        self.output_std_np = self.output_std.detach().cpu().numpy().astype(np.float32)

        self._trt_adapter: TRTRunner | None = None
        self._trt_model: TRTRunner | None = None
        if should_use_trt(self.device):
            obs_dim = self.n_proprio + len(self.demo_obs_template) + self.n_priv + self.history_len * self.n_proprio
            ext_dim = self.extra_history_len * self.n_proprio
            self._trt_adapter = build_or_load_trt_runner(
                cache_prefix="amo_adapter",
                weights_sha=file_sha16(self.cfg_policy.policy_adapter_file),
                export_onnx_fn=lambda op: torch.onnx.export(
                    self.adapter,
                    (torch.zeros(1, 12, device=self.device),),
                    str(op),
                    input_names=["x"],
                    output_names=["y"],
                    opset_version=17,
                    dynamo=False,
                ),
                output_shapes={"y": (1, 15)},
                fp16=False,
            )
            self._trt_model = build_or_load_trt_runner(
                cache_prefix="amo_policy",
                weights_sha=file_sha16(self.cfg_policy.policy_file),
                export_onnx_fn=lambda op: torch.onnx.export(
                    self.model,
                    (torch.zeros(1, obs_dim, device=self.device), torch.zeros(1, ext_dim, device=self.device)),
                    str(op),
                    input_names=["obs", "extra_hist"],
                    output_names=["raw_action"],
                    opset_version=17,
                    dynamo=False,
                ),
                output_shapes={"raw_action": (1, self.num_actions)},
                fp16=False,
            )
            if self._trt_adapter is not None and self._trt_model is not None:
                for _ in range(3):
                    self._trt_adapter.run({"x": np.zeros((1, 12), dtype=np.float32)})
                    self._trt_model.run(
                        {
                            "obs": np.zeros((1, obs_dim), dtype=np.float32),
                            "extra_hist": np.zeros((1, ext_dim), dtype=np.float32),
                        }
                    )
                logger.info(f"[AMOPolicy] TensorRT GPU active ({trt_device_tag()})")
            else:
                if self._trt_adapter is not None:
                    self._trt_adapter.close()
                if self._trt_model is not None:
                    self._trt_model.close()
                self._trt_adapter = None
                self._trt_model = None

        self.reset()

    def reset(self):
        self.timestep: int = 0

    def post_step_callback(self, commands=None):
        self.timestep += 1

    def _get_commands(self, ctrl_data):
        # if (ref_dof_pos := ctrl_data.get("ref_dof_pos", None)) is not None:
        #     self.arm_action = ref_dof_pos.copy()[-self._n_demo_dof :]

        commands = self.cmd.copy()
        for key in ctrl_data.keys():
            if key in ["JoystickCtrl", "UnitreeCtrl"]:
                axes = ctrl_data[key]["axes"]
                lx, ly, rx, ry = axes["LeftX"], axes["LeftY"], axes["RightX"], axes["RightY"]

                commands[0] = command_remap(ly, self.commands_map[0])
                commands[1] = command_remap(rx, self.commands_map[1])
                commands[2] = command_remap(lx, self.commands_map[2])
                # commands[3] = command_remap(ry, self.commands_map[3]) # height

                button_event = ctrl_data[key]["button_event"]
                for event in button_event:
                    if event["type"] == "button" and event["name"] == "Y" and event["pressed"]:
                        commands[7] = not commands[7]

                break
        return commands

    def get_observation(self, env_data, ctrl_data):
        self.cmd = self._get_commands(ctrl_data)

        dof_pos = env_data.dof_pos
        dof_vel = env_data.dof_vel
        base_quat = env_data.base_quat
        base_ang_vel = env_data.base_ang_vel

        rpy = quatToEuler(base_quat)

        # INFO: legacy code from official repo
        # self._in_place_stand_flag = np.abs(self.cmd[0]) < 0.1
        # self.target_yaw = self.cmd[1]
        # dyaw = rpy[2] - self.target_yaw
        # dyaw = np.remainder(dyaw + np.pi, 2 * np.pi) - np.pi
        # if self._in_place_stand_flag:
        #     dyaw = 0.0

        # INFO: new logic for better control
        self._in_place_stand_flag = np.all(np.abs(self.cmd[0:3]) < 0.1)
        dyaw = -self.cmd[1]
        dyaw = np.remainder(dyaw + np.pi, 2 * np.pi) - np.pi

        obs_dof_vel = dof_vel.copy()
        obs_dof_vel[[4, 5, 10, 11, 13, 14]] = 0.0

        gait_obs = np.sin(self.gait_cycle * 2 * np.pi)

        self.adapter_input = np.concatenate([np.zeros(4), dof_pos[15:]])

        self.adapter_input[0] = self.cmd[3]  # + 0.75
        self.adapter_input[1] = self.cmd[4]
        self.adapter_input[2] = self.cmd[5]
        self.adapter_input[3] = self.cmd[6]

        if self._trt_adapter is not None:
            ad_in = ((self.adapter_input.astype(np.float32)[None] - self.input_mean_np) / (self.input_std_np + 1e-8)).reshape(1, 12)
            ad_out_np = (self._trt_adapter.run({"x": ad_in})["y"] * self.output_std_np + self.output_mean_np).squeeze()
        else:
            self.adapter_input = torch.tensor(self.adapter_input).to(self.device, dtype=torch.float32).unsqueeze(0)
            self.adapter_input = (self.adapter_input - self.input_mean) / (self.input_std + 1e-8)
            self.adapter_output = self.adapter(self.adapter_input.view(1, -1))
            self.adapter_output = self.adapter_output * self.output_std + self.output_mean
            ad_out_np = self.adapter_output.cpu().numpy().squeeze()

        last_action_full = np.concatenate(
            [self.last_action, (dof_pos - self.default_dof_pos)[-self._n_demo_dof :] / self.action_scale]
        )
        obs_prop = np.concatenate(
            [
                base_ang_vel * self.scales_ang_vel,
                rpy[:2],
                (np.sin(dyaw), np.cos(dyaw)),
                (dof_pos - self.default_dof_pos),
                dof_vel * self.scales_dof_vel,
                last_action_full,
                gait_obs,
                ad_out_np,
            ]
        )
        obs_priv = np.zeros((self.n_priv,))
        obs_hist = np.array(self.proprio_history_buf).flatten()

        obs_demo = self.demo_obs_template.copy()
        obs_demo[: self._n_demo_dof] = dof_pos[15:]
        obs_demo[self._n_demo_dof] = self.cmd[0]
        obs_demo[self._n_demo_dof + 1] = self.cmd[2]
        obs_demo[self._n_demo_dof + 3] = self.cmd[4]
        obs_demo[self._n_demo_dof + 4] = self.cmd[5]
        obs_demo[self._n_demo_dof + 5] = self.cmd[6]
        obs_demo[self._n_demo_dof + 6 : self._n_demo_dof + 9] = 0.75 + self.cmd[3]

        self.proprio_history_buf.append(obs_prop)
        self.extra_history_buf.append(obs_prop)

        self.gait_cycle = np.remainder(self.gait_cycle + self.control_dt * self.gait_freq, 1.0)
        if self._in_place_stand_flag and (
            (np.abs(self.gait_cycle[0] - 0.25) < 0.05) or (np.abs(self.gait_cycle[1] - 0.25) < 0.05)
        ):
            self.gait_cycle = np.array([0.25, 0.25])
        if (not self._in_place_stand_flag) and (
            (np.abs(self.gait_cycle[0] - 0.25) < 0.05) and (np.abs(self.gait_cycle[1] - 0.25) < 0.05)
        ):
            self.gait_cycle = np.array([0.25, 0.75])
        extras = {
            "commands": self.cmd.copy(),
        }
        return np.concatenate((obs_prop, obs_demo, obs_priv, obs_hist)), extras

    def get_action(self, obs):
        if self._trt_model is not None:
            obs_np = np.ascontiguousarray(obs, dtype=np.float32).reshape(1, -1)
            extra_np = np.ascontiguousarray(np.array(self.extra_history_buf, dtype=np.float32).reshape(1, -1))
            raw_action = self._trt_model.run({"obs": obs_np, "extra_hist": extra_np})["raw_action"].squeeze()
        else:
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            with torch.no_grad():
                extra_hist = (
                    torch.tensor(np.array(self.extra_history_buf).flatten().copy(), dtype=torch.float)
                    .view(1, -1)
                    .to(self.device)
                )
                raw_action = self.model(obs_tensor, extra_hist).cpu().numpy().squeeze()

        raw_action = np.clip(raw_action, -40.0, 40.0)
        self.last_action = raw_action.copy()

        scaled_actions = raw_action * self.action_scale
        return scaled_actions
