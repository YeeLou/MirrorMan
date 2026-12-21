import logging
import time

import mujoco
import mujoco_viewer
import numpy as np

from robojudo.environment import Environment, env_registry
from robojudo.environment.env_cfgs import MujocoEnvCfg
from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.utils.util_func import quat_rotate_inverse_np, quatToEuler

logger = logging.getLogger(__name__)


@env_registry.register
class MujocoEnv(Environment):
    cfg_env: MujocoEnvCfg

    def __init__(self, cfg_env: MujocoEnvCfg, device="cpu"):
        super().__init__(cfg_env=cfg_env, device=device)

        self.sim_duration = cfg_env.sim_duration
        self.sim_dt = cfg_env.sim_dt
        self.sim_decimation = cfg_env.sim_decimation
        self.control_dt = self.sim_dt * self.sim_decimation

        self.model = mujoco.MjModel.from_xml_path(cfg_env.xml)  # pyright: ignore[reportAttributeAccessIssue]
        self.model.opt.timestep = self.sim_dt
        self.data = mujoco.MjData(self.model)  # pyright: ignore[reportAttributeAccessIssue]
        self._odometry_type = getattr(cfg_env, "odometry_type", "GT")
        self.inekf_odometry = None
        self.imu_net_odometry = None
        if self._odometry_type == "INEKF":
            from robojudo.tools.inekf_odometry import G1InEKFOdometry

            hz = float(getattr(cfg_env, "inekf_hz", 200.0))
            self.inekf_odometry = G1InEKFOdometry(cfg_env.xml, hz=hz)
            self._inekf_every = max(1, int(round(1.0 / (self.sim_dt * hz))))
            self._inekf_substep = 0

            def _sensor_slice(sname: str):
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
                if sid < 0:
                    raise ValueError(f"sensor {sname!r} missing in {cfg_env.xml}")
                return slice(self.model.sensor_adr[sid], self.model.sensor_adr[sid] + self.model.sensor_dim[sid])

            self._s_gyro = _sensor_slice("imu-pelvis-angular-velocity")
            self._s_acc = _sensor_slice("imu-pelvis-linear-acceleration")
        elif self._odometry_type == "IMU_NET":
            if not getattr(cfg_env, "imu_net_path", None):
                raise ValueError("imu_net_path must be set when odometry_type is IMU_NET")
            from robojudo.tools.imu_net_odometry import G1ImuNetOdometry

            self.imu_net_odometry = G1ImuNetOdometry(cfg_env.imu_net_path, dt=self.sim_dt * self.sim_decimation)
            def _sensor_slice(sname: str):
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
                if sid < 0:
                    raise ValueError(f"sensor {sname!r} missing in {cfg_env.xml}")
                return slice(self.model.sensor_adr[sid], self.model.sensor_adr[sid] + self.model.sensor_dim[sid])

            self._s_gyro = _sensor_slice("imu-pelvis-angular-velocity")
            self._s_acc = _sensor_slice("imu-pelvis-linear-acceleration")
        # mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_step(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]
        if self.inekf_odometry is not None:
            self._step_inekf()
        if self.imu_net_odometry is not None:
            self._step_imu_net()

        self.viewer = None
        if not cfg_env.headless:
            self.viewer = mujoco_viewer.MujocoViewer(
                self.model,
                self.data,
                width=1200,
                height=900,
                hide_menus=True,
                diable_key_callbacks=True,
            )
            self.viewer.cam.distance = 3.0
            self.viewer.cam.elevation = -10.0
            self.viewer.cam.azimuth = 180.0
            # self.viewer._paused = True

        if cfg_env.visualize_extras and self.viewer is not None:
            self.visualizer = MujocoVisualizer(self.viewer)
        else:
            self.visualizer = None

        self.last_time = time.time()

        self.update()  # get initial state

    def reborn(self, init_qpos=None):
        if init_qpos is not None:
            self.data.qpos[0:7] = init_qpos
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = 0.0
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)  # pyright: ignore[reportAttributeAccessIssue]
        mujoco.mj_forward(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]
        if self.inekf_odometry is not None:
            self.inekf_odometry.reset()
            self._inekf_substep = 0
            self._step_inekf()
        if self.imu_net_odometry is not None:
            self.imu_net_odometry.reset()
            self._step_imu_net()

    def _step_imu_net(self):
        if self.imu_net_odometry is None:
            return
        gyro = self.data.sensordata[self._s_gyro].copy()
        acc = self.data.sensordata[self._s_acc].copy()
        q = self.data.qpos[-self.num_dofs :].copy()
        qd = self.data.qvel[-self.num_dofs :].copy()
        quat_wxyz = self.data.qpos[3:7].copy()
        self.imu_net_odometry.step_sensors(gyro, acc, q, qd, quat_wxyz=quat_wxyz, dt=self.sim_dt * self.sim_decimation)

    def _step_inekf(self):
        if self.inekf_odometry is None:
            return
        gyro = self.data.sensordata[self._s_gyro].copy()
        acc = self.data.sensordata[self._s_acc].copy()
        q = self.data.qpos[-self.num_dofs :].copy()
        qd = self.data.qvel[-self.num_dofs :].copy()
        quat_wxyz = self.data.qpos[3:7].copy()
        self.inekf_odometry.step_sensors(
            gyro, acc, q, qd, quat_wxyz=quat_wxyz, dt=self._inekf_every * self.sim_dt
        )

    def reset(self):
        if self.born_place_align:  # TODO: merge
            self.born_place_align = False  # disable during reset
            self.update()
            self.born_place_align = True  # enable after reset
            self.set_born_place()
            self.update()

    def set_gains(self, stiffness, damping):
        assert len(stiffness) == self.num_dofs and len(damping) == self.num_dofs
        self.stiffness = np.asarray(stiffness)
        self.damping = np.asarray(damping)

    def self_check(self):
        pass

    def set_born_place(self, quat: np.ndarray | None = None, pos: np.ndarray | None = None):
        quat_ = self.base_quat if quat is None else quat
        pos_ = self.base_pos if pos is None else pos
        super().set_born_place(quat_, pos_)

    def update(self, simple=False):  # TODO: clean sensors in xml
        """simple: only update dof pos & vel"""
        dof_pos = self.data.qpos.astype(np.float32)[-self.num_dofs :]
        dof_vel = self.data.qvel.astype(np.float32)[-self.num_dofs :]

        self._dof_pos = dof_pos.copy()
        self._dof_vel = dof_vel.copy()

        if simple:
            return

        quat = self.data.qpos.astype(np.float32)[3:7][[1, 2, 3, 0]]
        ang_vel = self.data.qvel.astype(np.float32)[3:6]
        if self.inekf_odometry is not None and self.inekf_odometry.is_valid:
            base_pos = self.inekf_odometry.pos
            lin_vel = self.inekf_odometry.vel_world
        elif self.imu_net_odometry is not None and self.imu_net_odometry.is_valid:
            base_pos = self.imu_net_odometry.pos.copy()
            base_pos[2] = float(self.data.qpos[2])
            lin_vel = self.imu_net_odometry.vel_world
        else:
            base_pos = self.data.qpos.astype(np.float32)[:3]
            lin_vel = self.data.qvel.astype(np.float32)[0:3]

        if self.born_place_align:
            quat, base_pos = self.base_align.align_transform(quat, base_pos)

        lin_vel = quat_rotate_inverse_np(quat, lin_vel)
        rpy = quatToEuler(quat)

        self._base_rpy = rpy.copy()
        self._base_quat = quat.copy()
        self._base_ang_vel = ang_vel.copy()

        self._base_pos = base_pos.copy()
        self._base_lin_vel = lin_vel.copy()

        if self.update_with_fk:
            fk_info = self.fk()
            self._fk_info = fk_info.copy()
            self._torso_ang_vel = fk_info[self._torso_name]["ang_vel"]
            self._torso_quat = fk_info[self._torso_name]["quat"]
            self._torso_pos = fk_info[self._torso_name]["pos"]

    def step(self, pd_target, hand_pose=None):
        assert len(pd_target) == self.num_dofs, "pd_target len should be num_dofs of env"

        if hand_pose is not None:
            logger.info("Hand pose-->", hand_pose)

        if self.viewer is not None:
            self.viewer.cam.lookat = self.data.qpos.astype(np.float32)[:3]
            if self.viewer.is_alive:
                self.viewer.render()

        for _ in range(self.sim_decimation):
            torque = (pd_target - self.dof_pos) * self.stiffness - self.dof_vel * self.damping
            torque = np.clip(torque, -self.torque_limits, self.torque_limits)

            self.data.ctrl = torque

            mujoco.mj_step(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]
            self.update(simple=True)
            if self.inekf_odometry is not None:
                self._inekf_substep += 1
                if self._inekf_substep % self._inekf_every == 0:
                    self._step_inekf()
            elif self.imu_net_odometry is not None:
                self.imu_net_odometry.push_imu_acc(self.data.sensordata[self._s_acc])
        if self.imu_net_odometry is not None:
            self._step_imu_net()
        self.update(simple=False)

    def shutdown(self):
        if self.viewer is not None:
            self.viewer.close()


if __name__ == "__main__":
    from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg

    mujoco_env = MujocoEnv(cfg_env=G1MujocoEnvCfg())
    mujoco_env.viewer._paused = False

    while True:
        # mujoco_env.update()
        mujoco_env.step(np.zeros(mujoco_env.num_dofs))
        time.sleep(0.02)
