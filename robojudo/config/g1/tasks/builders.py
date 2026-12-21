"""Composable task & pipeline builders for Unitree G1 simulation and hardware deployment.

Use ``register_imitation_task_suite`` to expose all 6 standard single-policy execution modes
(sim viewer, sim headless, deterministic replay, wired real robot, wireless sim check, wireless onboard G1 PC2)
for any policy in one call, or write custom ``@cfg_registry.register`` classes in a new ``*_tasks.py`` file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from robojudo.config import ROOT_DIR, cfg_registry
from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.config.g1.env.g1_real_env_cfg import G1RealEnvCfg, G1UnitreeCfg
from robojudo.config.g1.policy.g1_mirrm_policy_cfg import resolve_traj_net_path
from robojudo.controller.ctrl_cfgs import KeyboardCtrlCfg, UnitreeCtrlCfg
from robojudo.pipeline.pipeline_cfgs import RlMultiPolicyPipelineCfg, RlPipelineCfg
from robojudo.policy.policy_cfgs import PolicyCfg

VISION_HOST = os.environ.get("MIRRORMAN_VISION_HOST", "192.168.123.100")
LATENT_HOST = os.environ.get("MIRRORMAN_LATENT_HOST", VISION_HOST)
LOCAL_LATENT_HOST = os.environ.get("MIRRORMAN_LATENT_HOST", "127.0.0.1")


def _uses_imu_root(policy_cls: type[PolicyCfg]) -> tuple[bool, str]:
    probe = policy_cls()
    if getattr(probe, "root_fb_odometry", False):
        return True, resolve_traj_net_path(probe.policy_name)
    return False, ""


def make_g1_sim_env(policy_cls: type[PolicyCfg], headless: bool = False) -> G1MujocoEnvCfg:
    """Build a MuJoCo G1 environment automatically matching the policy's odometry requirements."""
    use_imu, traj_pt = _uses_imu_root(policy_cls)
    if use_imu:
        return G1MujocoEnvCfg(headless=headless, odometry_type="IMU_NET", imu_net_path=traj_pt)
    return G1MujocoEnvCfg(headless=headless)


def make_g1_real_env(policy_cls: type[PolicyCfg], default_net_if: str = "eth0") -> G1RealEnvCfg:
    """Build a Unitree G1 hardware environment automatically matching the policy's odometry requirements."""
    use_imu, traj_pt = _uses_imu_root(policy_cls)
    return G1RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=G1UnitreeCfg(
            net_if=os.environ.get("MIRRORMAN_NET_IF", default_net_if),
            enable_odometry=False,
        ),
        odometry_type="IMU_NET" if use_imu else "DUMMY",
        imu_net_path=traj_pt,
        update_with_fk=True,
    )


def register_imitation_task_suite(
    prefix: str,
    wired_policy_cls: type[PolicyCfg],
    latent_policy_cls: type[PolicyCfg] | None = None,
) -> dict[str, type[RlPipelineCfg]]:
    """Register the standard 6-pipeline task suite for a single video-driven or motion-tracking policy:
      - ``<prefix>``                 : interactive MuJoCo viewer streamed by vision process
      - ``<prefix>_headless``        : headless MuJoCo stream evaluation
      - ``<prefix>_replay``          : deterministic headless MuJoCo check from ``<policy>_check.npz`` (no GPU/camera)
      - ``<prefix>_real``            : wired real Unitree G1 single-policy deployment
      - ``<prefix>_latent_headless`` : headless MuJoCo check of wireless/remote-latent split
      - ``<prefix>_onboard``         : wireless real Unitree G1 deployment running on G1 PC2 (``enP8p1s0``)
    """
    sim_cls = type(
        prefix,
        (RlPipelineCfg,),
        {
            "__annotations__": {"robot": str, "env": G1MujocoEnvCfg, "ctrl": list[KeyboardCtrlCfg], "policy": wired_policy_cls},
            "robot": "g1",
            "env": make_g1_sim_env(wired_policy_cls, headless=False),
            "ctrl": [KeyboardCtrlCfg()],
            "policy": wired_policy_cls(autostart=True),
        },
    )
    cfg_registry.register(sim_cls)

    headless_cls = type(
        f"{prefix}_headless",
        (sim_cls,),
        {
            "__annotations__": {"env": G1MujocoEnvCfg, "ctrl": list[KeyboardCtrlCfg], "policy": wired_policy_cls},
            "env": make_g1_sim_env(wired_policy_cls, headless=True),
            "ctrl": [],
            "policy": wired_policy_cls(
                autostart=True,
                eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/stream").as_posix(),
                exit_on_done=True,
            ),
        },
    )
    cfg_registry.register(headless_cls)

    replay_cls = type(
        f"{prefix}_replay",
        (sim_cls,),
        {
            "__annotations__": {"env": G1MujocoEnvCfg, "ctrl": list[KeyboardCtrlCfg], "run_fullspeed": bool, "policy": wired_policy_cls},
            "env": make_g1_sim_env(wired_policy_cls, headless=True),
            "ctrl": [],
            "run_fullspeed": True,
            "policy": wired_policy_cls(
                visual_source="replay",
                autostart=True,
                eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/replay").as_posix(),
                exit_on_done=True,
            ),
        },
    )
    cfg_registry.register(replay_cls)

    real_cls = type(
        f"{prefix}_real",
        (RlPipelineCfg,),
        {
            "__annotations__": {"robot": str, "env": G1RealEnvCfg, "ctrl": list[UnitreeCtrlCfg], "do_safety_check": bool, "policy": wired_policy_cls},
            "robot": "g1",
            "env": make_g1_real_env(wired_policy_cls, default_net_if="eth0"),
            "ctrl": [UnitreeCtrlCfg()],
            "do_safety_check": False,
            "policy": wired_policy_cls(autostart=False, vision_host=VISION_HOST),
        },
    )
    cfg_registry.register(real_cls)

    out = {prefix: sim_cls, f"{prefix}_headless": headless_cls, f"{prefix}_replay": replay_cls, f"{prefix}_real": real_cls}

    if latent_policy_cls is not None:
        latent_headless_cls = type(
            f"{prefix}_latent_headless",
            (headless_cls,),
            {
                "__annotations__": {"env": G1MujocoEnvCfg, "policy": latent_policy_cls},
                "env": make_g1_sim_env(latent_policy_cls, headless=True),
                "policy": latent_policy_cls(
                    autostart=True,
                    latent_host=LOCAL_LATENT_HOST,
                    latent_margin_s=float(os.environ.get("MIRRORMAN_LATENT_MARGIN_MS", "5")) / 1000.0,
                    eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/latent").as_posix(),
                    exit_on_done=True,
                ),
            },
        )
        cfg_registry.register(latent_headless_cls)

        onboard_cls = type(
            f"{prefix}_onboard",
            (real_cls,),
            {
                "__annotations__": {"env": G1RealEnvCfg, "policy": latent_policy_cls},
                "env": make_g1_real_env(latent_policy_cls, default_net_if="enP8p1s0"),
                "policy": latent_policy_cls(
                    autostart=False,
                    latent_host=LATENT_HOST,
                    latent_margin_s=float(os.environ.get("MIRRORMAN_LATENT_MARGIN_MS", "30")) / 1000.0,
                ),
            },
        )
        cfg_registry.register(onboard_cls)
        out[f"{prefix}_latent_headless"] = latent_headless_cls
        out[f"{prefix}_onboard"] = onboard_cls

    return out


@dataclass(frozen=True)
class PolicySwitchSlot:
    """Declarative slot in a multi-policy switching task (locomotion or imitation)."""

    sim_key: str
    remote_button: str
    wired_cls: type[PolicyCfg]
    latent_cls: type[PolicyCfg] | None = None
    is_video_policy: bool = False
