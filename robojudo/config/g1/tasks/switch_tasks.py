"""Multi-policy locomotion <-> video-imitation switching tasks for simulation and real Unitree G1.

To add a new policy to the multi-policy switch flow (or create a custom multi-stage task), append a
``PolicySwitchSlot`` to ``MAINLINE_SWITCH_SLOTS`` or define a new ``@cfg_registry.register`` class in a new
``*_tasks.py`` file inside ``robojudo/config/g1/tasks/``.
"""

from __future__ import annotations

from robojudo.config import cfg_registry
from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.config.g1.env.g1_real_env_cfg import G1RealEnvCfg
from robojudo.config.g1.policy import (
    G1AmoPolicyCfg,
    G1MirrorManLatentPolicyCfg,
    G1MirrorManMimicNowLatentPolicyCfg,
    G1MirrorManMimicNowPolicyCfg,
    G1MirrorManNoContactFineLatentPolicyCfg,
    G1MirrorManNoContactFinePolicyCfg,
    G1MirrorManNoImuFbLatentPolicyCfg,
    G1MirrorManNoImuFbPolicyCfg,
    G1MirrorManPolicyCfg,
)
from robojudo.controller.ctrl_cfgs import KeyboardCtrlCfg, UnitreeCtrlCfg
from robojudo.pipeline.pipeline_cfgs import RlMultiPolicyPipelineCfg
from robojudo.policy.policy_cfgs import PolicyCfg

from .builders import (
    LATENT_HOST,
    LOCAL_LATENT_HOST,
    VISION_HOST,
    PolicySwitchSlot,
    make_g1_real_env,
    make_g1_sim_env,
)

# Declarative slot table: index 0 is the default standing/walking controller entered after PD prepare.
MAINLINE_SWITCH_SLOTS: tuple[PolicySwitchSlot, ...] = (
    PolicySwitchSlot("1", "Select", G1AmoPolicyCfg, G1AmoPolicyCfg, is_video_policy=False),
    PolicySwitchSlot("2", "Start", G1MirrorManPolicyCfg, G1MirrorManLatentPolicyCfg, is_video_policy=True),
    PolicySwitchSlot("3", "X", G1MirrorManNoImuFbPolicyCfg, G1MirrorManNoImuFbLatentPolicyCfg, is_video_policy=True),
    PolicySwitchSlot("4", "Y", G1MirrorManNoContactFinePolicyCfg, G1MirrorManNoContactFineLatentPolicyCfg, is_video_policy=True),
    PolicySwitchSlot("5", "B", G1MirrorManMimicNowPolicyCfg, G1MirrorManMimicNowLatentPolicyCfg, is_video_policy=True),
)


def _sim_triggers(slots: tuple[PolicySwitchSlot, ...]) -> dict[str, str]:
    return {s.sim_key: f"[POLICY_SWITCH],{idx}" for idx, s in enumerate(slots)}


def _remote_triggers(slots: tuple[PolicySwitchSlot, ...]) -> dict[str, str]:
    return {s.remote_button: f"[POLICY_SWITCH],{idx}" for idx, s in enumerate(slots)}


def _wired_policies(slots: tuple[PolicySwitchSlot, ...], vision_host: str | None = None) -> list[PolicyCfg]:
    out: list[PolicyCfg] = []
    for s in slots:
        if s.is_video_policy:
            kw = {"start_on_switch": True}
            if vision_host is not None:
                kw["vision_host"] = vision_host
            out.append(s.wired_cls(**kw))
        else:
            out.append(s.wired_cls())
    return out


def _latent_policies(slots: tuple[PolicySwitchSlot, ...], latent_host: str) -> list[PolicyCfg]:
    out: list[PolicyCfg] = []
    for s in slots:
        cls = s.latent_cls or s.wired_cls
        if s.is_video_policy:
            out.append(cls(start_on_switch=True, latent_host=latent_host))
        else:
            out.append(cls())
    return out


@cfg_registry.register
class mirrorman_switch(RlMultiPolicyPipelineCfg):
    """MuJoCo multi-policy flow: 1 = AMO locomotion, 2 = mirrorman (full), 3 = mirrorman_no_imu_fb, 4 = mirrorman_no_contact_fine, 5 = mirrorman_mimicnow."""

    robot: str = "g1"
    env: G1MujocoEnvCfg = make_g1_sim_env(G1MirrorManPolicyCfg, headless=False)
    ctrl: list[KeyboardCtrlCfg] = [KeyboardCtrlCfg(triggers_extra=_sim_triggers(MAINLINE_SWITCH_SLOTS))]
    policies: list[PolicyCfg] = _wired_policies(MAINLINE_SWITCH_SLOTS)


@cfg_registry.register
class mirrorman_switch_real(RlMultiPolicyPipelineCfg):
    """Wired real Unitree G1 multi-policy switch (Select = AMO, Start = mirrorman, X = mirrorman_no_imu_fb, Y = mirrorman_no_contact_fine, B = mirrorman_mimicnow, A = damping)."""

    robot: str = "g1"
    env: G1RealEnvCfg = make_g1_real_env(G1MirrorManPolicyCfg, default_net_if="eth0")
    ctrl: list[UnitreeCtrlCfg] = [
        UnitreeCtrlCfg(
            combination_init_buttons=[],
            triggers={"A": "[SHUTDOWN]"},
            triggers_extra=_remote_triggers(MAINLINE_SWITCH_SLOTS),
        )
    ]
    policies: list[PolicyCfg] = _wired_policies(MAINLINE_SWITCH_SLOTS, vision_host=VISION_HOST)
    do_safety_check: bool = False
    prepare_traj_len: int = 300
    prepare_blend_steps: int = 120
    prepare_reset_ratio: float = 0.8


@cfg_registry.register
class mirrorman_switch_real_local(mirrorman_switch_real):
    """Single-laptop wired real-G1 deployment (vision & control share 127.0.0.1; run via ``scripts/run_mirrm_real_local.sh``)."""

    env: G1RealEnvCfg = make_g1_real_env(G1MirrorManPolicyCfg, default_net_if="eth0")
    policies: list[PolicyCfg] = _wired_policies(MAINLINE_SWITCH_SLOTS, vision_host="127.0.0.1")


@cfg_registry.register
class mirrorman_switch_latent(mirrorman_switch):
    """MuJoCo check of wireless / remote-latent multi-policy switching."""

    policies: list[PolicyCfg] = _latent_policies(MAINLINE_SWITCH_SLOTS, latent_host=LOCAL_LATENT_HOST)


@cfg_registry.register
class mirrorman_switch_onboard(mirrorman_switch_real):
    """Wireless / onboard real-G1 multi-policy deployment running directly on G1 PC2 (``enP8p1s0``)."""

    env: G1RealEnvCfg = make_g1_real_env(G1MirrorManPolicyCfg, default_net_if="enP8p1s0")
    policies: list[PolicyCfg] = _latent_policies(MAINLINE_SWITCH_SLOTS, latent_host=LATENT_HOST)
