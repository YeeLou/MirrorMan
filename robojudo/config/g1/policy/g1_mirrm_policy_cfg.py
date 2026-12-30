"""Unitree G1 policy configurations and factory helpers for MirrorMan.

Adding a newly exported MirrorMan checkpoint takes one line via ``make_mirrm_policy_cfgs``:
    G1MyNewPolicyCfg, G1MyNewLatentPolicyCfg = make_mirrm_policy_cfgs("mirrm_my_new_policy")
Root-feedback mode and onboard IMU trajectory network paths are inferred automatically from ``<policy_name>.json``.
"""

from __future__ import annotations

import json

from robojudo.config import ASSETS_DIR
from robojudo.policy.policy_cfgs import MirrmPolicyCfg

MIRRM_MODELS_DIR = ASSETS_DIR / "models/g1/mirrm"


def read_mirrm_export_meta(policy_name: str) -> dict:
    """Read ``assets/models/g1/mirrm/<policy_name>.json`` if available (returns empty dict before weights are linked)."""
    meta_path = MIRRM_MODELS_DIR / f"{policy_name}.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text())


def resolve_traj_net_path(policy_name: str) -> str:
    """Resolve the onboard 50 Hz neural IMU trajectory estimator path declared in ``<policy_name>.json``."""
    meta = read_mirrm_export_meta(policy_name)
    rf = meta.get("root_feedback") or {}
    traj_file = rf.get("traj_net_file") or f"{policy_name}_traj.pt"
    return (MIRRM_MODELS_DIR / traj_file).as_posix()


class G1MirrorManPolicyCfg(MirrmPolicyCfg):
    """Full MirrorMan policy on Unitree G1 (``mirrorman``): closed-loop real-time monocular imitation combining
    pressure-guided contact, fine upper-limb, and flight refinement with causal-window yaw feedback and 50 Hz onboard
    neural IMU root-displacement feedback."""

    robot: str = "g1"
    policy_name: str = "mirrorman"
    action_clip: float | None = 20.0
    root_fb_robot: str = "odometry"
    root_fb_odometry: bool = True


class G1MirrorManNoImuFbPolicyCfg(MirrmPolicyCfg):
    """MirrorMan policy without onboard IMU root/yaw feedback on Unitree G1 (``mirrorman_no_imu_fb``): real-time
    monocular imitation with pressure-guided contact, fine upper-limb, and flight refinement."""

    robot: str = "g1"
    policy_name: str = "mirrorman_no_imu_fb"
    action_clip: float | None = 20.0


class G1MirrorManNoContactFinePolicyCfg(MirrmPolicyCfg):
    """MirrorMan policy without pressure-guided contact, fine upper-limb, or onboard IMU feedback on Unitree G1
    (``mirrorman_no_contact_fine``): real-time causal monocular imitation with flight-adaptive jump refinement."""

    robot: str = "g1"
    policy_name: str = "mirrorman_no_contact_fine"
    action_clip: float | None = 20.0


class G1MirrorManMimicNowPolicyCfg(MirrmPolicyCfg):
    """MirrorMan-MimicNow closed-loop policy on Unitree G1 (``mirrorman_mimicnow``): from-scratch sagittal-equivariant
    policy with 4-foot FK contact-gated 50 Hz onboard neural IMU trajectory estimator (``mirrorman_mimicnow_traj.pt``)
    and causal-window yaw feedback."""

    robot: str = "g1"
    policy_name: str = "mirrorman_mimicnow"
    action_clip: float | None = 20.0
    root_fb_robot: str = "odometry"
    root_fb_odometry: bool = True


class G1MirrorManLatentPolicyCfg(G1MirrorManPolicyCfg):
    """Wireless / remote-latent split of full ``mirrorman`` (vision machine streams 1536-d visual latents +
    person displacement; G1 PC2 runs proprioception, heading, onboard ``G1ImuNetOdometry``, and frozen decoder)."""

    policy_type: str = "MirrmLatentPolicy"
    latent_host: str = "192.168.123.100"
    latent_port: int = 29720
    latent_connect_timeout_s: float = 60.0
    latent_margin_s: float = 0.005


class G1MirrorManNoImuFbLatentPolicyCfg(G1MirrorManNoImuFbPolicyCfg):
    """Wireless / remote-latent split of ``mirrorman_no_imu_fb``."""

    policy_type: str = "MirrmLatentPolicy"
    latent_host: str = "192.168.123.100"
    latent_port: int = 29720
    latent_connect_timeout_s: float = 60.0
    latent_margin_s: float = 0.005


class G1MirrorManNoContactFineLatentPolicyCfg(G1MirrorManNoContactFinePolicyCfg):
    """Wireless / remote-latent split of ``mirrorman_no_contact_fine``."""

    policy_type: str = "MirrmLatentPolicy"
    latent_host: str = "192.168.123.100"
    latent_port: int = 29720
    latent_connect_timeout_s: float = 60.0
    latent_margin_s: float = 0.005


class G1MirrorManMimicNowLatentPolicyCfg(G1MirrorManMimicNowPolicyCfg):
    """Wireless / remote-latent split of ``mirrorman_mimicnow``."""

    policy_type: str = "MirrmLatentPolicy"
    latent_host: str = "192.168.123.100"
    latent_port: int = 29720
    latent_connect_timeout_s: float = 60.0
    latent_margin_s: float = 0.005


def make_mirrm_policy_cfgs(
    policy_name: str,
    use_imu_root: bool | None = None,
    action_clip: float | None = 20.0,
    cls_prefix: str | None = None,
) -> tuple[type[MirrmPolicyCfg], type[MirrmPolicyCfg]]:
    """Create a ``(WiredPolicyCfg, WirelessLatentPolicyCfg)`` class pair for any exported MirrorMan checkpoint.

    If ``use_imu_root`` is ``None``, automatically inspects ``<policy_name>.json`` for ``root_feedback``.
    """
    if use_imu_root is None:
        meta = read_mirrm_export_meta(policy_name)
        use_imu_root = meta.get("root_feedback") is not None

    prefix = cls_prefix or "".join(part.capitalize() for part in policy_name.split("_"))
    base_wired = G1MirrorManPolicyCfg if use_imu_root else G1MirrorManNoImuFbPolicyCfg
    base_latent = G1MirrorManLatentPolicyCfg if use_imu_root else G1MirrorManNoImuFbLatentPolicyCfg

    wired_cls = type(
        f"G1{prefix}PolicyCfg",
        (base_wired,),
        {"__annotations__": {"policy_name": str, "action_clip": float | None}, "policy_name": policy_name, "action_clip": action_clip},
    )
    latent_cls = type(
        f"G1{prefix}LatentPolicyCfg",
        (base_latent,),
        {"__annotations__": {"policy_name": str, "action_clip": float | None}, "policy_name": policy_name, "action_clip": action_clip},
    )
    return wired_cls, latent_cls
