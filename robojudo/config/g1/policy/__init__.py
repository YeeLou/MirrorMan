"""Auto-discovered Unitree G1 policy configurations."""

import importlib
import pkgutil
from pathlib import Path

from .g1_amo_policy_cfg import G1AmoPolicyCfg
from .g1_mirrm_policy_cfg import (
    G1MirrorManLatentPolicyCfg,
    G1MirrorManMimicNowLatentPolicyCfg,
    G1MirrorManMimicNowPolicyCfg,
    G1MirrorManNoContactFineLatentPolicyCfg,
    G1MirrorManNoContactFinePolicyCfg,
    G1MirrorManNoImuFbLatentPolicyCfg,
    G1MirrorManNoImuFbPolicyCfg,
    G1MirrorManPolicyCfg,
    make_mirrm_policy_cfgs,
    resolve_traj_net_path,
)

__all__ = [
    "G1AmoPolicyCfg",
    "G1MirrorManPolicyCfg",
    "G1MirrorManNoImuFbPolicyCfg",
    "G1MirrorManNoContactFinePolicyCfg",
    "G1MirrorManMimicNowPolicyCfg",
    "G1MirrorManLatentPolicyCfg",
    "G1MirrorManNoImuFbLatentPolicyCfg",
    "G1MirrorManNoContactFineLatentPolicyCfg",
    "G1MirrorManMimicNowLatentPolicyCfg",
    "make_mirrm_policy_cfgs",
    "resolve_traj_net_path",
]

# Auto-import any additional `g1_*_policy_cfg.py` files placed in this folder
_BUILTIN = {"g1_amo_policy_cfg", "g1_mirrm_policy_cfg"}
for _info in pkgutil.iter_modules([str(Path(__file__).resolve().parent)]):
    if _info.name.endswith("_policy_cfg") and _info.name not in _BUILTIN:
        importlib.import_module(f".{_info.name}", package=__name__)
