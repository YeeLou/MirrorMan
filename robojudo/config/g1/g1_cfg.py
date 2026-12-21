"""Unitree G1 configuration entry point.

All policy configs live in ``robojudo/config/g1/policy/`` and all task pipelines live in ``robojudo/config/g1/tasks/``.
This facade keeps backward compatibility with scripts importing ``robojudo.config.g1.g1_cfg``.
"""

from .policy import (  # noqa: F401
    G1AmoPolicyCfg,
    G1MirrorManLatentPolicyCfg,
    G1MirrorManNoImuFbLatentPolicyCfg,
    G1MirrorManNoImuFbPolicyCfg,
    G1MirrorManPolicyCfg,
    make_mirrm_policy_cfgs,
)
from .tasks import builders, imitation_tasks, switch_tasks  # noqa: F401
from .tasks.builders import LATENT_HOST, LOCAL_LATENT_HOST, VISION_HOST  # noqa: F401
from .tasks.switch_tasks import (  # noqa: F401
    mirrorman_switch,
    mirrorman_switch_latent,
    mirrorman_switch_onboard,
    mirrorman_switch_real,
    mirrorman_switch_real_local,
)
