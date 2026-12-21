"""Single-policy video-imitation task suites for MirrorMan on Unitree G1.

Only the two MirrorMan policies are registered:
  1. ``mirrorman``           -> ``mirrorman``           (default full policy with onboard 50 Hz IMU yaw & root feedback)
  2. ``mirrorman_no_imu_fb`` -> ``mirrorman_no_imu_fb`` (variant without onboard IMU root or window-yaw feedback)
"""

from robojudo.config.g1.policy import (
    G1MirrorManLatentPolicyCfg,
    G1MirrorManNoImuFbLatentPolicyCfg,
    G1MirrorManNoImuFbPolicyCfg,
    G1MirrorManPolicyCfg,
)

from .builders import register_imitation_task_suite

# 1. Default Full Policy (with onboard 50 Hz neural IMU root-displacement & causal-window yaw feedback)
MAINLINE_TASKS = register_imitation_task_suite(
    "mirrorman",
    G1MirrorManPolicyCfg,
    G1MirrorManLatentPolicyCfg,
)

# 2. Variant without Onboard IMU Root/Yaw Feedback
NO_IMU_FB_TASKS = register_imitation_task_suite(
    "mirrorman_no_imu_fb",
    G1MirrorManNoImuFbPolicyCfg,
    G1MirrorManNoImuFbLatentPolicyCfg,
)
