"""Single-policy video-imitation task suites for MirrorMan on Unitree G1.

Registered MirrorMan deployment policies:
  1. ``mirrorman``                 -> default full policy with onboard 50 Hz IMU yaw & root feedback
  2. ``mirrorman_no_imu_fb``       -> variant without onboard IMU root or window-yaw feedback
  3. ``mirrorman_no_contact_fine`` -> variant with flight refinement, without contact, fine upper-limb, or IMU feedback
  4. ``mirrorman_mimicnow``        -> from-scratch sagittal-equivariant policy with 4-foot contact IMU root & yaw feedback
"""

from robojudo.config.g1.policy import (
    G1MirrorManLatentPolicyCfg,
    G1MirrorManMimicNowLatentPolicyCfg,
    G1MirrorManMimicNowPolicyCfg,
    G1MirrorManNoContactFineLatentPolicyCfg,
    G1MirrorManNoContactFinePolicyCfg,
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

# 3. Variant without Pressure-Guided Contact, Fine Upper-Limb, or Onboard IMU Feedback
NO_CONTACT_FINE_TASKS = register_imitation_task_suite(
    "mirrorman_no_contact_fine",
    G1MirrorManNoContactFinePolicyCfg,
    G1MirrorManNoContactFineLatentPolicyCfg,
)

# 4. MirrorMan-MimicNow (from-scratch sagittal-equivariant closed-loop policy with 4-foot contact IMU odometry)
MIMICNOW_TASKS = register_imitation_task_suite(
    "mirrorman_mimicnow",
    G1MirrorManMimicNowPolicyCfg,
    G1MirrorManMimicNowLatentPolicyCfg,
)
