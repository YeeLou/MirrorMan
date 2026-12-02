"""G1 PHP walking policy (TienKung-Lab DWAQ) for RoboJuDo: IsaacLab joint order, default pose, PD gains and effort limits
of the training env (params/env.yaml; the same BeyondMimic G1 gains as the SuperMimic / RGB2SuperMimic policies, so
switching between them changes no gains). Default: D2 model_20997 (C fine-tuned with
upper-body / waist smoothness rewards); G1PhpWalkCPolicyCfg = the former default C model_19998.
Both exports share these values: assets/models/g1/php_walk/php_walk_{d2,c}.json (exported by the training repository)."""

from robojudo.policy.policy_cfgs import PhpWalkPolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig


class G1PhpWalkDoF(DoFConfig):
    joint_names: list[str] = [
        "left_hip_pitch_joint",
        "right_hip_pitch_joint",
        "waist_yaw_joint",
        "left_hip_roll_joint",
        "right_hip_roll_joint",
        "waist_roll_joint",
        "left_hip_yaw_joint",
        "right_hip_yaw_joint",
        "waist_pitch_joint",
        "left_knee_joint",
        "right_knee_joint",
        "left_shoulder_pitch_joint",
        "right_shoulder_pitch_joint",
        "left_ankle_pitch_joint",
        "right_ankle_pitch_joint",
        "left_shoulder_roll_joint",
        "right_shoulder_roll_joint",
        "left_ankle_roll_joint",
        "right_ankle_roll_joint",
        "left_shoulder_yaw_joint",
        "right_shoulder_yaw_joint",
        "left_elbow_joint",
        "right_elbow_joint",
        "left_wrist_roll_joint",
        "right_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "right_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_wrist_yaw_joint",
    ]

    default_pos: list[float] | None = [
        -0.312,
        -0.312,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.669,
        0.669,
        0.2,
        0.2,
        -0.363,
        -0.363,
        0.2,
        -0.2,
        0.0,
        0.0,
        0.0,
        0.0,
        0.6,
        0.6,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]

    stiffness: list[float] | None = [
        40.17923847137318,
        40.17923847137318,
        40.17923847137318,
        99.09842777666113,
        99.09842777666113,
        28.50124619574858,
        40.17923847137318,
        40.17923847137318,
        28.50124619574858,
        99.09842777666113,
        99.09842777666113,
        14.25062309787429,
        14.25062309787429,
        28.50124619574858,
        28.50124619574858,
        14.25062309787429,
        14.25062309787429,
        28.50124619574858,
        28.50124619574858,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        16.77832748089279,
        16.77832748089279,
        16.77832748089279,
        16.77832748089279,
    ]

    damping: list[float] | None = [
        2.5578897650279457,
        2.5578897650279457,
        2.5578897650279457,
        6.3088018534966395,
        6.3088018534966395,
        1.814445686584846,
        2.5578897650279457,
        2.5578897650279457,
        1.814445686584846,
        6.3088018534966395,
        6.3088018534966395,
        0.907222843292423,
        0.907222843292423,
        1.814445686584846,
        1.814445686584846,
        0.907222843292423,
        0.907222843292423,
        1.814445686584846,
        1.814445686584846,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        1.06814150219,
        1.06814150219,
        1.06814150219,
        1.06814150219,
    ]

    torque_limits: list[float] | None = [
        88.0,
        88.0,
        88.0,
        139.0,
        139.0,
        50.0,
        88.0,
        88.0,
        50.0,
        139.0,
        139.0,
        25.0,
        25.0,
        50.0,
        50.0,
        25.0,
        25.0,
        50.0,
        50.0,
        25.0,
        25.0,
        25.0,
        25.0,
        25.0,
        25.0,
        5.0,
        5.0,
        5.0,
        5.0,
    ]


class G1PhpWalkPolicyCfg(PhpWalkPolicyCfg):
    robot: str = "g1"
    policy_name: str = "php_walk_d2"  # D2 model_20997 (before: php_walk_c)

    obs_dof: DoFConfig = G1PhpWalkDoF()
    action_dof: DoFConfig = obs_dof


class G1PhpWalkCPolicyCfg(G1PhpWalkPolicyCfg):
    """The former PHP walking weights: group C, model_19998."""

    policy_name: str = "php_walk_c"
