from robojudo.policy.policy_cfgs import RGB2SuperMimicPolicyCfg


class G1MirrorManPolicyCfg(RGB2SuperMimicPolicyCfg):
    """MirrorMan on the Unitree G1 (research run X_BPA1 ckpt 12800): frozen TRAM VIMO features -> trained BRplus G1 head ->
    MLP readout -> 32-d latent -> frozen decoder (+ proprioception encoder) of the Stage I motion prior; trained on BEDLAM +
    MotionPRO, robot self-collision on in training.

    Files (assets/models/g1/rgb2sm/, from the weights package, see scripts/link_weights.sh): ``rgb2sm_x_bpa1.pt`` (TorchScript:
    [proprioception history 930 | window of 6 x 1556-d VIMO features | heading (cos, sin)] -> raw action), ``.json``
    (joint order, default pose, PD gains, action scales, observation and video timing), ``_vision.json`` (vision process),
    ``_check.npz`` (a recorded feature stream for the deterministic replay check), ``bp_brplus_g1_head.pt``.
    The vision process (scripts/run_rgb2sm_vision.py) sends one 1556-d causal VIMO feature per camera frame; heading input =
    first-frame-aligned torso yaw with BRplus' first-frame torso heading in the gravity-aligned camera frame.
    MotionPRO eval: 34.0 mm MAMPJPE / 12 failures (718 segments of 10 s); BEDLAM held out: 43.6 mm / 30 (2,565)."""

    robot: str = "g1"
    policy_name: str = "rgb2sm_x_bpa1"
    action_clip: float | None = 20.0  # |raw action| limit of the training environment


# name used by the research configs / scripts
G1RGB2SuperMimicXBPA1PolicyCfg = G1MirrorManPolicyCfg
