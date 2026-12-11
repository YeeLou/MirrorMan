from robojudo.policy.policy_cfgs import MirrmPolicyCfg


class G1MirrorManPolicyCfg(MirrmPolicyCfg):
    """MirrorMan on the Unitree G1 (research run X_BPA1 ckpt 12800): frozen TRAM VIMO features -> trained BRplus G1 head ->
    MLP readout -> 32-d latent -> frozen decoder (+ proprioception encoder) of the Stage I motion prior; trained on BEDLAM +
    MotionPRO, robot self-collision on in training.

    Files (assets/models/g1/mirrm/, from the weights package, see scripts/link_weights.sh): ``mirrm_x_bpa1.pt`` (TorchScript:
    [proprioception history 930 | window of 6 x 1556-d VIMO features | heading (cos, sin)] -> raw action), ``.json``
    (joint order, default pose, PD gains, action scales, observation and video timing), ``_vision.json`` (vision process),
    ``_check.npz`` (a recorded feature stream for the deterministic replay check), ``bp_brplus_g1_head.pt``.
    The vision process (scripts/run_mirrm_vision.py) sends one 1556-d causal VIMO feature per camera frame; heading input =
    first-frame-aligned torso yaw with BRplus' first-frame torso heading in the gravity-aligned camera frame.
    MotionPRO eval: 34.0 mm MAMPJPE / 12 failures (718 segments of 10 s); BEDLAM held out: 43.6 mm / 30 (2,565)."""

    robot: str = "g1"
    policy_name: str = "mirrm_x_bpa1"
    action_clip: float | None = 20.0  # |raw action| limit of the training environment


class G1MirrorManAMPXPolicyCfg(G1MirrorManPolicyCfg):
    """MirrorMan with the jump fix (research run X_BPA1_AMPX ckpt 9600): the real-time stage distilled towards a reference
    whose vertical pelvis motion around each flight is scaled by the flight's foot clearance (2.0 at 5 cm -> 1.4 at 25 cm),
    with the distillation weight x5 in those windows. Same inputs, vision process and features as mirrm_x_bpa1. Jumps:
    pelvis rise 0.89 of the person's (mirrm_x_bpa1 0.62); MotionPRO eval 34.3 mm / 11, BEDLAM 43.7 mm / 35; whole MotionPRO
    clips drift somewhat more (end displacement 1.9 vs 1.0 m in the training simulator, 1.6 vs 1.0 m in MuJoCo)."""

    policy_name: str = "mirrm_x_bpa1_ampx"


# ---------------------------------------------------------------- remote (split) MirrorMan policies
class G1MirrorManLatentPolicyCfg(G1MirrorManPolicyCfg):
    """mirrm_x_bpa1 split for remote deployment (robojudo/policy/mirrm_latent_policy.py): the robot runs the motion control
    (proprioception, heading, latent MLP, decoder) and receives per control step the visual latent h (1536 floats) from
    scripts/run_mirrm_latent_server.py on the vision machine, over a wired link or Wi-Fi. Same weights and actions as the
    wired policy."""

    policy_type: str = "MirrmLatentPolicy"
    latent_host: str = "192.168.123.100"  # the vision machine on the robot's network (as VISION_HOST in g1_cfg.py)
    latent_port: int = 29720
    latent_connect_timeout_s: float = 60.0
    latent_margin_s: float = 0.005  # jitter margin of the robot-side step clock (Wi-Fi: ~0.03; see LatentSource)


class G1MirrorManAMPXLatentPolicyCfg(G1MirrorManLatentPolicyCfg):
    """mirrm_x_bpa1_ampx (the jump fix), split as G1MirrorManLatentPolicyCfg."""

    policy_name: str = "mirrm_x_bpa1_ampx"


# name used by the research configs / scripts
