from pydantic import field_validator, model_validator

from robojudo.config import ASSETS_DIR, Config
from robojudo.tools.tool_cfgs import DoFConfig


class PolicyCfg(Config):
    policy_type: str  # name of the policy class
    robot: str  # robot name, e.g. "g1"

    @property
    def policy_file(self) -> str:
        """path to the policy file, to be overrided in subclass"""
        policy_file = ASSETS_DIR / f"models/{self.robot}/PLCAEHOLDER.pt"
        return policy_file.as_posix()

    disable_autoload: bool = False  # if True, disable auto loading of the policy file

    freq: int = 50  # control frequency (Hz)

    obs_dof: DoFConfig
    action_dof: DoFConfig

    # action post processing
    action_scale: float = 1.0
    action_clip: float | None = None  # clip action to [-action_clip, action_clip]
    action_beta: float = 1.0  # action smoothing factor

    # history settings
    history_length: int = 0  # number of history observations to use

    # TODO
    # # upper body override settings
    # wrist_override_idxs: list[int] = []  # indices of the wrist joints to override

    @property
    def history_obs_size(self) -> int:
        """size of the history observations, to be calc in subclass"""
        return 0

    @field_validator("action_scale", "action_clip")
    def check_action_scale(cls, v):
        if v is not None and v <= 0:
            raise ValueError("action_scale must be positive")
        return v

    @model_validator(mode="after")
    def check_history(self):
        if self.history_length < 0:
            raise ValueError("history_length cannot be negative")
        if self.history_obs_size < 0:
            raise ValueError("history_obs_size cannot be negative")
        return self


class AMOPolicyCfg(PolicyCfg):
    class ObsScalesCfg(Config):
        ang_vel: float = 0.25
        dof_vel: float = 0.05

    policy_type: str = "AMOPolicy"

    @property
    def policy_file(self) -> str:
        policy_file = ASSETS_DIR / f"models/{self.robot}/amo/amo_jit.pt"
        return policy_file.as_posix()

    @property
    def policy_adapter_file(self) -> str:
        policy_adapter_file = ASSETS_DIR / f"models/{self.robot}/amo/adapter_jit.pt"
        return policy_adapter_file.as_posix()

    @property
    def policy_adapter_norm_file(self) -> str:
        policy_adapter_norm_file = ASSETS_DIR / f"models/{self.robot}/amo/adapter_norm_stats.pt"
        return policy_adapter_norm_file.as_posix()

    # ======= POLICY SPECIFIC CONFIGURATION =======
    obs_scales: ObsScalesCfg = ObsScalesCfg()

    action_scale: float = 0.25

    commands_map: list[list[float]]


class PhpWalkPolicyCfg(PolicyCfg):
    """Velocity-command walking policy of the G1 PHP gait experiments (TienKung-Lab DWAQ), see php_walk_policy.py.
    ``assets/models/<robot>/php_walk/<policy_name>.pt`` (TorchScript) + ``.json`` (layout, gains, source checkpoint)."""

    policy_type: str = "PhpWalkPolicy"
    policy_name: str = "php_walk_d2"  # D2 model_20997 (before: php_walk_c, C model_19998)

    @property
    def policy_file(self) -> str:
        return (ASSETS_DIR / f"models/{self.robot}/php_walk/{self.policy_name}.pt").as_posix()

    @property
    def policy_meta_file(self) -> str:
        return self.policy_file.replace(".pt", ".json")

    action_beta: float = 1.0  # training applies the raw action
    action_clip: float | None = 10.0  # safety bound only (training: no clipping; |a| stays far below)

    # command ranges [min, max] reached at full stick deflection (training: vx [-0.8, 1.1], vy [-0.6, 0.6], yaw [-1, 1])
    vx_range: list[float] = [-0.5, 0.8]
    vy_range: list[float] = [-0.4, 0.4]
    wz_range: list[float] = [-0.8, 0.8]


class RGB2SuperMimicPolicyCfg(PolicyCfg):
    """Video-driven SuperMimic policy (RGB2Supermimic real-time version): imitates a human in an RGB video, exported by
    the MirrorMan training code's export script (TorchScript actor + metadata + vision json).

    The model directory ``assets/models/<robot>/rgb2sm/`` holds ``<policy_name>.pt`` (TorchScript actor:
    [proprioception history | causal BR features u of the visual window | heading (cos, sin)] -> raw action),
    ``<policy_name>.json`` (joint order, default pose, PD gains, action scales, observation and video timing) and,
    for the vision process, ``<policy_name>_tcam.pt`` / ``<policy_name>_vision.json``.
    """

    policy_type: str = "RGB2SuperMimicPolicy"
    policy_name: str

    @property
    def policy_file(self) -> str:
        return (ASSETS_DIR / f"models/{self.robot}/rgb2sm/{self.policy_name}.pt").as_posix()

    @property
    def meta_file(self) -> str:
        return self.policy_file.replace(".pt", ".json")

    # placeholders, replaced by the exported metadata at init
    obs_dof: DoFConfig = DoFConfig(joint_names=["placeholder"], default_pos=[0.0])
    action_dof: DoFConfig = DoFConfig(joint_names=["placeholder"], default_pos=[0.0])

    action_beta: float = 1.0  # training used no action smoothing
    action_clip: float | None = 25.0  # |raw action| limit used in training

    # ======= VISUAL INPUT =======
    visual_source: str = "stream"
    """"stream": u from the vision process (scripts/run_rgb2sm_vision.py) over TCP, timed by the wall clock (real robot,
    real-time simulation). "replay": u from a file (``replay_file``), step-indexed (deterministic sim checks)."""
    vision_host: str = "127.0.0.1"
    vision_port: int = 29710
    vision_connect_timeout_s: float = 60.0

    replay_file: str = ""
    """npz with ``u`` (T, 1024) causal features from the first video frame on and ``br_yaw0`` (rad), e.g. the export's
    ``<policy_name>_check.npz``. Relative paths are resolved under assets/models/<robot>/rgb2sm/."""

    @property
    def replay_path(self) -> str:
        p = self.replay_file or f"{self.policy_name}_check.npz"
        return p if p.startswith("/") else (ASSETS_DIR / f"models/{self.robot}/rgb2sm/{p}").as_posix()

    delay_s: float = 0.26
    """Fixed imitation delay (stream): step k runs at t0 + delay_s + 0.02 k and imitates video time 0.02 k, where t0 is
    the capture time of video frame 0. Must cover the window's look-ahead (largest offset + 1 control step = 0.22 s)
    plus the vision latency (capture -> u received, ~20-40 ms)."""

    start_on_switch: bool = False
    """Multi-policy pipelines: start a new video session whenever the pipeline switches to this policy (its reset)."""
    autostart: bool = False
    """Start the video on the first step (sim). Off: start with the [MOTION_FADE_IN] command (real robot, after the
    prepare phase: keyboard shift+<, joystick / Unitree remote L1+R1+X)."""

    # ======= SIMULATION EVALUATION (optional, needs base_pos) =======
    eval_ref_path: str = ""
    """Ground-truth G1 reference of the clip (BR-IK npz, 50 Hz) -- only to report falls with the training rule (pelvis
    height deviation > 0.25 m or tilt deviation > 0.8). Never a policy input."""
    eval_result_dir: str | None = None
    exit_on_done: bool = False
