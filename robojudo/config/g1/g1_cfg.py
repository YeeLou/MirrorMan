"""MirrorMan pipelines for the Unitree G1 (RoboJuDo configs). ``python scripts/run_pipeline.py -c <name>``:

  mirrorman               MuJoCo with viewer; features streamed by the vision process (video file or camera), real time
  mirrorman_headless      the same without viewer / keyboard; reports falls and exits at the video end
  mirrorman_replay        deterministic check without the vision process: features replayed from mirrm_x_bpa1_check.npz
  mirrorman_real          real G1 (unitree_cpp), MirrorMan only: start the imitation with L1+R1+X after the prepare phase
  mirrorman_switch        MuJoCo test of the real-robot flow: AMO locomotion (keyboard 1) <-> video imitation (2); PHP walking (3, backup);
                          video imitation with the jump fix (4)
  mirrorman_switch_real   real G1: PD prepare -> AMO locomotion (Select) <-> video imitation (Start; X = with the jump fix); PHP
                          walking (D-pad Right, backup); A = shutdown / damping
  mirrorman_ampx{,_headless,_replay,_real}   as above with mirrm_x_bpa1_ampx (the jump fix; same vision process)

Remote setup (motion control on the robot, video processing on the vision machine, visual latents over a wired link or Wi-Fi;
robojudo/policy/mirrm_latent_policy.py, scripts/run_mirrm_latent_server.py):
  mirrorman_switch_onboard  real G1, runs ON the robot PC (G1 PC2): buttons as mirrorman_switch_real
  mirrorman_switch_latent   MuJoCo test of the remote flow (keyboard as mirrorman_switch)
  mirrorman{,_ampx}_latent_headless   headless MuJoCo checks of the split policies

The vision process runs first, on the GPU machine with the camera (see README):
  python scripts/run_mirrm_vision.py --policy-name mirrm_x_bpa1 --video /path/to/video.mp4    # or --camera 0 --host 0.0.0.0
"""

import os

from robojudo.config import ROOT_DIR, cfg_registry
from robojudo.controller.ctrl_cfgs import KeyboardCtrlCfg, UnitreeCtrlCfg
from robojudo.pipeline.pipeline_cfgs import RlMultiPolicyPipelineCfg, RlPipelineCfg

from .env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from .env.g1_real_env_cfg import G1RealEnvCfg, G1UnitreeCfg
from .policy.g1_amo_policy_cfg import G1AmoPolicyCfg
from .policy.g1_php_walk_policy_cfg import G1PhpWalkPolicyCfg
from .policy.g1_mirrm_policy_cfg import (
    G1MirrorManAMPXLatentPolicyCfg,
    G1MirrorManAMPXPolicyCfg,
    G1MirrorManLatentPolicyCfg,
    G1MirrorManPolicyCfg,
)

VISION_HOST = "192.168.123.100"  # note: the vision machine on the robot's network


@cfg_registry.register
class mirrorman(RlPipelineCfg):
    """MirrorMan in MuJoCo, real time: the robot imitates the person streamed by the vision process.

        python scripts/run_mirrm_vision.py --policy-name mirrm_x_bpa1 --video /path/1.mp4     # or --camera 0
        python scripts/run_pipeline.py -c mirrorman

    The video starts on the first step (autostart). Keyboard: ` reborn.
    """

    robot: str = "g1"
    env: G1MujocoEnvCfg = G1MujocoEnvCfg()
    ctrl: list[KeyboardCtrlCfg] = [KeyboardCtrlCfg()]
    policy: G1MirrorManPolicyCfg = G1MirrorManPolicyCfg(autostart=True)


@cfg_registry.register
class mirrorman_headless(mirrorman):
    """Headless real-time sim test with the vision stream: no viewer / keyboard, reports falls (needs eval_ref_path for the
    rule of the training simulator) and exits at the video end."""

    env: G1MujocoEnvCfg = G1MujocoEnvCfg(headless=True)
    ctrl: list[KeyboardCtrlCfg] = []
    policy: G1MirrorManPolicyCfg = G1MirrorManPolicyCfg(
        autostart=True,
        eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/stream").as_posix(),
        exit_on_done=True,
    )


@cfg_registry.register
class mirrorman_replay(mirrorman):
    """Deterministic headless sim check without the vision process: the features of a MotionPRO eval clip replayed from
    ``mirrm_x_bpa1_check.npz``, step-indexed, full speed."""

    env: G1MujocoEnvCfg = G1MujocoEnvCfg(headless=True)
    ctrl: list[KeyboardCtrlCfg] = []
    run_fullspeed: bool = True
    policy: G1MirrorManPolicyCfg = G1MirrorManPolicyCfg(
        visual_source="replay",
        autostart=True,
        eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/replay").as_posix(),
        exit_on_done=True,
    )


@cfg_registry.register
class mirrorman_real(RlPipelineCfg):
    """MirrorMan on the real G1 (unitree_cpp), single policy.

    1. vision machine (GPU, camera): ``python scripts/run_mirrm_vision.py --policy-name mirrm_x_bpa1 --camera 0 --host 0.0.0.0``
       (clocks of both machines synchronised, e.g. chrony / PTP: the robot times the video by the capture timestamps)
    2. robot side: ``python scripts/run_pipeline.py -c mirrorman_real`` (set VISION_HOST and net_if)
    3. after the prepare phase (default pose, robot on the gantry) start the imitation with L1+R1+X; L1+R1+B pauses
       (the policy keeps balancing on the current window), L1+R1+A shuts down.
    """

    robot: str = "g1"
    env: G1RealEnvCfg = G1RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=G1UnitreeCfg(net_if="eth0"),  # note: change to your network interface
        update_with_fk=True,  # the policy needs the torso orientation (IMU + FK)
    )
    ctrl: list[UnitreeCtrlCfg] = [UnitreeCtrlCfg()]
    do_safety_check: bool = False  # "Robot fallen" tilt check off
    policy: G1MirrorManPolicyCfg = G1MirrorManPolicyCfg(autostart=False, vision_host=VISION_HOST)


@cfg_registry.register
class mirrorman_ampx(mirrorman):
    """As mirrorman with mirrm_x_bpa1_ampx (the jump fix); the vision process is the same (``--policy-name mirrm_x_bpa1``
    or ``mirrm_x_bpa1_ampx``: identical vision settings)."""

    policy: G1MirrorManAMPXPolicyCfg = G1MirrorManAMPXPolicyCfg(autostart=True)


@cfg_registry.register
class mirrorman_ampx_headless(mirrorman_headless):
    policy: G1MirrorManAMPXPolicyCfg = G1MirrorManAMPXPolicyCfg(
        autostart=True,
        eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/stream").as_posix(),
        exit_on_done=True,
    )


@cfg_registry.register
class mirrorman_ampx_replay(mirrorman_replay):
    """As mirrorman_replay with mirrm_x_bpa1_ampx (features from ``mirrm_x_bpa1_ampx_check.npz``)."""

    policy: G1MirrorManAMPXPolicyCfg = G1MirrorManAMPXPolicyCfg(
        visual_source="replay",
        autostart=True,
        eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/replay").as_posix(),
        exit_on_done=True,
    )


@cfg_registry.register
class mirrorman_ampx_real(mirrorman_real):
    """As mirrorman_real with mirrm_x_bpa1_ampx."""

    policy: G1MirrorManAMPXPolicyCfg = G1MirrorManAMPXPolicyCfg(autostart=False, vision_host=VISION_HOST)


@cfg_registry.register
class mirrorman_switch(RlMultiPolicyPipelineCfg):
    """MuJoCo test of the real-robot flow: locomotion first, then the video imitation. Start the vision process first, then
    ``python scripts/run_pipeline.py -c mirrorman_switch``. Keyboard: 1 = AMO locomotion (default), 2 = video imitation
    (every switch starts a new video session), 3 = PHP walking (backup; w / s / a / d / q / e step the velocity command,
    x stops), 4 = video imitation with the jump fix (mirrm_x_bpa1_ampx, same vision process). ` = reborn."""

    robot: str = "g1"
    env: G1MujocoEnvCfg = G1MujocoEnvCfg()
    ctrl: list[KeyboardCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers_extra={"1": "[POLICY_SWITCH],0", "2": "[POLICY_SWITCH],1", "3": "[POLICY_SWITCH],2", "4": "[POLICY_SWITCH],3"}
        )
    ]
    policies: list[G1AmoPolicyCfg | G1MirrorManPolicyCfg | G1PhpWalkPolicyCfg | G1MirrorManAMPXPolicyCfg] = [
        G1AmoPolicyCfg(),
        G1MirrorManPolicyCfg(start_on_switch=True),
        G1PhpWalkPolicyCfg(),
        G1MirrorManAMPXPolicyCfg(start_on_switch=True),
    ]


@cfg_registry.register
class mirrorman_switch_real(RlMultiPolicyPipelineCfg):
    """Real G1: PD prepare -> locomotion (AMO, default) -> video imitation; PHP walking as a backup locomotion policy.

    1. vision machine (GPU + camera): ``python scripts/run_mirrm_vision.py --policy-name mirrm_x_bpa1 --camera 0 --host 0.0.0.0``
       (see README for the camera: no calibration needed for a roughly level camera)
    2. robot side: ``python scripts/run_pipeline.py -c mirrorman_switch_real`` (set VISION_HOST / net_if)
    3. Unitree remote: Select = AMO locomotion (policy 0, the default after prepare; sticks command the velocity), Start =
       video imitation (policy 1; each switch starts a new video session, the person should stand in view, the robot imitates
       with a 0.26 s delay), X = video imitation with the jump fix (policy 3, mirrm_x_bpa1_ampx; same vision process),
       D-pad Right = PHP walking (policy 2, backup), A = shutdown / damping. Go back to locomotion (Select) before ending a
       session.
    """

    robot: str = "g1"
    env: G1RealEnvCfg = G1RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=G1UnitreeCfg(
            net_if="eth0",  # note: change to your network interface
            enable_odometry=False,
        ),
        odometry_type="DUMMY",
        update_with_fk=True,
    )
    ctrl: list[UnitreeCtrlCfg] = [
        UnitreeCtrlCfg(
            combination_init_buttons=[],
            triggers={"A": "[SHUTDOWN]"},
            triggers_extra={"Select": "[POLICY_SWITCH],0", "Start": "[POLICY_SWITCH],1", "Right": "[POLICY_SWITCH],2",
                            "X": "[POLICY_SWITCH],3"},
        ),
    ]
    policies: list[G1AmoPolicyCfg | G1MirrorManPolicyCfg | G1PhpWalkPolicyCfg | G1MirrorManAMPXPolicyCfg] = [
        G1AmoPolicyCfg(),
        G1MirrorManPolicyCfg(start_on_switch=True, vision_host=VISION_HOST),
        G1PhpWalkPolicyCfg(),
        G1MirrorManAMPXPolicyCfg(start_on_switch=True, vision_host=VISION_HOST),
    ]

    do_safety_check: bool = False

    prepare_traj_len: int = 300
    prepare_blend_steps: int = 120
    prepare_reset_ratio: float = 0.8


# ---------------- remote: motion control on the robot (G1 PC2), video processing on the vision machine, visual latents over TCP
# (robojudo/policy/mirrm_latent_policy.py, scripts/run_mirrm_latent_server.py). The wired configs above are unchanged.
LATENT_HOST = os.environ.get("MIRRORMAN_LATENT_HOST", VISION_HOST)  # the vision machine as seen from the robot PC
LOCAL_LATENT_HOST = os.environ.get("MIRRORMAN_LATENT_HOST", "127.0.0.1")  # MuJoCo checks: latent server on this machine


@cfg_registry.register
class mirrorman_latent_headless(mirrorman_headless):
    """Headless MuJoCo check of the remote split: the robot side of mirrm_x_bpa1 in simulation, the latents from the latent
    server at $MIRRORMAN_LATENT_HOST (default 127.0.0.1); jitter margin $MIRRORMAN_LATENT_MARGIN_MS (default 5 ms)."""

    policy: G1MirrorManLatentPolicyCfg = G1MirrorManLatentPolicyCfg(
        autostart=True,
        latent_host=LOCAL_LATENT_HOST,
        latent_margin_s=float(os.environ.get("MIRRORMAN_LATENT_MARGIN_MS", "5")) / 1000.0,
        eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/latent").as_posix(),
        exit_on_done=True,
    )


@cfg_registry.register
class mirrorman_ampx_latent_headless(mirrorman_latent_headless):
    policy: G1MirrorManAMPXLatentPolicyCfg = G1MirrorManAMPXLatentPolicyCfg(
        autostart=True,
        latent_host=LOCAL_LATENT_HOST,
        latent_margin_s=float(os.environ.get("MIRRORMAN_LATENT_MARGIN_MS", "5")) / 1000.0,
        eval_result_dir=(ROOT_DIR / "logs/mirrorman_eval/latent").as_posix(),
        exit_on_done=True,
    )


@cfg_registry.register
class mirrorman_switch_latent(mirrorman_switch):
    """MuJoCo test of the remote flow (as mirrorman_switch): the split policies take their latents from the latent server at
    $MIRRORMAN_LATENT_HOST (default 127.0.0.1). Keyboard: 1 = AMO locomotion, 2 = video imitation, 3 = PHP walking,
    4 = video imitation with the jump fix."""

    policies: list[G1AmoPolicyCfg | G1MirrorManLatentPolicyCfg | G1PhpWalkPolicyCfg | G1MirrorManAMPXLatentPolicyCfg] = [
        G1AmoPolicyCfg(),
        G1MirrorManLatentPolicyCfg(start_on_switch=True, latent_host=LOCAL_LATENT_HOST),
        G1PhpWalkPolicyCfg(),
        G1MirrorManAMPXLatentPolicyCfg(start_on_switch=True, latent_host=LOCAL_LATENT_HOST),
    ]


@cfg_registry.register
class mirrorman_switch_onboard(mirrorman_switch_real):
    """Real G1, remote: this pipeline runs ON the robot PC (G1 PC2, low-level DDS on enP8p1s0), the video processing on the
    vision machine (scripts/run_mirrm_latent_local.sh: vision process + latent server), which streams the visual latent of
    every control step over the wired link or Wi-Fi; the robot computes heading, latent and actions from its own state. No
    clock synchronisation is needed.

        vision machine: bash scripts/run_mirrm_latent_local.sh [--show]
        robot PC:       python scripts/run_mirrm_onboard.py --latent-host <vision machine IP> [--latent-margin-ms 30]

    Unitree remote as mirrorman_switch_real: Select = AMO locomotion, Start = video imitation, X = with the jump fix,
    D-pad Right = PHP walking, A = shutdown / damping. Latent server: $MIRRORMAN_LATENT_HOST (default VISION_HOST);
    interface: $MIRRORMAN_NET_IF (default enP8p1s0).
    """

    env: G1RealEnvCfg = G1RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=G1UnitreeCfg(
            net_if=os.environ.get("MIRRORMAN_NET_IF", "enP8p1s0"),  # G1 PC2 (Jetson) interface to the low-level controller
            enable_odometry=False,
        ),
        odometry_type="DUMMY",
        update_with_fk=True,
    )
    policies: list[G1AmoPolicyCfg | G1MirrorManLatentPolicyCfg | G1PhpWalkPolicyCfg | G1MirrorManAMPXLatentPolicyCfg] = [
        G1AmoPolicyCfg(),
        G1MirrorManLatentPolicyCfg(start_on_switch=True, latent_host=LATENT_HOST),
        G1PhpWalkPolicyCfg(),
        G1MirrorManAMPXLatentPolicyCfg(start_on_switch=True, latent_host=LATENT_HOST),
    ]
