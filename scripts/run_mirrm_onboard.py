"""Robot side (G1 PC2) of the remote MirrorMan setup: run_pipeline.py with the addresses given on the command line.

    python scripts/run_mirrm_onboard.py --latent-host <vision machine IP>            # mirrorman_switch_onboard
    python scripts/run_mirrm_onboard.py --latent-host 192.168.123.100 --net-if enP8p1s0
    # MuJoCo checks without the motors (headless, exits at the video end):
    python scripts/run_mirrm_onboard.py -c mirrorman_latent_headless --latent-host 127.0.0.1

--latent-host / --latent-port override every remote MirrorMan policy of the config (default: the config's, or $MIRRORMAN_LATENT_HOST),
--net-if the robot's low-level interface (default: the config's, or $MIRRORMAN_NET_IF). This checkout's robojudo package is
imported even if another RoboJuDo is installed in the environment.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, before an installed (editable) RoboJuDo of the environment

try:  # the robot PC usually has no mujoco_viewer (GUI); MujocoEnv imports it even when headless
    import mujoco_viewer  # noqa: F401
except ImportError:
    import types

    class _NoViewer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("mujoco_viewer is not installed here: use a headless MuJoCo config (e.g. mirrorman_latent_headless)")

    sys.modules["mujoco_viewer"] = types.SimpleNamespace(MujocoViewer=_NoViewer)

import robojudo  # noqa: E402
import robojudo.pipeline  # noqa: E402
from robojudo.config.config_manager import ConfigManager  # noqa: E402

logger = logging.getLogger("robojudo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="mirrorman_switch_onboard")
    ap.add_argument("--latent-host", default="", help="IP of the vision machine running scripts/run_mirrm_latent_server.py")
    ap.add_argument("--latent-port", type=int, default=0)
    ap.add_argument("--latent-margin-ms", type=float, default=-1.0,
                    help="jitter margin of the robot's step clock (default: the config's 5 ms; wireless: ~30 ms). The imitation delay "
                         "grows by the same amount; late latents (beyond the margin) make the robot hold the previous one")
    ap.add_argument("--net-if", default="", help="network interface of the robot's low-level DDS (G1 PC2: enP8p1s0)")
    ap.add_argument("--device", default="", help="optional device override (onboard Jetson Orin enables TensorRT GPU automatically; set MIRRORMAN_TRT=0 to force CPU)")
    a = ap.parse_args()
    if Path(robojudo.__file__).resolve().parents[1] != ROOT:
        raise RuntimeError(f"imported robojudo from {robojudo.__file__}, expected {ROOT}")
    cfg = ConfigManager(config_name=a.config).get_cfg()
    if a.device:
        cfg.device = a.device
    pols = cfg.policies if getattr(cfg, "policies", None) else [cfg.policy]
    remote = [p for p in pols if hasattr(p, "latent_host")]
    for p in remote:
        if a.latent_host:
            p.latent_host = a.latent_host
        if a.latent_port:
            p.latent_port = a.latent_port
        if a.latent_margin_ms >= 0:
            p.latent_margin_s = a.latent_margin_ms / 1000.0
    if a.net_if:
        if not hasattr(cfg.env, "unitree"):
            raise ValueError(f"{a.config}: --net-if given, but its env ({cfg.env.env_type}) has no Unitree interface")
        cfg.env.unitree.net_if = a.net_if
    logger.info(f"config {a.config}; latent server {sorted({(p.latent_host, p.latent_port) for p in remote})}, margin "
                f"{sorted({round(p.latent_margin_s * 1000, 1) for p in remote})} ms; "
                f"net_if {getattr(getattr(cfg.env, 'unitree', None), 'net_if', '-')}; robojudo {Path(robojudo.__file__).parent}")

    pipeline = getattr(robojudo.pipeline, cfg.pipeline_type)(cfg=cfg)
    if not cfg.env.is_sim:
        pipeline.prepare()
    # the loop of scripts/run_pipeline.py
    while True:
        time_start = time.time()
        pipeline.step()
        time_diff = time.time() - time_start
        if not cfg.run_fullspeed:
            time_diff = pipeline.dt - time_diff
            if time_diff > 0:
                time.sleep(time_diff)
            elif not cfg.env.is_sim:
                logger.error(f"Warning: frame drop -> {time_diff}")
                if time_diff < -0.2:
                    logger.critical("Exiting due to excessive frame drop")
                    pipeline.env.shutdown()
                    time.sleep(10)
                    break


if __name__ == "__main__":
    main()
