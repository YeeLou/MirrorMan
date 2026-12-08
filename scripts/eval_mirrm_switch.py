"""Headless MuJoCo check of the multi-policy flow walking -> video imitation (MirrorMan) -> walking ...
(mirrorman_switch without viewer / keyboard; the switches are issued by this script at fixed times).

    python scripts/run_mirrm_vision.py --video /path/1.mp4 --dur-s 60      # vision process first
    python scripts/eval_mirrm_switch.py --eval-ref /path/<clip>.npz
"""

import argparse
import time

import numpy as np

import robojudo.pipeline
from robojudo.config.config_manager import ConfigManager


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-ref", default="")
    ap.add_argument(
        "--plan",
        default="amo:3,mirrorman:30,amo:3,mirrorman:10",
        help="phase:seconds, ... (amo / mirrorman / walk / mirrorman_ampx); walk@vx/vy/wz:seconds walks with that velocity command (PhpWalkPolicy, policy 2)",
    )
    ap.add_argument("--port", type=int, default=0, help="vision port (default: the config's)")
    a = ap.parse_args()
    cfg = ConfigManager(config_name="mirrorman_switch").get_cfg()
    cfg.env.headless = True
    cfg.ctrl = []
    for p in (cfg.policies[1], cfg.policies[3]):  # the two video policies
        p.eval_ref_path = a.eval_ref
        if a.port:
            p.vision_port = a.port
    pipeline = getattr(robojudo.pipeline, cfg.pipeline_type)(cfg=cfg)
    pm = pipeline.policy_manager
    ids = {"amo": 0, "mirrorman": 1, "walk": 2, "mirrorman_ampx": 3}
    env = pipeline.env
    log = []
    for phase in a.plan.split(","):
        name, dur = phase.split(":")
        cmd = None
        if "@" in name:
            name, c = name.split("@")
            cmd = np.array([float(x) for x in c.split("/")], dtype=np.float32)
        pid = ids[name]
        if pm.current_policy_id != pid:
            pm.switch_policy(pid)
        if pid == 2:
            pm.policy_by_id(2).policy.cmd_override = cmd if cmd is not None else np.zeros(3, np.float32)
        z_min, n = np.inf, 0
        t_end = time.time() + float(dur)
        while time.time() < t_end:
            t = time.time()
            pipeline.step()
            z_min = min(z_min, float(env.base_pos[2]))
            n += 1
            dt = pipeline.dt - (time.time() - t)
            if dt > 0:
                time.sleep(dt)
        s = {
            "phase": name + ("" if cmd is None else "@" + "/".join(f"{x:g}" for x in cmd)),
            "s": float(dur),
            "steps": n,
            "active": pm.policy.name,
            "pelvis_z_min": round(z_min, 3),
        }
        video = pm.policy_by_id(pid).policy
        if hasattr(video, "eval_summary"):  # a video policy
            s.update(
                {
                    k: video.eval_summary()[k]
                    for k in ("failed", "last_k", "vision_latency_ms_median", "control_loop_jumps")
                }
            )
        log.append(s)
        print("PHASE", s, flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
