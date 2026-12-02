"""End-to-end timing of an RGB2SuperMimic policy with its vision process (11-24): headless MuJoCo, real time, stream source.

Start the vision process first (it prints its per-stage timing and GPU memory at the session end), then e.g.
    python scripts/bench_rgb2sm_e2e.py -c mirrorman_headless --port 29750 --max-s 60
Measured on the robot side, per control step (50 Hz):
  * capture -> received at the policy (vision latency incl. TCP),
  * staleness of the newest window frame: the window's last offset needs video frame f = round(0.6 (k + 1 + max offset));
    the policy uses the newest received frame <= f -- how many frames older it is (0 = on time; the robot imitates the
    video with the fixed delay delay_s, look-ahead 0.22 s, so latency up to delay_s - 0.22 s costs nothing),
  * policy compute (observation + TorchScript actor) and the whole pipeline step.
"""

import argparse
import json
import time

import numpy as np

import robojudo.pipeline
from robojudo.config.config_manager import ConfigManager


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="mirrorman_headless")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--max-s", type=float, default=60.0)
    ap.add_argument("--eval-ref", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cfg = ConfigManager(config_name=a.config).get_cfg()
    cfg.policy.exit_on_done = False
    cfg.policy.eval_ref_path = a.eval_ref
    if a.port:
        cfg.policy.vision_port = a.port
    pipeline = getattr(robojudo.pipeline, cfg.pipeline_type)(cfg=cfg)
    pol = pipeline.policy.policy
    src = pol.source
    stale, t_obs, t_act, t_step = [], [], [], []
    max_off = max(pol.offsets)
    get_obs, get_act = pol.get_observation, pol.get_action

    def get_observation(env_data, ctrl_data):
        t = time.perf_counter()
        out = get_obs(env_data, ctrl_data)
        t_obs.append(time.perf_counter() - t)
        if not pol.holding and pol.k >= 0:
            f = min(max(int(round(pol.ratio * (pol.k + 1 + max_off))), 0), src.frames() - 1)
            with src.lock:
                avail = [g for g in src.order if g <= f]
            if avail:
                stale.append(f - avail[-1])
        return out

    def get_action(obs):
        t = time.perf_counter()
        out = get_act(obs)
        t_act.append(time.perf_counter() - t)
        return out

    pol.get_observation, pol.get_action = get_observation, get_action
    while not pol.flag_done and max(pol.k, 0) * 0.02 < a.max_s and not pol.failed:
        t = time.time()
        pipeline.step()
        t_step.append(time.time() - t)
        dt = pipeline.dt - (time.time() - t)
        if dt > 0:
            time.sleep(dt)
    lat = np.array(src.lat) * 1000
    st = np.array(stale)
    q = lambda x: {"median": round(float(np.median(x)), 2), "p95": round(float(np.percentile(x, 95)), 2), "max": round(float(np.max(x)), 2)}  # noqa: E731
    res = {
        "config": a.config, "policy": pol.cfg_policy.policy_name, "delay_s": pol.cfg_policy.delay_s, "look_ahead_s": (max_off + 1) * 0.02,
        "steps": len(t_step), "failed": bool(pol.failed),
        "capture_to_policy_ms": q(lat), "frames_received": len(lat),
        "newest_window_frame_stale_frames": {"on_time_frac": round(float((st == 0).mean()), 3), "1": round(float((st == 1).mean()), 3),
                                             "2": round(float((st == 2).mean()), 3), ">=3": round(float((st >= 3).mean()), 3), "mean": round(float(st.mean()), 3)},
        "policy_obs_ms": q(np.array(t_obs) * 1000), "policy_actor_ms": q(np.array(t_act) * 1000), "pipeline_step_ms": q(np.array(t_step) * 1000),
        "control_loop_jumps": pol.stats.get("k_jumps", 0),
    }
    print("E2E", json.dumps(res), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
