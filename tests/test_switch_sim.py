"""Headless MuJoCo run of the deployment switch flow without the vision process (MirrorMan replays its recorded features):
AMO locomotion (policy 0, default) -> MirrorMan video imitation (policy 1) -> PHP walking (policy 2, backup) -> AMO ->
MirrorMan with the jump fix (policy 3) -> AMO.
The robot must stay up in every phase (pelvis above 0.5 m).

    python tests/test_switch_sim.py          # or: pytest tests/test_switch_sim.py
"""

import numpy as np

import robojudo.pipeline
from robojudo.config.config_manager import ConfigManager

PLAN = (("amo", 0, 150), ("mirrorman", 1, 500), ("walk", 2, 150), ("amo", 0, 150), ("mirrorman_ampx", 3, 500), ("amo", 0, 150))  # (name, policy id, control steps)


def test_switch_flow_stays_up():
    cfg = ConfigManager(config_name="mirrorman_switch").get_cfg()
    cfg.env.headless = True
    cfg.ctrl = []
    for i in (1, 3):
        cfg.policies[i].visual_source = "replay"  # features of the recorded clip instead of the vision stream
    pipeline = getattr(robojudo.pipeline, cfg.pipeline_type)(cfg=cfg)
    pm, env = pipeline.policy_manager, pipeline.env
    for name, pid, steps in PLAN:
        if pm.current_policy_id != pid:
            pm.switch_policy(pid)
        z = []
        for _ in range(steps):
            pipeline.step()
            z.append(float(env.base_pos[2]))
        print(f"{name}: {steps} steps, pelvis height min {min(z):.3f} m, last {z[-1]:.3f} m")
        assert np.isfinite(z).all() and min(z) > 0.5, (name, min(z))


if __name__ == "__main__":
    test_switch_flow_stays_up()
