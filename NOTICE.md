# Notice

## RoboJuDo (CC BY 4.0)

This repository is a modified copy of [RoboJuDo](https://github.com/HansZ8/RoboJuDo), Copyright (c) 2025 HansZ8,
licensed under the Creative Commons Attribution 4.0 International License (`LICENSE`). Note that RoboJuDo's own README
shows a CC BY-NC 4.0 badge while its LICENSE file states CC BY 4.0; check with the upstream project before any
commercial use.

Changes made for MirrorMan (2026):

* removed the policies other than AMO and the PHP walking policy (Unitree, Unitree w/o gait, Smooth, H2H, BeyondMimic,
  ASAP / KungfuBot, TWIST, ProtoMotions, RGMT, SuperMimic), their configs, motion controllers (motion library, H2H,
  KungfuBot, TWIST, BeyondMimic, TWIST redis), the loco-mimic pipeline, the H1 robot and the PHC submodule;
* added the MirrorMan policy (`robojudo/policy/rgb2sm_policy.py`, `robojudo/config/g1/policy/g1_rgb2sm_policy_cfg.py`),
  the PHP walking policy (`robojudo/policy/php_walk_policy.py`), the MirrorMan pipelines (`robojudo/config/g1/g1_cfg.py`),
  the vision process (`scripts/run_rgb2sm_vision.py`, `scripts/rgb2sm_bp_vision.py`, `scripts/bp_vimo.py`), the latency
  benchmark and switch test (`scripts/bench_rgb2sm_e2e.py`, `scripts/eval_rgb2sm_switch.py`), tests, and
  `scripts/link_weights.sh`;
* the multi-policy pipeline and the Unitree environments are RoboJuDo's, with the changes of our fork.

## Third-party code

| Path | Project | License |
|---|---|---|
| `third_party/tram/` | [TRAM](https://github.com/yufu-wang/tram) (Yufu Wang), VIMO model code only | MIT (`third_party/tram/LICENSE`) |
| `third_party/mujoco_viewer/` | [mujoco-python-viewer](https://github.com/rohanpsingh/mujoco-python-viewer) (Rohan P. Singh) | BSD-2-Clause |
| `robojudo/policy/amo_policy.py` | RoboJuDo's integration of [AMO](https://github.com/OpenTeleVision/AMO) | CC BY 4.0 (RoboJuDo) |

## Third-party weights (not in this repository)

The weights package contains, besides the MirrorMan weights, files of other projects under their own terms: TRAM's VIMO
checkpoint, AMO's policy, Ultralytics YOLO11s (AGPL-3.0), and the SMPL model files (SMPL licence: non-commercial
research use, no redistribution; obtain them from https://smpl.is.tue.mpg.de).
