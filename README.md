# MirrorMan: deployment code

Real-time humanoid imitation of a person seen by a single RGB camera, on the Unitree G1.
This repository contains the deployment stack of MirrorMan (paper: *MirrorMan: End-to-End Real-Time Humanoid Imitation
from Monocular Video*, link TBA): the vision process that turns camera frames into features, and the robot-side policy
that turns those features and the robot's proprioception into joint targets, in MuJoCo (sim-to-sim) and on the real robot.
Training code is not part of this release.

```
camera (30 fps) ── vision process (GPU) ──────────────── TCP ──► robot side (CPU, 50 Hz)
                   YOLO11s person box                            MirrorMan policy (TorchScript):
                   VIMO (TRAM) ViT-H + temporal part              video encoder -> latent -> decoder
                   -> 1556-d feature per frame                   + proprioception history -> joint targets (PD)
```

Measured on an RTX 4090 D (vision) with the robot side in MuJoCo: every camera frame is processed (30 frames/s),
12.8 ms median from image capture to the policy, 4.3 ms per policy step on the CPU; the robot imitates the person with a
fixed lag of 0.26 s. The deployment builds on [RoboJuDo](https://github.com/HansZ8/RoboJuDo) (see Acknowledgments).

## Contents

| Path | What |
|---|---|
| `scripts/run_mirrm_vision.py` | vision process (camera or video file -> features over TCP) |
| `scripts/mirrm_bp_vision.py`, `scripts/bp_vimo.py` | VIMO window pass, TensorRT backbone, CUDA-graph temporal part, BRplus G1 head (first-frame heading) |
| `scripts/run_pipeline.py` | robot side: `python scripts/run_pipeline.py -c <config>` |
| `robojudo/config/g1/g1_cfg.py` | the pipelines (below) |
| `robojudo/policy/mirrm_policy.py` | MirrorMan policy (feature stream, timing, heading alignment, actor) |
| `robojudo/policy/mirrm_latent_policy.py`, `scripts/run_mirrm_latent_server.py` | remote version: robot side of the split policy, latent server on the vision machine |
| `scripts/run_mirrm_latent_local.sh`, `scripts/run_mirrm_onboard.py` | remote version: vision-machine launcher, robot-PC launcher |
| `scripts/export_yolo_trt.py` | YOLO11s as a TensorRT fp16 engine (smaller GPUs) |
| `robojudo/policy/amo_policy.py` | [AMO](https://github.com/OpenTeleVision/AMO) locomotion, the default before / between imitation sessions |
| `robojudo/policy/php_walk_policy.py` | PHP walking policy, backup locomotion |
| `scripts/eval_mirrm_switch.py`, `scripts/bench_mirrm_e2e.py` | headless switch test with the vision stream, end-to-end latency benchmark |
| `tests/` | policy vs. training-simulator rollout, switch flow in MuJoCo (no GPU needed) |
| `scripts/link_weights.sh` | links the weights package into the checkout |
| `third_party/tram/` | the part of TRAM's code that VIMO inference needs (MIT) |

Pipelines (`-c <name>`):

| Name | |
|---|---|
| `mirrorman_replay` | deterministic MuJoCo check without the vision process (features of a recorded clip) |
| `mirrorman` / `mirrorman_headless` | MuJoCo, features streamed by the vision process (with / without viewer) |
| `mirrorman_switch` | MuJoCo test of the real-robot flow: keyboard 1 = AMO locomotion (default), 2 = video imitation, 3 = PHP walking (backup) |
| `mirrorman_real` | real G1, MirrorMan only (L1+R1+X starts after the prepare phase) |
| `mirrorman_switch_real` | real G1: PD prepare -> AMO locomotion (Select) <-> video imitation (Start); D-pad Right = PHP walking (backup); A = shutdown / damping |
| `mirrorman_switch_onboard` | remote version on the robot PC (G1 PC2); buttons as `mirrorman_switch_real` |
| `mirrorman_switch_latent`, `mirrorman{,_ampx}_latent_headless` | MuJoCo checks of the remote version |

## Setup

Two machines (or one machine for simulation): the **robot side** needs no GPU; the **vision machine** needs a CUDA GPU
(TensorRT optional, ~3.2 GB of GPU memory).

```bash
git clone <this repo> MirrorMan && cd MirrorMan
conda create -n mirrorman python=3.11 -y && conda activate mirrorman
pip install -e .                          # robot side (torch, mujoco, ...)
pip install -e third_party/mujoco_viewer  # MuJoCo viewer (vendored)
pip install -r requirements-vision.txt    # vision machine only (ultralytics, einops, timm, yacs, smplx, opencv)
# optional, vision machine: TensorRT (pip install tensorrt) -> the ViT-H runs as an fp16 engine, built on the first start
```

For the real robot install the Unitree SDK binding, see [docs/unitree_setup.md](docs/unitree_setup.md)
(`python submodule_install.py unitree_cpp`, a git submodule).

### Weights

Get the weights package `mirrorman-deploy/` (download link TBA) and link it into the checkout:

```bash
scripts/link_weights.sh /path/to/mirrorman-deploy      # checks the SHA256SUMS
```

| File | From |
|---|---|
| `assets/models/g1/mirrm/mirrm_x_bpa1.{pt,json}` | MirrorMan policy (TorchScript) and its metadata |
| `assets/models/g1/mirrm/mirrm_x_bpa1_vision.json` | vision process settings |
| `assets/models/g1/mirrm/mirrm_x_bpa1_ampx.{pt,json}`, `_vision.json`, `_check.npz` | MirrorMan with the jump fix (higher jumps; same inputs and vision process) |
| `assets/models/g1/mirrm/bp_brplus_g1_head.pt` | BRplus G1 head (first-frame heading of the person) |
| `assets/models/g1/mirrm/mirrm_x_bpa1_check.npz`, `*_replay_*.npz` | recorded feature streams for the replay check |
| `assets/models/g1/mirrm/camera_azure_kinect_1280x720.json` | default camera (Azure Kinect, 1280 x 720) |
| `assets/models/g1/amo/{amo_jit,adapter_jit,adapter_norm_stats}.pt` | AMO locomotion ([OpenTeleVision/AMO](https://github.com/OpenTeleVision/AMO)) |
| `assets/models/g1/php_walk/php_walk_d2.{pt,json}` | PHP walking policy (backup locomotion), D2 weights |
| `assets/vision/vimo_checkpoint.pth.tar` | VIMO checkpoint of [TRAM](https://github.com/yufu-wang/tram) |
| `assets/vision/yolo11s.pt` | [Ultralytics YOLO11s](https://github.com/ultralytics/ultralytics) (downloaded automatically if missing) |
| `assets/vision/smpl/` | SMPL model files read by VIMO (`SMPL_NEUTRAL.pkl`, `smpl_mean_params.npz`, `J_regressor_*.npy`); register at [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de) |

## Usage

**1. Checks without a GPU or camera.** The policy is driven by the features of a recorded MotionPRO clip:

```bash
pytest tests/                                        # actions match the training simulator; switch flow stays up
python scripts/run_pipeline.py -c mirrorman_replay   # the whole clip (~10 min of video) in MuJoCo
```

**2. Simulation with the vision process** (video file played in real time, or `--camera 0`):

```bash
python scripts/run_mirrm_vision.py --video /path/to/video.mp4      # terminal 1, GPU machine
python scripts/run_pipeline.py -c mirrorman                          # terminal 2
```

**3. Real robot.** Vision machine with the camera:
`python scripts/run_mirrm_vision.py --camera 0 --host 0.0.0.0` (add `--show` for a preview window that warns when the
person is not fully in view). Robot side: set `VISION_HOST` and `net_if` in `robojudo/config/g1/g1_cfg.py`, then
`python scripts/run_pipeline.py -c mirrorman_switch_real`. The clocks of the two machines must be synchronised (chrony /
PTP): the robot times the video by the capture timestamps. After the PD prepare phase the robot is in AMO locomotion (Select;
the sticks command the velocity); Start begins a video session (the person should stand fully in view; the robot
imitates with a 0.26 s delay); X does the same with the jump fix (`mirrm_x_bpa1_ampx`: higher jumps, same vision process); Select returns to AMO; D-pad Right switches to the PHP walking policy (backup); A shuts
down (damping). Keep the robot on a gantry for the
first sessions.

**4. Real robot, remote version (wired or Wi-Fi).** The motion control runs on the robot's own PC (G1 PC2), the video
processing on the vision machine. The actor splits at its visual branch: per control step the vision machine computes the
visual latent of the feature window (1536 floats, same window rule and imitation delay as the wired version) and streams it
over TCP; the robot runs proprioception, its own heading, the latent MLP and the decoder, so the actions equal the wired
policy's (`tests/test_mirrm_latent_policy.py`). The stream is one-way and needs no clock synchronisation: the robot derives
its step clock from the arrival times. The session request carries the policy name and the sha256 of its weights, so both
machines must run the same weights.

```bash
bash scripts/run_mirrm_latent_local.sh [--show] [--host <ip>]          # vision machine: vision process + latent server (port 29720)
python scripts/run_mirrm_onboard.py --latent-host <vision machine IP>  # robot PC: mirrorman_switch_onboard (interface enP8p1s0)
#   Wi-Fi: add --latent-margin-ms 30 (absorbs the jitter; the imitation delay grows by the same amount)
#   MuJoCo check of the split on one machine: python scripts/run_mirrm_onboard.py -c mirrorman_latent_headless --latent-host 127.0.0.1
```

The buttons are those of `mirrorman_switch_real`. Smaller vision GPUs (e.g. a laptop RTX 2060): `VIMO_TEMPORAL_TRT=auto`
builds VIMO's temporal part as a TensorRT engine on the first start (needs `onnx`, `onnxruntime`, `onnxconverter-common`),
and `scripts/export_yolo_trt.py` builds YOLO11s as a TensorRT engine (pass it with `YOLO_TRT=<engine>`); together they bring
such a laptop from about 23 to 30 frames/s.

### Camera

No calibration is required for a **static, roughly level** camera that sees the whole body:

* **Intrinsics:** not needed. VIMO's box condition uses focal = image diagonal and principal point = image centre, the
  convention of the training features; on MotionPRO the calibrated focal gives the same accuracy. To use a calibration
  anyway: `--focal-mode calibrated --camera-json <your.json>` (same fields as `camera_azure_kinect_1280x720.json`), or
  `--focal <px> --principal <cx> <cy>`. Other resolutions work (the defaults follow the frame size); the training videos
  were 1280 x 720.
* **Extrinsics:** not needed. Nothing is estimated online; the person's heading is aligned with the robot's at the first
  frame of every session, and the camera position never enters. Only the camera **tilt** matters slightly, for that
  first-frame heading: a pitch of 10 deg changes it by 0.1 deg (median), 20 deg by 0.4 deg. For a clearly tilted camera
  pass `--cam-pitch-deg <down> --cam-roll-deg <roll>`.
* The camera must not move during a session.

## Acknowledgments and licenses

* The robot-side framework is a trimmed copy of [RoboJuDo](https://github.com/HansZ8/RoboJuDo) by HansZ8 (CC BY 4.0,
  see `LICENSE`); we removed the other policies and controllers and added the MirrorMan policy, configs and vision
  process. See `NOTICE.md` for the list of changes and third-party components.
* `third_party/tram/`: model code of [TRAM](https://github.com/yufu-wang/tram) (MIT, Yufu Wang).
* `third_party/mujoco_viewer/`: [mujoco-python-viewer](https://github.com/rohanpsingh/mujoco-python-viewer) (BSD-2-Clause).
* `robojudo/policy/amo_policy.py` and the AMO weights: [AMO](https://github.com/OpenTeleVision/AMO) (RoboJuDo's integration).
* Weights from third parties keep their licenses: TRAM / VIMO, AMO, Ultralytics YOLO11 (AGPL-3.0), SMPL (non-commercial
  research license, not redistributable).

## Citation

```bibtex
@article{mirrorman2026,
  title  = {MirrorMan: End-to-End Real-Time Humanoid Imitation from Monocular Video},
  author = {TBA},
  year   = {2026}
}
```
