# MirrorMan: Closing the Loop from Monocular Video to Real-Time Humanoid Imitation

<p align="center">
  <a href="https://yeelou.github.io/MirrorMan-web"><strong>🌐 Project Website &amp; Video Gallery</strong></a> ·
  <a href="https://arxiv.org/abs/2612.34555"><strong>📝 arXiv (2612.34555)</strong></a> ·
  <a href="https://yeelou.github.io/MirrorMan-web/assets/MirrorMan_Paper.pdf"><strong>📄 Paper (PDF)</strong></a> ·
  <a href="docs/extending.md"><strong>🧩 Adding New Policies &amp; Tasks</strong></a> ·
  <a href="train/README.md"><strong>🏋️ Training Code (Coming Soon)</strong></a>
</p>

<p align="center">
  <img src="docs/teaser.png" alt="MirrorMan Teaser" width="100%">
</p>

**MirrorMan** is an end-to-end closed-loop framework for real-time monocular video-driven humanoid imitation on the **Unitree G1**. Instead of chaining separate open-loop pose estimation, kinematic retargeting, and tracking stages, MirrorMan maps causal visual motion features directly into the latent goal space of a frozen motion controller and optimizes executed robot motion end-to-end via analytic gradients through a learned differentiable world model, combined with asymmetric train-only plantar pressure contact supervision, fine torso-relative upper-limb refinement, and onboard causal IMU root-displacement feedback.

This repository provides a clean, modular **sim-to-sim (MuJoCo)** and **sim-to-real (Unitree G1)** deployment framework—supporting both **wired** and **wireless / onboard (`G1 PC2`)** execution—bundling the three Stage-III deployment policies:

| Policy Name | Role | Whole-Clip MPJPE | 10-min Drift | Foot Sensors |
| :--- | :--- | :---: | :---: | :---: |
| **`mirrorman`** *(default, full policy)* | Closed-loop real-time policy with pressure-guided contact, fine upper-limb, flight refinement, **causal-window yaw feedback**, and **50 Hz onboard neural IMU root-displacement feedback** (`mirrorman_traj.pt`) | **29.6 mm** | **0.82 m** *(0.82–0.85 m, 3-seed)* | None |
| **`mirrorman_no_imu_fb`** *(w/o IMU root & yaw feedback)* | Real-time policy with pressure-guided contact, fine upper-limb, and flight refinement, without onboard IMU root-displacement or window-yaw feedback | 29.5 mm | 1.13 m *(1.13–1.85 m, 3-seed)* | None |
| **`mirrorman_no_contact_fine`** *(w/o contact, fine arm & IMU feedback)* | Real-time causal policy with flight-adaptive jump refinement, without pressure-guided contact, fine upper-limb refinement, or onboard IMU feedback | 31.4 mm | 1.93 m | None |

---

## System & Code Architecture

```text
RGB Camera (30 fps) ──► Vision Machine (GPU, TensorRT) ───────── TCP / Wi-Fi ─────────► Robot Side (CPU, 50 Hz)
                        YOLO11s person detector                                         MirrorMan Policy (TorchScript)
                        Causal VIMO (ViT-H + temporal window)                           + 50 Hz Onboard IMU Root Net
                        -> 1556-d features (wired) or 1536-d visual latents (wireless)  + Proprioception -> Joint PD Targets
```

The codebase is organized into decoupled, auto-discovering layers so adding new policies or new tasks requires **zero edits to core framework files** (see **[docs/extending.md](docs/extending.md)**):

```text
MirrorMan/
├── assets/
│   ├── robots/g1/                 # Unitree G1 29-DoF MJCF / STL meshes
│   ├── models/g1/                 # Policy checkpoints: mirrm/{mirrorman, mirrorman_no_imu_fb, mirrorman_no_contact_fine}, amo/
│   └── vision/                    # Linked vision backbone weights: vimo_checkpoint.pth.tar, yolo11s.pt, smpl/
├── robojudo/
│   ├── policy/                    # Policy implementations (*_policy.py auto-registered)
│   │   ├── mirrm_policy.py        # Wired MirrorMan policy
│   │   ├── mirrm_latent_policy.py # Wireless / remote-latent split policy (robot side)
│   │   ├── mirrm_root.py          # Start-aligned closed-loop root-displacement feedback
│   │   └── amo_policy.py          # Default standing/walking safety policy
│   ├── environment/               # MuJoCo sim & UnitreeCppEnv / UnitreeEnv hardware interfaces
│   ├── tools/imu_net_odometry.py  # 50 Hz causal neural IMU trajectory estimator with quiet-stance gate
│   ├── pipeline/                  # 50 Hz single-policy & multi-policy execution loops
│   └── config/g1/
│       ├── policy/                # Policy configs & make_mirrm_policy_cfgs() factory (auto-discovered)
│       └── tasks/                 # Modular task suites (*_tasks.py auto-discovered)
│           ├── builders.py        # register_imitation_task_suite() & sim/real env builders
│           ├── imitation_tasks.py # Single-policy tasks (mirrorman_*, mirrorman_no_imu_fb_*)
│           └── switch_tasks.py    # Declarative multi-policy switching tasks (mirrorman_switch_*)
├── scripts/
│   ├── run_pipeline.py            # Unified task runner: python scripts/run_pipeline.py -c <task>
│   ├── run_mirrm_vision.py        # 30 fps GPU vision server (YOLO11s + causal VIMO + TensorRT)
│   ├── run_mirrm_real_local.sh    # Single-laptop wired real-G1 launcher
│   ├── run_mirrm_latent_local.sh  # Wireless vision + auto-discovering latent server launcher
│   ├── run_mirrm_onboard.py       # Wireless robot-PC launcher (runs on Unitree G1 PC2)
│   └── link_weights.sh            # One-step linker for local deployment weights folder
├── docs/
│   ├── extending.md               # Templates for adding new policies & new tasks
│   └── unitree_setup.md           # Unitree G1 C++ SDK & network setup
└── train/                         # Training code (coming soon)
```

---

## Installation

```bash
git clone https://github.com/YeeLou/MirrorMan.git && cd MirrorMan
conda create -n mirrorman python=3.11 -y && conda activate mirrorman
pip install -e .                          # Robot-side control & MuJoCo simulation
pip install -e third_party/mujoco_viewer  # MuJoCo interactive viewer
pip install -r requirements-vision.txt    # Vision machine only (ultralytics, einops, timm, yacs, smplx, opencv)
```

---

## Official Models, Third-Party Files & Weight Setup

All **MirrorMan motion-control and onboard IMU weights** (`mirrorman.pt`, `mirrorman_traj.pt`, `mirrorman_no_imu_fb.pt`, `mirrorman_no_contact_fine.pt`, `bp_brplus_g1_head.pt`, and `amo/*`) are **already included directly in this repository** under `assets/models/g1/`—deterministic simulation replay (`mirrorman_replay`) works immediately after `git clone` with no extra downloads.

For live camera or video inference (`scripts/run_mirrm_vision.py`), several **large third-party vision models, body parameter files, and hardware SDKs** exceed GitHub file limits or cannot be redistributed under their licenses:

| Required Model / Component | Official Source & Download Link | License / Note | Target Path in Repo |
| :--- | :--- | :--- | :--- |
| **1. SMPL Neutral Body Model** (`SMPL_NEUTRAL.pkl`) | [**Official MPI SMPL Portal**](https://smpl.is.tue.mpg.de) *(register & download SMPL v1.0.0 / v1.1.0 for Python, rename neutral `.pkl` to `SMPL_NEUTRAL.pkl`)* | SMPL Non-Commercial Research License *(redistribution prohibited)* | `assets/vision/smpl/SMPL_NEUTRAL.pkl` *(linked to `third_party/tram/data/smpl/`)* |
| **2. TRAM / VIMO Checkpoint & SMPL Regressors** (`vimo_checkpoint.pth.tar`, `smpl_mean_params.npz`, `J_regressor_extra.npy`, `J_regressor_h36m.npy`, `kintree_table.pkl`) | [**Official TRAM Repository (`yufu-wang/tram`)**](https://github.com/yufu-wang/tram) *(run TRAM's [`scripts/download_models.sh`](https://github.com/yufu-wang/tram/blob/main/scripts/download_models.sh) or download from the official TRAM Google Drive / HuggingFace release; `vimo_checkpoint.pth.tar` is 2.6 GB, `sha256: 197c333255dced98f48b67c0c2f6c630a5d1fe246fa9131f95aa4f15fb4080e0`)* | MIT (TRAM code) / Research weights | `assets/vision/vimo_checkpoint.pth.tar` and `assets/vision/smpl/*` |
| **3. Ultralytics YOLO11s Detector** (`yolo11s.pt`) | [**Official Ultralytics Releases**](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) · [GitHub](https://github.com/ultralytics/ultralytics) | AGPL-3.0 *(auto-downloaded on first run if omitted)* | `assets/vision/yolo11s.pt` |
| **4. Unitree G1 Low-Level SDK** (`unitree_sdk2` & `cyclonedds`) | [**Official Unitree SDK2 (`unitreerobotics/unitree_sdk2`)**](https://github.com/unitreerobotics/unitree_sdk2) *(real robot only; built via `python submodule_install.py unitree_cpp`, see [docs/unitree_setup.md](docs/unitree_setup.md))* | BSD-3-Clause (Unitree Robotics) | `packages/unitree_cpp` / `/opt/unitree_robotics` |
| **5. AMO Locomotion Weights** (`amo_jit.pt`, `adapter_jit.pt`, `adapter_norm_stats.pt`) | [**Official OpenTeleVision / AMO**](https://github.com/OpenTeleVision/AMO) *(default standing/walking safety policy between video sessions)* | Official AMO license | `assets/models/g1/amo/` |

### Pre-Assembled Vision & Full Weights Bundle (Google Drive)

Since robot-side control weights (`assets/models/g1/`) are already in this repo, you only need the vision front-end weights (`assets/vision/`) for video/camera streaming. For convenience, we provide a pre-assembled **[`mirrorman_weights` folder on Google Drive](https://drive.google.com/drive/folders/1LOX8coekTp5aWtR1AXDsc8Lav3W6pd5f?usp=drive_link)** (containing `vimo_checkpoint.pth.tar`, `yolo11s.pt`, SMPL joint regressors, a backup copy of `assets/models/`, and `SHA256SUMS`):

1. Download **[`mirrorman_weights` from Google Drive](https://drive.google.com/drive/folders/1LOX8coekTp5aWtR1AXDsc8Lav3W6pd5f?usp=drive_link)**.
2. Link and verify checksums in one command:
   ```bash
   scripts/link_weights.sh /path/to/mirrorman_weights --verify
   ```
3. Obtain **`SMPL_NEUTRAL.pkl`** from the [**Official MPI SMPL Portal**](https://smpl.is.tue.mpg.de) and place it at `mirrorman_weights/assets/vision/smpl/SMPL_NEUTRAL.pkl` (automatically linked into `assets/vision/smpl/` and `third_party/tram/data/smpl/`).

---

## Quick Start

### 1. Deterministic Verification (No GPU or Camera Needed)

```bash
pytest tests/                                                        # Verifies all 3 policies, splits & MuJoCo switch
python scripts/run_pipeline.py -c mirrorman_replay                   # Headless MuJoCo replay of full mirrorman policy
python scripts/run_pipeline.py -c mirrorman_no_imu_fb_replay         # Headless MuJoCo replay of mirrorman_no_imu_fb
python scripts/run_pipeline.py -c mirrorman_no_contact_fine_replay   # Headless MuJoCo replay of mirrorman_no_contact_fine
```

### 2. Real-Time MuJoCo Simulation

```bash
# Terminal 1 (GPU machine): stream a video file or live camera (--camera 0)
python scripts/run_mirrm_vision.py --video /path/to/video.mp4

# Terminal 2: run mainline closed-loop policy (mirrorman) or multi-policy switch (mirrorman_switch)
python scripts/run_pipeline.py -c mirrorman
```

In `mirrorman_switch`: keyboard `1` = AMO standing/walking (default), `2` = full **`mirrorman`**, `3` = **`mirrorman_no_imu_fb`** (w/o IMU feedback), `4` = **`mirrorman_no_contact_fine`** (w/o contact, fine arm & IMU feedback).

### 3. Real Unitree G1 — Wired Deployment

- **Single GPU Laptop (wired to G1 via Ethernet, sharing `127.0.0.1`):**
  ```bash
  MIRRORMAN_NET_IF=<eth_iface> bash scripts/run_mirrm_real_local.sh --show
  ```
- **Two Machines (GPU workstation + robot host with chrony/PTP clock sync):**
  ```bash
  python scripts/run_mirrm_vision.py --camera 0 --host 0.0.0.0 --show
  MIRRORMAN_VISION_HOST=<vision_ip> MIRRORMAN_NET_IF=<eth_iface> python scripts/run_pipeline.py -c mirrorman_switch_real
  ```

### 4. Real Unitree G1 — Wireless / Onboard Deployment (`G1 PC2`)

Runs 50 Hz motion control and onboard `G1ImuNetOdometry` directly on the robot's internal PC (`G1 PC2`, `enP8p1s0`), while the external GPU machine streams compact 1536-d visual latents (+ 25-byte person displacement block) over Wi-Fi or Ethernet with **no clock synchronization required**:

```bash
# 1. Vision machine (GPU laptop / workstation; auto-serves all policies in assets/models/g1/mirrm/):
VIMO_TEMPORAL_TRT=auto bash scripts/run_mirrm_latent_local.sh --show

# 2. Unitree G1 onboard PC (G1 PC2):
python scripts/run_mirrm_onboard.py --latent-host <vision_machine_IP> --latent-margin-ms 30
```

**Unitree Remote Controls** (both wired and wireless):
- **`Select`**: Default AMO locomotion (return here before ending a session)
- **`Start`**: **MirrorMan Full (`mirrorman`)** — full closed-loop imitation with onboard IMU yaw & root feedback
- **`X`**: **MirrorMan w/o IMU Feedback (`mirrorman_no_imu_fb`)** — imitation without onboard IMU root/yaw feedback
- **`Y`**: **MirrorMan w/o Contact, Fine Arm & IMU Feedback (`mirrorman_no_contact_fine`)** — causal imitation with flight refinement only
- **`A`**: Immediate shutdown / damping mode

---

## Extending MirrorMan (New Policies & New Tasks)

- **New MirrorMan Checkpoint:** Place `<name>.{pt,json,_vision.json}` in `assets/models/g1/mirrm/` and register all 6 sim/wired/wireless tasks in two lines via `make_mirrm_policy_cfgs("<name>")` + `register_imitation_task_suite(...)` inside a new `robojudo/config/g1/tasks/<name>_tasks.py` file.
- **New Policy Class or New Task:** Drop `*_policy.py` into `robojudo/policy/` or `*_tasks.py` into `robojudo/config/g1/tasks/`—both are auto-discovered without editing existing files. Full copy-paste examples are in **[docs/extending.md](docs/extending.md)**.
- **Training Code (`train/`):** Coming soon.

---

## Acknowledgments & Licenses

- Built upon a trimmed, modularized adaptation of [RoboJuDo](https://github.com/HansZ8/RoboJuDo) (CC BY 4.0; see `LICENSE` and `NOTICE.md`).
- `third_party/tram/`: VIMO model code from [TRAM](https://github.com/yufu-wang/tram) (MIT).
- `third_party/mujoco_viewer/`: [mujoco-python-viewer](https://github.com/rohanpsingh/mujoco-python-viewer) (BSD-2-Clause).
- Default locomotion safety controller from [AMO](https://github.com/OpenTeleVision/AMO).

## Citation

```bibtex
@article{lu2026mirrorman,
  title   = {{MirrorMan}: Closing the Loop from Monocular Video to Real-Time Humanoid Imitation},
  author  = {Lu, Yi and Xiong, Tianyu and Shen, Qiu and Cao, Xun},
  journal = {arXiv preprint arXiv:2612.34555},
  year    = {2026}
}
```
