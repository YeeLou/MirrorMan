# MirrorMan: Closing the Loop from Monocular Video to Real-Time Humanoid Imitation

<p align="center">
  <a href="https://yeelou.github.io/MirrorMan-web"><strong>🌐 Project Website &amp; Video Gallery</strong></a> ·
  <a href="https://arxiv.org/abs/2612.34555"><strong>📝 arXiv (2612.34555)</strong></a> ·
  <a href="https://yeelou.github.io/MirrorMan-web/assets/MirrorMan_Paper.pdf"><strong>📄 Paper (PDF)</strong></a> ·
  <a href="docs/extending.md"><strong>🧩 Adding New Policies &amp; Tasks</strong></a> ·
  <a href="docs/unitree_setup.md"><strong>🤖 Unitree G1 &amp; Orin TRT Setup</strong></a> ·
  <a href="train/README.md"><strong>🏋️ Training Code (Coming Soon)</strong></a>
</p>

<p align="center">
  <img src="docs/teaser.png" alt="MirrorMan Teaser" width="100%">
</p>

**MirrorMan** is an end-to-end closed-loop framework for real-time monocular video-driven humanoid imitation on the **Unitree G1 (29-DoF)**. Instead of chaining separate open-loop pose estimation, kinematic retargeting, and tracking stages, MirrorMan maps causal visual motion features directly into the latent motion-token space of a pretrained motion controller and optimizes executed robot motion end-to-end via analytic gradients through a learned differentiable world model—combining asymmetric train-only plantar-pressure contact supervision, fine torso-relative upper-limb refinement, and onboard 50 Hz causal IMU yaw and root-displacement feedback.

This repository provides a modular **sim-to-sim (MuJoCo)** and **sim-to-real (Unitree G1)** deployment framework—supporting **wired** and **wireless / onboard (`G1 PC2` Jetson Orin TensorRT GPU)** execution—bundling **four Stage-III deployment policies** alongside the default **`amo`** standing/walking controller:

| Policy Name | Switch Key (`Sim` / `Remote`) | Role & Feedback Configuration | Whole-Clip MPJPE | 10-min Drift | Foot Sensors |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`mirrorman`** *(default full policy)* | `2` / `Start` | Closed-loop real-time policy with pressure-guided contact, fine upper-limb & flight refinement, **causal-window yaw feedback**, and **50 Hz onboard neural IMU root-displacement feedback** (`mirrorman_traj.pt`) | **29.6 mm** | **0.82 m** *(0.82–0.85 m, 3-seed)* | None |
| **`mirrorman_no_imu_fb`** *(w/o IMU feedback)* | `3` / `X` | Real-time policy with pressure-guided contact, fine upper-limb, and flight refinement, without onboard IMU root-displacement or window-yaw feedback | 29.5 mm | 1.13 m *(1.13–1.85 m, 3-seed)* | None |
| **`mirrorman_no_contact_fine`** *(w/o contact, fine arm & IMU)* | `4` / `Y` | Real-time causal policy with flight-adaptive jump refinement only, without pressure-guided contact, fine upper-limb refinement, or onboard IMU feedback | 31.4 mm | 1.93 m | None |
| **`mirrorman_mimicnow`** *(from-scratch MimicNow)* | `5` / `B` | Sagittal-equivariant closed-loop real-time policy trained from scratch with **4-sole-point FK contact-gated 50 Hz neural IMU trajectory feedback** (`mirrorman_mimicnow_traj.pt`) and **causal-window yaw feedback** | 35.5 mm | **0.50 m** | None |

---

## System & Code Architecture

```text
RGB Camera (30 fps) ──► Vision Machine (CUDA GPU, FP16 TensorRT) ── TCP / Wi-Fi ──► Robot Side (G1 PC2 Jetson Orin TRT GPU / CPU, 50 Hz)
                        YOLO11s person detector                                      MirrorMan Policy (IEEE-FP32 TensorRT / TorchScript)
                        Causal VIMO (ViT-H + 16-frame temporal window)               + 50 Hz Onboard IMU Root Net (IEEE-FP32 TensorRT)
                        -> 1556-d features (wired) or 1536-d latents (wireless)      + Proprioception & Heading -> Joint PD Targets
```

The codebase is organized into decoupled, auto-discovering layers so adding new policies or new tasks requires **zero edits to core framework files** (see **[docs/extending.md](docs/extending.md)**):

```text
MirrorMan/
├── assets/
│   ├── robots/g1/                 # Unitree G1 29-DoF MJCF / STL meshes
│   ├── models/g1/                 # Bundled policies: mirrm/{mirrorman, mirrorman_no_imu_fb, mirrorman_no_contact_fine, mirrorman_mimicnow}, amo/
│   └── vision/                    # Linked vision backbone weights: vimo_checkpoint.pth.tar, yolo11s.pt, smpl/
├── robojudo/
│   ├── policy/                    # Policy implementations (*_policy.py auto-registered)
│   │   ├── mirrm_policy.py        # Wired MirrorMan policy (TorchScript / TensorRT FP32)
│   │   ├── mirrm_latent_policy.py # Wireless / remote-latent split policy (robot side, TorchScript / TensorRT FP32)
│   │   ├── mirrm_root.py          # Start-aligned closed-loop root-displacement & causal-window yaw feedback
│   │   └── amo_policy.py          # Default standing/walking safety policy (TorchScript / TensorRT FP32)
│   ├── environment/               # MuJoCo sim & UnitreeCppEnv / UnitreeEnv hardware interfaces
│   ├── tools/
│   │   ├── imu_net_odometry.py    # 50 Hz causal neural IMU trajectory estimator (multi-model hot-switch across policies)
│   │   └── trt_runtime.py         # Zero-dependency C++17 / Python TensorRT IEEE-FP32 GPU runtime (Jetson Orin & x86_64)
│   ├── pipeline/                  # 50 Hz single-policy & multi-policy execution loops
│   └── config/g1/
│       ├── policy/                # Policy configs & make_mirrm_policy_cfgs() factory (auto-discovered)
│       └── tasks/                 # Modular task suites (*_tasks.py auto-discovered)
│           ├── builders.py        # register_imitation_task_suite() & sim/real env builders
│           ├── imitation_tasks.py # Single-policy task suites (mirrorman, _no_imu_fb, _no_contact_fine, _mimicnow)
│           └── switch_tasks.py    # Declarative 5-slot multi-policy switching tasks (mirrorman_switch_*)
├── scripts/
│   ├── run_pipeline.py            # Unified task runner: python scripts/run_pipeline.py -c <task> [--device cuda]
│   ├── run_mirrm_vision.py        # 30 fps GPU vision server (YOLO11s + causal VIMO + FP16 TensorRT)
│   ├── run_mirrm_latent_server.py # Auto-discovering wireless visual-latent GPU server (port 29720)
│   ├── run_mirrm_real_local.sh    # Single-laptop wired real-G1 launcher
│   ├── run_mirrm_latent_local.sh  # Wireless vision + latent server launcher (GPU machine)
│   ├── run_mirrm_onboard.py       # Wireless robot-PC launcher (runs on Unitree G1 PC2)
│   ├── export_yolo_trt.py         # Optional YOLO11s FP16 TensorRT engine exporter
│   └── link_weights.sh            # One-step linker & SHA-256 verifier for mirrorman_weights
├── docs/
│   ├── extending.md               # Templates for adding new policies & new tasks
│   └── unitree_setup.md           # Unitree G1 C++ SDK, network & Jetson Orin TensorRT GPU setup
└── train/                         # Training code (coming soon)
```

---

## Installation

```bash
git clone https://github.com/YeeLou/MirrorMan.git && cd MirrorMan
conda create -n mirrorman python=3.11 -y && conda activate mirrorman
pip install -e .                          # Robot-side control & MuJoCo simulation
pip install -e third_party/mujoco_viewer  # MuJoCo interactive viewer (workstation / sim only)
pip install -r requirements-vision.txt    # Vision machine only (ultralytics, einops, timm, yacs, smplx, opencv)
```

---

## Official Models, Third-Party Files & Weight Setup

All **robot-side motion-control and onboard 50 Hz IMU odometry weights** (`mirrorman.pt`, `mirrorman_traj.pt`, `mirrorman_no_imu_fb.pt`, `mirrorman_no_contact_fine.pt`, `mirrorman_mimicnow.pt`, `mirrorman_mimicnow_traj.pt`, `bp_brplus_g1_head.pt`, and `amo/*`) are **already bundled in this repository** under `assets/models/g1/`—deterministic simulation replay (`*_replay`) works immediately after `git clone` with no extra downloads.

For live camera or video streaming (`scripts/run_mirrm_vision.py`), several **large third-party vision models, body parameter files, and hardware SDKs** exceed GitHub file limits or cannot be redistributed under their licenses:

| Required Model / Component | Official Source & Download Link | License / Note | Target Path in Repo |
| :--- | :--- | :--- | :--- |
| **1. SMPL Neutral Body Model** (`SMPL_NEUTRAL.pkl`) | [**Official MPI SMPL Portal**](https://smpl.is.tue.mpg.de) *(register & download SMPL v1.0.0 / v1.1.0 for Python, rename neutral `.pkl` to `SMPL_NEUTRAL.pkl`)* | SMPL Non-Commercial Research License *(redistribution prohibited)* | `assets/vision/smpl/SMPL_NEUTRAL.pkl` *(linked to `third_party/tram/data/smpl/`)* |
| **2. TRAM / VIMO Checkpoint & SMPL Regressors** (`vimo_checkpoint.pth.tar`, `smpl_mean_params.npz`, `J_regressor_extra.npy`, `J_regressor_h36m.npy`, `kintree_table.pkl`) | [**Official TRAM Repository (`yufu-wang/tram`)**](https://github.com/yufu-wang/tram) *(run TRAM's [`scripts/download_models.sh`](https://github.com/yufu-wang/tram/blob/main/scripts/download_models.sh) or download from the official TRAM release; `vimo_checkpoint.pth.tar` is 2.6 GB, `sha256: 197c333255dced98f48b67c0c2f6c630a5d1fe246fa9131f95aa4f15fb4080e0`)* | MIT (TRAM code) / Research weights | `assets/vision/vimo_checkpoint.pth.tar` and `assets/vision/smpl/*` |
| **3. Ultralytics YOLO11s Detector** (`yolo11s.pt`) | [**Official Ultralytics Releases**](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) · [GitHub](https://github.com/ultralytics/ultralytics) | AGPL-3.0 *(auto-downloaded on first run if omitted)* | `assets/vision/yolo11s.pt` |
| **4. Unitree G1 Low-Level SDK** (`unitree_sdk2` & `cyclonedds`) | [**Official Unitree SDK2 (`unitreerobotics/unitree_sdk2`)**](https://github.com/unitreerobotics/unitree_sdk2) *(real robot only; built via `python submodule_install.py unitree_cpp`, see [docs/unitree_setup.md](docs/unitree_setup.md))* | BSD-3-Clause (Unitree Robotics) | `packages/unitree_cpp` / `/opt/unitree_robotics` |
| **5. AMO Locomotion Weights** (`amo_jit.pt`, `adapter_jit.pt`, `adapter_norm_stats.pt`) | [**Official OpenTeleVision / AMO**](https://github.com/OpenTeleVision/AMO) *(default standing/walking safety policy between video sessions)* | Official AMO license | `assets/models/g1/amo/` |

### Pre-Assembled Vision & Full Weights Bundle (Google Drive)

We provide a pre-assembled **[`mirrorman_weights` folder on Google Drive](https://drive.google.com/drive/folders/1LOX8coekTp5aWtR1AXDsc8Lav3W6pd5f?usp=drive_link)** containing the vision front-end weights (`vimo_checkpoint.pth.tar`, `yolo11s.pt`, SMPL joint regressors), a synchronized copy of all four deployment policies + `amo` (`assets/models/g1/`), the Stage-I base checkpoint (`train/base/last.pt`), and `SHA256SUMS` (30 files):

1. Download **[`mirrorman_weights` from Google Drive](https://drive.google.com/drive/folders/1LOX8coekTp5aWtR1AXDsc8Lav3W6pd5f?usp=drive_link)**.
2. Link and verify all SHA-256 checksums in one command:
   ```bash
   scripts/link_weights.sh /path/to/mirrorman_weights --verify
   ```
3. Obtain **`SMPL_NEUTRAL.pkl`** from the [**Official MPI SMPL Portal**](https://smpl.is.tue.mpg.de) and place it at `mirrorman_weights/assets/vision/smpl/SMPL_NEUTRAL.pkl` (automatically linked into `assets/vision/smpl/` and `third_party/tram/data/smpl/`).

---

## Quick Start

### 1. Deterministic Verification (No GPU or Camera Needed)

```bash
pytest tests/                                                        # Verifies all 4 policies, latent splits, IMU hot-switch & MuJoCo switch
python scripts/run_pipeline.py -c mirrorman_replay                   # Headless MuJoCo replay of full mirrorman policy
python scripts/run_pipeline.py -c mirrorman_no_imu_fb_replay         # Headless MuJoCo replay of mirrorman_no_imu_fb
python scripts/run_pipeline.py -c mirrorman_no_contact_fine_replay   # Headless MuJoCo replay of mirrorman_no_contact_fine
python scripts/run_pipeline.py -c mirrorman_mimicnow_replay          # Headless MuJoCo replay of mirrorman_mimicnow
```

Every registered policy `<name>` (`mirrorman`, `mirrorman_no_imu_fb`, `mirrorman_no_contact_fine`, `mirrorman_mimicnow`) automatically exposes 6 single-policy tasks: `<name>` (interactive MuJoCo), `<name>_headless`, `<name>_replay`, `<name>_real`, `<name>_latent_headless`, and `<name>_onboard`.

### 2. Real-Time MuJoCo Simulation

```bash
# Terminal 1 (GPU machine): stream a video file or live camera (--camera 0)
python scripts/run_mirrm_vision.py --video /path/to/video.mp4

# Terminal 2: run multi-policy switch (mirrorman_switch) or any single policy (e.g. mirrorman, mirrorman_mimicnow)
python scripts/run_pipeline.py -c mirrorman_switch
```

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

Runs 50 Hz motion control and onboard `G1ImuNetOdometry` directly on the robot's internal PC (`G1 PC2`, `enP8p1s0`) with automatic Jetson Orin TensorRT GPU acceleration, while the external GPU machine streams compact 1536-d visual latents (+ 25-byte person yaw/displacement packet) over Wi-Fi or Ethernet with **no clock synchronization required**:

```bash
# 1. Vision machine (GPU laptop / workstation; auto-serves all policies in assets/models/g1/mirrm/):
VIMO_TEMPORAL_TRT=auto bash scripts/run_mirrm_latent_local.sh --show

# 2. Unitree G1 onboard PC (G1 PC2):
python scripts/run_mirrm_onboard.py --latent-host <vision_machine_IP> --latent-margin-ms 30
```

### Multi-Policy Controls (`mirrorman_switch`, `mirrorman_switch_real*`, `mirrorman_switch_onboard`)

| Slot | MuJoCo Key | Unitree Remote | Active Policy | Onboard 50 Hz IMU Net | Role |
| :---: | :---: | :---: | :--- | :--- | :--- |
| `0` | `1` | `Select` | `amo` | — | Default standing & joystick walking safety controller *(return here before ending a session)* |
| `1` | `2` | `Start` | `mirrorman` | `mirrorman_traj.pt` | **MirrorMan Full** — closed-loop imitation with onboard IMU yaw & root feedback |
| `2` | `3` | `X` | `mirrorman_no_imu_fb` | — | **MirrorMan w/o IMU Feedback** — contact, fine arm & flight policy without IMU root/yaw feedback |
| `3` | `4` | `Y` | `mirrorman_no_contact_fine` | — | **MirrorMan w/o Contact, Fine Arm & IMU** — causal policy with flight refinement only |
| `4` | `5` | `B` | `mirrorman_mimicnow` | `mirrorman_mimicnow_traj.pt` | **MirrorMan-MimicNow** — from-scratch sagittal-equivariant policy with 4-sole-point FK contact IMU & yaw feedback |
| — | — | `A` | Shutdown / Damping | — | Immediate soft damping stop *(real robot)* |

---

## GPU & TensorRT Acceleration

MirrorMan accelerates both the **30 fps vision front-end** and the **50 Hz robot control & neural IMU odometry loop** on GPU via TensorRT:

### 1. Vision Front-End (`x86_64` CUDA GPU)

- **VIMO ViT-H Backbone (`--vimo-trt auto`, enabled by default):** When `tensorrt` is installed (`requirements-vision.txt`), `scripts/run_mirrm_vision.py` automatically compiles and caches an FP16 TensorRT engine for VIMO's ViT-H backbone on first launch (falling back seamlessly to PyTorch FP16 if TensorRT is absent).
- **VIMO 16-Frame Temporal Window (`--vimo-temporal-trt` / `VIMO_TEMPORAL_TRT`):** Uses a PyTorch CUDA Graph by default (`none` in `run_mirrm_latent_local.sh`, `auto` in `run_mirrm_real_local.sh`). On laptop or mid-range GPUs, set `VIMO_TEMPORAL_TRT=auto` (requires `onnx`, `onnxruntime`, `onnxconverter-common`) to compile the temporal transformer into an FP16 TensorRT engine.
- **YOLO11s Detector (`YOLO_TRT`):** Optionally export an FP16 TensorRT engine via `python scripts/export_yolo_trt.py` and pass `YOLO_TRT=assets/vision/yolo11s.engine` (or `--yolo assets/vision/yolo11s.engine`).
- **Wireless Latent Server (`scripts/run_mirrm_latent_server.py`):** Runs `ActorSplit.encode` for all discovered `assets/models/g1/mirrm/*.pt` policies on CUDA GPU (`--device cuda` by default when CUDA is available).

### 2. Robot Control & Onboard IMU Odometry (`G1 PC2` Jetson Orin NX & `x86_64` CUDA)

On Unitree G1's internal computer (`G1 PC2`, Jetson Orin NX 16 GB, JetPack 6 / L4T R36.x), Python 3.11 Conda environments typically carry CPU-only `aarch64` PyTorch wheels (`torch.cuda.is_available() == False`), while running closed-loop policies (`mirrorman_mimicnow` + 50 Hz `G1ImuNetOdometry` + 29-DoF FK) purely on ARM CPU can exceed the `20.0 ms` (50 Hz) real-time budget (`~25.6 ms/step`).

`robojudo/tools/trt_runtime.py` eliminates onboard CPU bottlenecks automatically with **zero extra Python dependencies**:

- **Dual-Backend TensorRT Runtime:**
  1. **Zero-Dependency Native C++17 Bridge (`G1 PC2` / `aarch64`):** Auto-compiles `libtrt_runner.so` once via `g++` against JetPack's pre-installed `/usr/local/cuda` + `libnvinfer` / `libnvonnxparser` and loads it via `ctypes`—accelerating `AMOPolicy`, `MirrmPolicy`, `MirrmLatentPolicy`, and multi-model `G1ImuNetOdometry` (`mirrorman_traj.pt` & `mirrorman_mimicnow_traj.pt`) on the Jetson Orin GPU even with CPU-only Conda PyTorch.
  2. **Python `tensorrt` + `torch.cuda` Fallback (`x86_64`):** Automatically used on `x86_64` Conda hosts when `--device cuda` or `MIRRORMAN_TRT=1` is enabled without system TensorRT C++ headers.
- **Strict IEEE-FP32 Precision (`TF32` off, `FP16` off):** All robot-side control and IMU odometry engines execute in strict IEEE-FP32 (`< 1e-5` max action difference vs PyTorch FP32) and cache compiled `.engine` plans by weight SHA-256 + device tag under `~/.cache/rgb2sm/` (~30–60 s one-time build; `< 1 s` on all subsequent launches).
- **Recommended Jetson Orin Real-Time Clock Lock (before runs on `G1 PC2`):**
  ```bash
  sudo nvpmodel -m 0 && sudo jetson_clocks
  python -c "from robojudo.tools.trt_runtime import should_use_trt, trt_device_tag; print(should_use_trt(), trt_device_tag())"
  # Expected on G1 PC2: True trt100300_Orin
  ```
- **Verified 50 Hz (`20.0 ms` budget) Onboard Latency on `G1 PC2` (`trt100300_Orin`, `MAXN`):** **`5.3–5.7 ms`** mean full control step (`P99 <= 8.2 ms`, **`0` wireless frame drops** across `amo`, `mirrorman`, `mirrorman_no_imu_fb`, `mirrorman_no_contact_fine`, and `mirrorman_mimicnow`).

| Variable / CLI Flag | Default | Description |
| :--- | :--- | :--- |
| `MIRRORMAN_TRT` | `auto` | `auto`: enabled automatically on `aarch64` (`G1 PC2`) or when `--device cuda` is passed; `1`: force TensorRT GPU on `x86_64`; `0` / `off` / `cpu`: force pure CPU PyTorch |
| `MIRRORMAN_CACHE` | `~/.cache/rgb2sm` | Cache directory for compiled `libtrt_runner.so` and `<name>_<sha16>_<device>_fp32_ieee.engine` plans |
| `--device cuda` | `cpu` | CLI flag on `scripts/run_pipeline.py` and `scripts/run_mirrm_onboard.py` to run on GPU / TensorRT on `x86_64` hosts |

---

## Extending MirrorMan (New Policies & New Tasks)

- **New MirrorMan Checkpoint:** Place `<name>.{pt,json,_vision.json}` (plus optional `<name>_traj.pt` and `<name>_check.npz`) in `assets/models/g1/mirrm/` and register all 6 sim/wired/wireless tasks in two lines via `make_mirrm_policy_cfgs("<name>")` + `register_imitation_task_suite(...)` inside a new `robojudo/config/g1/tasks/<name>_tasks.py` file. Any new MirrorMan policy and `*_traj.pt` IMU network automatically inherits TensorRT IEEE-FP32 GPU acceleration and `G1ImuNetOdometry` hot-switching.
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
  title={MirrorMan: Closing the Loop from Monocular Video to Real-Time Humanoid Imitation},
  author={Lu, Yi and Xiong, Tianyu and Shen, Qiu and Cao, Xun},
  journal={arXiv preprint arXiv:2612.34555},
  year={2026}
}
```
