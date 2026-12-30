# Extending MirrorMan: Adding New Policies & New Tasks

MirrorMan uses a modular, auto-discovering 4-layer architecture so new policies and new tasks can be added **without modifying any existing framework file**:

```text
robojudo/
├── policy/                     # Layer 1: Runtime Policy implementations (*_policy.py auto-discovered)
├── environment/                # Layer 2: MuJoCo sim & Unitree G1 real hardware environments + IMU_NET odometry
├── pipeline/                   # Layer 3: Single-policy & multi-policy 50 Hz control loops
└── config/g1/
    ├── policy/                 # Layer 4a: Unitree G1 policy configs (g1_*_policy_cfg.py auto-discovered)
    └── tasks/                  # Layer 4b: Task & deployment pipelines (*_tasks.py auto-discovered)
```

---

## 1. Adding a New Exported MirrorMan Checkpoint Policy

To add a new exported MirrorMan policy checkpoint (e.g., `mirrorman_new_skill`):

1. **Place (or export directly) the files** in `assets/models/g1/mirrm/`:
   - `mirrorman_new_skill.pt` (TorchScript actor)
   - `mirrorman_new_skill.json` (joint order, PD gains, window offsets, optional `root_feedback`)
   - `mirrorman_new_skill_vision.json` (vision front-end settings)
   - *(Optional)* `mirrorman_new_skill_traj.pt` (if `root_feedback` uses onboard neural IMU odometry)
   - *(Optional)* `mirrorman_new_skill_check.npz` (for deterministic replay verification)

2. **Create a 10-line task file** `robojudo/config/g1/tasks/new_skill_tasks.py`:

   ```python
   from robojudo.config.g1.policy import make_mirrm_policy_cfgs
   from robojudo.config.g1.tasks.builders import register_imitation_task_suite

   # Automatically inspects mirrorman_new_skill.json for root_feedback & traj_net_file
   G1NewSkillPolicyCfg, G1NewSkillLatentPolicyCfg = make_mirrm_policy_cfgs("mirrorman_new_skill")

   # Registers 6 ready-to-run tasks:
   #   mirrorman_new_skill, _headless, _replay, _real, _latent_headless, _onboard
   register_imitation_task_suite("mirrorman_new_skill", G1NewSkillPolicyCfg, G1NewSkillLatentPolicyCfg)
   ```

3. **Run immediately** (auto-discovered by both `run_pipeline.py` and `run_mirrm_latent_server.py --policies auto`):
   ```bash
   python scripts/run_pipeline.py -c mirrorman_new_skill_replay
   python scripts/run_pipeline.py -c mirrorman_new_skill
   ```

To bind it to a Unitree remote button in the multi-policy switch flow, append one `PolicySwitchSlot` to `MAINLINE_SWITCH_SLOTS` in `robojudo/config/g1/tasks/switch_tasks.py`. New MirrorMan checkpoints (and any `*_traj.pt` IMU odometry network) automatically inherit onboard Jetson Orin TensorRT IEEE-FP32 GPU acceleration via `robojudo/tools/trt_runtime.py`.

---

## 2. Adding a Brand-New Custom Policy Class (Non-MirrorMan Architecture)

To integrate an entirely different controller architecture (e.g., an ONNX locomotion, manipulation, or loco-manipulation policy):

1. **Create `robojudo/policy/my_custom_policy.py`** and decorate with `@policy_registry.register` (auto-discovered on startup):

   ```python
   import numpy as np
   from robojudo.policy import Policy, PolicyCfg, policy_registry


   class MyCustomPolicyCfg(PolicyCfg):
       policy_type: str = "MyCustomPolicy"
       robot: str = "g1"
       model_path: str = "assets/models/g1/custom/model.pt"


   @policy_registry.register
   class MyCustomPolicy(Policy):
       def __init__(self, cfg_policy: MyCustomPolicyCfg, device: str = "cpu"):
           super().__init__(cfg_policy=cfg_policy, device=device)
           # Load TorchScript / ONNX weights here

       def get_observation(self, env_data, ctrl_data):
           obs = np.concatenate([env_data.dof_pos, env_data.dof_vel]).astype(np.float32)
           return obs, {}

       def get_action(self, obs: np.ndarray) -> np.ndarray:
           return np.zeros(self.num_dofs, dtype=np.float32)
   ```

2. *(Optional)* Put G1-specific presets in `robojudo/config/g1/policy/g1_my_custom_policy_cfg.py` (auto-discovered), and wrap TorchScript/ONNX inference with `build_or_load_trt_runner(...)` from `robojudo/tools/trt_runtime.py` if you want zero-dependency TensorRT GPU acceleration on `G1 PC2` (Jetson Orin).

---

## 3. Adding a New Task or Multi-Policy Workflow

Drop a new file `robojudo/config/g1/tasks/my_workflow_tasks.py` (any `*_task.py` or `*_tasks.py` file is auto-imported):

```python
from robojudo.config import cfg_registry
from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.config.g1.policy import G1AmoPolicyCfg, G1MirrorManPolicyCfg
from robojudo.config.g1.tasks.builders import make_g1_sim_env
from robojudo.controller.ctrl_cfgs import KeyboardCtrlCfg
from robojudo.pipeline.pipeline_cfgs import RlMultiPolicyPipelineCfg


@cfg_registry.register
class g1_custom_demo(RlMultiPolicyPipelineCfg):
    robot: str = "g1"
    env: G1MujocoEnvCfg = make_g1_sim_env(G1MirrorManPolicyCfg, headless=False)
    ctrl: list[KeyboardCtrlCfg] = [
        KeyboardCtrlCfg(triggers_extra={"1": "[POLICY_SWITCH],0", "2": "[POLICY_SWITCH],1"})
    ]
    policies: list = [
        G1AmoPolicyCfg(),
        G1MirrorManPolicyCfg(start_on_switch=True),
    ]
```

Run it directly with:
```bash
python scripts/run_pipeline.py -c g1_custom_demo
```
