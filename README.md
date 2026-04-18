# GO2 PPO Walking — Vistec Intern Exam

Train and test the **Unitree GO2** quadruped robot to walk forward at **0.5 m/s** using **PPO** in Isaac Lab.

---

## Requirements

| Dependency | Version |
|------------|---------|
| OS | Ubuntu 20.04 / 22.04 |
| GPU | NVIDIA ≥ 8 GB VRAM |
| Isaac Lab | 2.3.0 |
| Python | 3.10 |
| rsl-rl-lib | 2.3.0 |

Make sure the Isaac Lab conda environment is active:
```bash
conda activate env_isaaclab
```

If `ISAACLAB_PATH` is not set, it defaults to `~/IsaacLab`.  
To override:
```bash
export ISAACLAB_PATH=/path/to/your/IsaacLab
```

---

## Quick Start

### Train from scratch
```bash
cd ~/Vistec_Intern_Exam
./train.sh
```

Checkpoints are saved to `~/IsaacLab/logs/rsl_rl/` every 100 iterations.

Optional flags:
```bash
./train.sh --num_envs 2048          # fewer envs (less VRAM)
./train.sh --max_iterations 500     # short test run
```

### Play / test a policy
```bash
# Use default pre-trained checkpoint (trained_models/mlp.pt)
./play.sh

# Use your own trained checkpoint
./play.sh --checkpoint logs/rsl_rl/<experiment>/model_<iter>.pt
```

---

## Task Configuration

**Task name**: `Unitree-Go2-Velocity`

**Velocity command**: `vx = 0.5 m/s`, `vy = 0.0`, `wz = 0.0` (fixed, forward walking only)

**Observation space** (45-D):
- Base angular velocity (3D)
- Projected gravity (3D)
- Velocity command (3D)
- Joint positions relative to default (12D)
- Joint velocities (12D)
- Last action (12D)

**Action space**: 12 joint position targets (4 legs × 3 joints), 50 Hz control

**PPO config** ([rsl_rl_ppo_cfg.py](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py)):
- `max_iterations`: 50 000
- `num_steps_per_env`: 24
- `num_envs` (train): 4096
- Actor/Critic: `[512, 256, 128]` MLP

---

## Project Structure

```
Vistec_Intern_Exam/
├── train.sh                          # entry point: train
├── play.sh                           # entry point: test/play
├── trained_models/                   # pre-trained checkpoints
│   ├── mlp.pt                        # MLP (default for play)
│   ├── mlp_dr.pt                     # MLP + domain randomization
│   ├── lstm.pt                       # LSTM
│   ├── lstm_dr.pt                    # LSTM + domain randomization
│   ├── implicit.pt                   # Implicit actuator
│   └── Implicit_dr.pt
└── unitree_rl_lab/
    ├── scripts/rsl_rl/
    │   ├── train.py                  # PPO training script
    │   ├── play.py                   # policy playback script
    │   └── cli_args.py
    └── source/unitree_rl_lab/unitree_rl_lab/
        ├── assets/robots/
        │   ├── unitree.py            # GO2 robot config
        │   └── unitree_actuators.py  # actuator models
        ├── utils/
        │   ├── export_deploy_cfg.py
        │   └── parser_cfg.py
        └── tasks/locomotion/
            ├── agents/
            │   └── rsl_rl_ppo_cfg.py # PPO hyperparameters
            ├── mdp/
            │   ├── observations.py
            │   ├── rewards.py
            │   ├── curriculums.py
            │   └── commands/velocity_command.py
            └── robots/go2/
                ├── __init__.py          # task registration
                └── velocity_env_cfg.py  # environment config (0.5 m/s)
```
