# LocoFormer-style In-Context Locomotion on Unitree Go2

My own implementation of the main ideas in [LocoFormer (Liu, Pathak and Agarwal, CoRL 2025)](https://proceedings.mlr.press/v305/liu25a.html) for one robot, the Unitree Go2: a transformer policy that keeps its memory across several trials, so it can adapt to unfamiliar dynamics from its own recent experience, without weight updates.

Individual course project (FRA 361, FIBO, KMUTT, January to June 2026). The method is LocoFormer's. The implementation, training and evaluation here are mine. Simulation only.

![Survival in MuJoCo for the four policies](docs/survival_mujoco.png)

**Main result:** under randomization twice as wide as in training, the best transformer policy (N10) survived 46% of MuJoCo episodes, against 33% for the MLP baseline. The policies were trained in Isaac Sim and transferred zero-shot.

## What I implemented

| Part | Where | What it does |
|---|---|---|
| Transformer actor-critic | [`actor_critic_txl.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/modules/actor_critic_txl.py) | Separate actor and critic transformers with rolling key/value caches, so each control step processes only one new token |
| Multi-trial episodes | [`trials.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/trials.py) | Samples a time budget per episode and resets the robot between trials while the dynamics and the policy's memory stay the same |
| Trial-aware PPO | [`ppo_patches.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/algorithms/ppo_patches.py) | Cuts advantage estimates at trial boundaries but clears the memory only when the whole episode ends |
| Domain randomization | [`velocity_env_cfg.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py) | Friction, inertia, center of mass, pushes, external forces and more, with wider versions for out-of-distribution tests |
| Learning past a fall | [`velocity_env_cfg.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py) | A fall ends the trial, not the episode, so the policy keeps its memory of the failure |
| Per-trial evaluation | [`eval_ood.py`](unitree_rl_lab/scripts/rsl_rl/eval_ood.py) | Reports survival and tracking for each trial in Isaac Sim, to check whether the policy improves with experience |
| MuJoCo transfer test | [`sim2sim_go2.py`](scripts/sim2sim/sim2sim_go2.py), [`eval_metrics.py`](scripts/sim2sim/eval_metrics.py) | Runs the trained policies in MuJoCo with matching motor limits and randomization, and writes the metrics |

**Differences from the original Transformer-XL:** position is encoded with ALiBi biases instead of Transformer-XL's relative encoding, and the PPO update recomputes attention inside each 128-step segment instead of attending to a cached previous segment.

## Experiment

- **Policies:** an MLP baseline and three transformer policies that differ in the trial schedule: random (CPF), 3 fixed trials (N3) and 10 fixed trials (N10).
- **Task:** walk forward at 0.5 m/s on flat ground under external disturbances, in 15 s trials.
- **Conditions:** 2 simulators × 2 randomization widths, 100 episodes in each.

| Survival (%) | Isaac Sim 2× | MuJoCo 1× | MuJoCo 2× |
|---|---:|---:|---:|
| MLP baseline | 46 | 89 | 33 |
| TXL-CPF (random trials) | about 46 | 83 | 40 |
| TXL-CPF-N3 (3 trials) | **63** | 91 | 41 |
| TXL-CPF-N10 (10 trials) | about 52 | **96** | **46** |

## What did not work

- No policy reached the 80% survival target at 2× randomization.
- The MLP baseline was still best on velocity error (0.259 m/s) and reward per step in MuJoCo at 2×.
- Evidence for in-context adaptation is weak. From the first to the last trial, survival rose only for CPF (+2 points) and fell for N3 (−9) and N10 (−4). The transformer policies' advantage came mostly from being more robust from the start.

## Status of this repository

The results above come from my final course presentation (May 29, 2026). The repository has the training setups and trained checkpoints for all four policies, and the evaluation scripts for both simulators. The raw result files of the final runs are not included.

Also here, but not part of the results above: a later variant with a privileged critic (PG-TXL, see [`docs/PG_TXL_design.md`](docs/PG_TXL_design.md)) and simulation training code for the Unitree B1.

## Run it

Needs Ubuntu 20.04 or 22.04, an NVIDIA GPU, Isaac Lab 2.3.0 and the Go2 model files (set `UNITREE_MODEL_DIR`).

```bash
export ISAACLAB_PATH=/path/to/IsaacLab
export UNITREE_MODEL_DIR=/path/to/unitree/models

TASK=Unitree-Go2-Velocity-TXL-CPF-N10 ./train.sh    # best transformer policy
TASK=Unitree-Go2-Velocity-Baseline ./train.sh       # MLP baseline
```

The checkpoints in `trained_models/` are stored with Git LFS, so run `git lfs pull` first.

Evaluate at 2× randomization in Isaac Sim, from this repository's root:

```bash
REPO="$(pwd)"
cd "$ISAACLAB_PATH"
./isaaclab.sh -p "$REPO/unitree_rl_lab/scripts/rsl_rl/eval_ood.py" \
    --task Unitree-Go2-Velocity-TXL-CPF-N10-OOD-2x \
    --checkpoint "$REPO/trained_models/txl_cpf_n10_model_7199.pt" --headless
```

Evaluate at 1× and 2× in MuJoCo, with the Go2 scene from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie):

```bash
python scripts/sim2sim/eval_metrics.py \
    --txl_ckpt trained_models/txl_cpf_n10_model_7199.pt \
    --num_trials 10 --trial_length_s 15 --num_episodes 100 \
    --scene_xml /path/to/mujoco_menagerie/unitree_go2/scene.xml
```

## Credits

- Method: M. Liu, D. Pathak, A. Agarwal, "LocoFormer: Generalist Locomotion via Long-context Adaptation," CoRL 2025.
- Built on Unitree RL Lab (Apache 2.0), [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and RSL-RL.
