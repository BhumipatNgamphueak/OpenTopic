# LocoFormer on Unitree Go2: Locomotion with Memory Across Trials

My own implementation of the main ideas in [LocoFormer (Liu, Pathak and Agarwal, CoRL 2025)](https://proceedings.mlr.press/v305/liu25a.html) for one robot, the Unitree Go2: a transformer policy that keeps its memory across several trials, so it can adapt to unfamiliar dynamics from its own recent experience, without weight updates.

Individual course project (FRA 361, FIBO, KMUTT, January to June 2026). The method is LocoFormer's. The implementation, training and evaluation here are mine. Simulation only.

![Go2 in MuJoCo: transformer policy on the left, MLP baseline on the right](docs/go2_mujoco_n10_vs_baseline.gif)

*MuJoCo, randomization twice as wide as in training, same external force and friction for both robots, played at 2× speed. The robot restarts after each fall or after 15 s. In this episode N10 survived 7 of 10 trials and the baseline 3 of 10. It is one example, and the averages over 100 episodes are below.*

![Survival in MuJoCo for the four policies](docs/survival_mujoco.png)

## At a glance

| | |
|---|---|
| **Question** | If a walking policy remembers its earlier trials, falls included, does it survive better when the physics is unfamiliar? |
| **What I did** | Implemented the transformer policy, multi-trial episodes, trial-aware PPO and a MuJoCo transfer test, then trained four policies. |
| **Main result** | With randomization twice as wide as in training, the best transformer policy (N10) survived 46% of MuJoCo episodes, against 33% for the MLP baseline. Trained in Isaac Sim, transferred zero-shot. |
| **How sure** | Promising, not proven: 100 episodes and one trained policy per method (p = 0.08). |
| **What did not work** | Survival did not clearly improve from trial to trial, so the evidence for in-context adaptation is weak. |

## Problem

A policy trained with domain randomization must act before it knows which friction, mass or disturbance it is facing. A memoryless policy can only settle on one cautious behavior for all of them. LocoFormer's idea is to let the policy see its own recent past, including earlier falls, so it can work out the dynamics while it runs.

**Question:** if the policy keeps its memory across several trials with the same hidden dynamics, does it survive better outside the training range, and does it improve from trial to trial?

## Scope

- **Included:** one robot (Go2), one task (walking forward on flat ground), one policy per method, two simulators.
- **Not included:** LocoFormer's main claim, which is one policy for many robot bodies. There is no real-robot test, no rough terrain and no comparison with the authors' own code.

## How it works

```mermaid
flowchart LR
    subgraph E["One episode, same hidden dynamics"]
        direction LR
        T1["Trial 1"] -->|"fall or time limit:<br/>robot resets"| T2["Trial 2"] --> TN["Trial N"]
    end
    E -->|"one observation<br/>per control step"| X["Transformer actor<br/>4 layers, 8 heads, width 256"]
    X <-->|"kept across trials,<br/>cleared when the episode ends"| M["Memory<br/>key/value cache"]
    X --> A["12 joint targets"]
```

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

## Experiment setup

- **Policies:** an MLP baseline and three transformer policies that differ in the trial schedule: random (CPF), 3 fixed trials (N3) and 10 fixed trials (N10).
- **Task:** walk forward at 0.5 m/s on flat ground under external disturbances, in 15 s trials.
- **Conditions:** 2 simulators × 2 randomization widths, 100 episodes in each.

## Results

| Survival (%) | Isaac Sim 2× | MuJoCo 1× | MuJoCo 2× |
|---|---:|---:|---:|
| MLP baseline | 46 | 89 | 33 |
| TXL-CPF (random trials) | about 46 | 83 | 40 |
| TXL-CPF-N3 (3 trials) | **63** | 91 | 41 |
| TXL-CPF-N10 (10 trials) | about 52 | **96** | **46** |

**How sure are these numbers?** At 100 episodes, 46% has a 95% interval of about 37 to 56% and 33% of about 25 to 43%, so they overlap (Fisher's exact test, p = 0.08). The clearest gap is N3 against the baseline in Isaac Sim (63% against 46%, p = 0.02, not corrected for several comparisons). Each method was trained once, so differences between training seeds are not measured.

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

## Open question

These results cannot separate memory from architecture. Clearing the memory between trials would settle it: if survival does not drop, the gain does not come from adaptation. I did not run that test in this project.

## References

1. M. Liu, D. Pathak, A. Agarwal. [LocoFormer: Generalist Locomotion via Long-context Adaptation](https://proceedings.mlr.press/v305/liu25a.html). CoRL 2025. The method this project follows.
2. Z. Dai et al. [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860). 2019. Memory across segments.
3. O. Press, N. A. Smith, M. Lewis. [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409). 2021. The position encoding used here (ALiBi).
4. J. Schulman et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
5. J. Tobin et al. [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). 2017.

**Software:** built on Unitree RL Lab (Apache 2.0), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), RSL-RL and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
