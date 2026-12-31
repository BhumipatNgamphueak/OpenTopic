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
| **Trade-off** | The transformers fell less often in MuJoCo but tracked speed slightly worse (0.270 m/s mean error for N10, 0.259 m/s for the baseline) and earned less reward per step. |
| **What did not work** | Survival did not clearly improve from trial to trial, so the evidence for in-context adaptation is weak. |

## Problem

A policy trained with domain randomization must act before it knows which friction, mass or disturbance it is facing. A memoryless policy can only settle on one cautious behavior for all of them. LocoFormer's idea is to let the policy see its own recent past, including earlier falls, so it can work out the dynamics while it runs.

**Question:** if the policy keeps its memory across several trials with the same hidden dynamics, does it survive better outside the training range, and does it improve from trial to trial?

## Scope

- **Included:** one robot (Go2), one task (walking forward on flat ground), one policy per method, two simulators.
- **Not included:** LocoFormer's main claim, which is one policy for many robot bodies. There is no real-robot test, no rough terrain and no comparison with the authors' own code.

## System architecture

**The policy.** The actor and the critic are two separate transformers with the same shape. Only the actor is needed after training.

```mermaid
flowchart LR
    O["Observation, 50 values<br/>body velocity, gravity, command,<br/>joints, last action, trial signals"]
    subgraph AC["Actor"]
        direction LR
        E1["MLP encoder<br/>width 256"] --> X1["Causal transformer<br/>4 layers, 8 heads, ALiBi"] --> H1["MLP head"]
        X1 <--> M1["Key/value cache<br/>last 128 steps per layer"]
    end
    subgraph CR["Critic, training only"]
        direction LR
        E2["MLP encoder"] --> X2["Causal transformer<br/>same shape, own cache"] --> H2["MLP head"]
    end
    O --> E1
    O -->|"without noise"| E2
    H1 --> A["12 joint targets<br/>at 50 Hz"]
    H2 --> V["Value estimate"]
```

**The training loop.** A fall ends a trial, not the episode. The physics and the memory stay the same until the whole episode ends.

```mermaid
flowchart LR
    subgraph EP["One episode, same hidden dynamics"]
        direction LR
        T1["Trial 1"] -->|"fall or time limit:<br/>robot resets,<br/>memory stays"| T2["Trial 2"] --> TN["Trial N"]
    end
    EP -->|"128-step rollouts"| G["Advantages<br/>cut at each trial boundary"]
    G --> P["PPO update<br/>attention recomputed inside<br/>each 128-step segment"]
    P -->|"new weights"| EP
    P -.->|"after 7,200 iterations,<br/>no fine-tuning"| MJ["Tests in Isaac Sim<br/>and MuJoCo"]
```

**How long is the memory?** Each layer attends directly to the last 128 steps, which is 2.6 s at 50 Hz. Information can travel further back through the stacked layers, but not past about 10 s in this design. One trial lasts 15 s, so at the end of a full trial the policy can no longer see the trial before it.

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

**How this differs from the LocoFormer paper**

| | LocoFormer paper | This project |
|---|---|---|
| Robots | Many procedurally generated bodies, tested on 10 unseen robots in simulation and also on real robots | One robot, simulation only |
| Backbone | Transformer-XL. Its memory example uses 6 layers and 128-step segments, up to 896 steps | 4 layers and a rolling 128-step cache per layer |
| Update | Attends to a cached earlier segment, without gradients through it | Recomputes attention inside each 128-step segment, with no earlier segment |
| Trial schedule | Random adaptation time, in two phases from short to long trials | The same idea in CPF, plus two fixed schedules (N3, N10) |

## Experiment setup

| Policy | Memory | Trials per training episode |
|---|---|---|
| MLP baseline (512, 256, 128) | None | One, 20 s long |
| TXL-CPF | Transformer | Random: 5 s trials within up to 45 s, then 15 s trials within up to 135 s |
| TXL-CPF-N3 | Transformer | 3 trials of 15 s |
| TXL-CPF-N10 | Transformer | 10 trials of 15 s |

CPF stands for "continue past fall". All four share the same robot, main reward terms and randomization, and trained for 7,200 PPO iterations (clip 0.2, γ 0.99, λ 0.95, learning rate 1e-4). The transformers also receive two trial signals that the baseline does not: a trial-boundary flag and the progress within the trial.

**Test task:** walk forward at 0.5 m/s on flat ground with random pushes and a constant external force, in 15 s trials, with 100 episodes per condition. The table reports the last trial that each policy was trained for (trial 1 for the baseline, 3 for N3, 10 for CPF and N10).

| Randomized quantity | Training range (1×) | Test range (2×) |
|---|---|---|
| Friction | 0.5 to 1.5 | 0.1 to 2.0 |
| Base mass | ×0.9 to 1.1 | ×0.8 to 1.2 |
| Base inertia | ×0.8 to 1.2 | ×0.6 to 1.4 |
| Center of mass offset | ±0.05 m | ±0.10 m |
| Motor stiffness | ×0.85 to 1.15 | ×0.70 to 1.30 |
| Motor damping | ×0.80 to 1.20 | ×0.60 to 1.40 |
| External force per axis | ±20 N | ±40 N |
| Push, every 5 to 10 s | ±0.5 m/s | ±1.0 m/s |

**Metrics**

- **Survival:** share of trials that reach 15 s without a fall. Target: 80%.
- **Velocity error:** length of the difference between commanded and actual horizontal velocity, averaged over time. My slides call it RMSE. Target: under 0.30 m/s. A robot that stands still scores 0.50 m/s.
- **Reward per step:** the training reward divided by the number of steps.
- **Action smoothness:** squared second difference of the actions, ‖aₜ − 2aₜ₋₁ + aₜ₋₂‖². Lower is smoother.
- **Foot slip:** foot speed at the moment of touchdown.

## Results

### Survival, tracking and reward

Each cell shows 1× / 2× randomization.

| | Survival (%) | Velocity error (m/s) | Reward per step |
|---|---:|---:|---:|
| **Isaac Sim (training simulator)** | | | |
| MLP baseline | 100 / 46 | **0.103** / 0.187 | 2.638 / **1.460** |
| TXL-CPF | 100 / about 46 | 0.106 / **0.186** | **2.653** / 1.028 |
| TXL-CPF-N3 | 100 / **63** | 0.165 / 0.235 | 2.241 / 1.258 |
| TXL-CPF-N10 | 100 / about 52 | 0.161 / 0.261 | 2.402 / 1.043 |
| **MuJoCo (zero-shot transfer)** | | | |
| MLP baseline | 89 / 33 | **0.144** / **0.259** | **2.035** / **0.239** |
| TXL-CPF | 83 / 40 | 0.171 / 0.299 | 1.449 / −0.535 |
| TXL-CPF-N3 | 91 / 41 | 0.168 / 0.268 | 1.859 / −0.232 |
| TXL-CPF-N10 | **96** / **46** | 0.150 / 0.270 | 1.957 / −0.023 |

**What this shows.** Survival alone favors the transformers in MuJoCo, but the other metrics do not. All four policies meet the velocity target, and the baseline tracks slightly better and earns more reward per step. The transformers' reward is pulled down by their failures: at 2× in MuJoCo they fall sooner (after 1.9 to 2.9 s on average, against 3.8 s for the baseline) and earn less reward per step before they do.

### How they walk (MuJoCo, 2×)

| | Baseline | CPF | N3 | N10 |
|---|---:|---:|---:|---:|
| Distance in surviving trials (m, ideal 7.5) | **5.77 ± 0.61** | 4.39 ± 0.45 | 5.39 ± 0.29 | 5.32 ± 0.31 |
| Action smoothness (lower is better) | 1.886 | 1.962 | **1.475** | 1.752 |
| Foot slip (m/s, lower is better) | 2.047 | 1.948 | **1.890** | 1.929 |
| Foot clearance error (lower is better) | 0.0122 | 0.0125 | **0.0109** | 0.0196 |
| Base height variance (m², lower is better) | 0.0036 | 0.0053 | 0.0035 | **0.0028** |
| Joint torque variance (N²m², lower is better) | **21.86** | 24.39 | 24.38 | 24.76 |

N3 has the smoothest actions. The baseline walks furthest and varies its torque least. Many of the other gaps are small next to the 95% intervals in my slides. The survivors also differ between policies, so the distances do not compare the same episodes.

### Does the policy adapt from trial to trial? (MuJoCo, 2×)

| | First trial (no earlier trial to remember) | Trained last trial | Change |
|---|---:|---:|---:|
| TXL-CPF | 38% | 40% | +2 points |
| TXL-CPF-N3 | 50% | 41% | −9 points |
| TXL-CPF-N10 | 50% | 46% | −4 points |

If memory across trials helped, survival would rise. It does not, except for 2 points in CPF. N3 and N10 already beat the baseline's 33% in the first trial, before there is any earlier trial to remember, which suggests a more robust starting policy rather than adaptation. The short memory described above may be one reason that later trials do not help. I did not test that.

### How sure are these numbers?

- At 100 episodes, 46% has a 95% interval of about 37 to 56% and 33% of about 25 to 43%. They overlap (Fisher's exact test, p = 0.08).
- N3 against the baseline in Isaac Sim is 63% against 46% (p = 0.02, not corrected for several comparisons). I treat it as unconfirmed: a survival curve in my slides ends near 55% for the baseline in this condition, while the slide tables say 46%.
- Each method was trained once, so differences between training seeds are not measured.

## What did not work

- No policy reached the 80% survival target at 2× randomization.
- No transformer beat the baseline on velocity error or reward per step in MuJoCo.
- There is no clear evidence of adaptation from trial to trial.

## Status of this repository

The results above come from my final course presentation (May 29, 2026). The repository has the training setups and trained checkpoints for all four policies, and the evaluation scripts for both simulators. The raw result files and training curves of the final runs are not included, so the tables here cannot be recomputed from this repository. Logs in `logs/` come from earlier variants with a longer training run, and their numbers differ.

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

1. M. Liu, D. Pathak, A. Agarwal. [LocoFormer: Generalist Locomotion via Long-context Adaptation](https://proceedings.mlr.press/v305/liu25a.html). CoRL 2025. [arXiv:2509.23745](https://arxiv.org/abs/2509.23745). The method this project follows.
2. Z. Dai, Z. Yang, Y. Yang, J. Carbonell, Q. V. Le, R. Salakhutdinov. [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860). ACL 2019. Memory across segments.
3. O. Press, N. A. Smith, M. Lewis. [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409). ICLR 2022. The position encoding used here (ALiBi).
4. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv 2017. The training algorithm.
5. J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel. [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). arXiv 2017.
6. M. Mittal et al. [Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning](https://arxiv.org/abs/2511.04831). arXiv 2025. The training simulator framework.

**Software:** built on [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) (Apache 2.0), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
