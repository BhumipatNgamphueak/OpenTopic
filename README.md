# LocoFormer on Unitree Go2: Locomotion with Memory Across Trials

A walking policy with a transformer memory. It remembers its earlier attempts, falls included. The aim is to adjust to unfamiliar physics without retraining. This is my own implementation, for one robot, of the main ideas in [LocoFormer (Liu, Pathak and Agarwal, CoRL 2025)](https://proceedings.mlr.press/v305/liu25a.html).

Individual course project (FRA 361, FIBO, KMUTT, January to June 2026). The method is LocoFormer's. The implementation, training and evaluation are mine. Simulation only.

![Go2 in MuJoCo: transformer policy on the left, MLP baseline on the right](docs/go2_mujoco_n10_vs_baseline.gif)

*One example in MuJoCo at 2× speed, with physics randomized twice as widely as in training. The transformer (N10) survived 7 of 10 trials in this episode and the baseline 3 of 10. The robot restarts after each fall. Averages are below.*

**Jump to:** [Problem](#problem) · [Method](#method) · [Results](#results) · [Limits](#limits) · [Run it](#run-it) · [References](#references)

## In short

- **Question:** does a walking policy survive unfamiliar physics better if it remembers its earlier trials?
- **What I built:** the transformer policy, multi-trial training, a PPO version that handles trials, and a transfer test in a second simulator.
- **Main result:** in MuJoCo, with physics randomized twice as widely as in training, the best transformer survived **46%** of episodes and the MLP baseline **33%**.
- **Trade-off:** the baseline followed the speed command slightly better and earned more reward.
- **Not proven:** the survival gap is not conclusive (p = 0.08), and survival did not clearly improve from trial to trial.

## Problem

A policy trained with domain randomization must act before it knows which friction, mass or disturbance it is facing. A memoryless policy can only settle on one cautious behavior for all of them. LocoFormer's idea is to let the policy see its own recent past, including earlier falls, so it can work out the dynamics while it runs.

**Scope:** one robot (Go2) walking forward on flat ground, four trained policies, two simulators. LocoFormer's main claim, one policy for many robot bodies, is not tested here. There is no real-robot test, no rough terrain and no comparison with the authors' own code.

## Method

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

### What I implemented

| Part | Where | What it does |
|---|---|---|
| Transformer actor-critic | [`actor_critic_txl.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/modules/actor_critic_txl.py) | Separate actor and critic transformers with rolling key/value caches, so each control step processes only one new token |
| Multi-trial episodes | [`trials.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/trials.py) | Samples a time budget per episode and resets the robot between trials while the dynamics and the policy's memory stay the same |
| Trial-aware PPO | [`ppo_patches.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/algorithms/ppo_patches.py) | Cuts advantage estimates at trial boundaries but clears the memory only when the whole episode ends |
| Domain randomization | [`velocity_env_cfg.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py) | Friction, inertia, center of mass, pushes, external forces and more, with wider versions for out-of-distribution tests |
| Learning past a fall | [`velocity_env_cfg.py`](unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py) | A fall ends the trial, not the episode, so the policy keeps its memory of the failure |
| Per-trial evaluation | [`eval_ood.py`](unitree_rl_lab/scripts/rsl_rl/eval_ood.py) | Reports survival and tracking for each trial in Isaac Sim, to check whether the policy improves with experience |
| MuJoCo transfer test | [`sim2sim_go2.py`](scripts/sim2sim/sim2sim_go2.py), [`eval_metrics.py`](scripts/sim2sim/eval_metrics.py) | Runs the trained policies in MuJoCo with matching motor limits and randomization, and writes the metrics |

<details>
<summary><b>How this differs from the LocoFormer paper</b></summary>

| | LocoFormer paper | This project |
|---|---|---|
| Robots | Many procedurally generated bodies, tested on 10 unseen robots in simulation and also on real robots | One robot, simulation only |
| Backbone | Transformer-XL. Its memory example uses 6 layers and 128-step segments, up to 896 steps | 4 layers and a rolling 128-step cache per layer |
| Update | Attends to a cached earlier segment, without gradients through it | Recomputes attention inside each 128-step segment, with no earlier segment |
| Trial schedule | Random adaptation time, in two phases from short to long trials | The same idea in CPF, plus two fixed schedules (N3, N10) |

</details>

## Results

I trained four policies in Isaac Sim and tested them in MuJoCo without further training. Three are transformers that differ in how many trials they saw per training episode: a random number (CPF), 3 (N3) or 10 (N10). The baseline is an MLP without memory.

![Survival in MuJoCo for the four policies](docs/survival_mujoco.png)

### Survival is not the whole picture

MuJoCo, physics randomized twice as widely as in training (2×), 100 episodes per policy:

| | MLP baseline | Best transformer (N10) |
|---|---:|---:|
| Survival, higher is better | 33% | **46%** |
| Velocity error, lower is better | **0.259 m/s** | 0.270 m/s |
| Reward per step, higher is better | **0.239** | −0.023 |

N10 falls less often. When the transformers do fail, they fall sooner than the baseline and earn less reward per step before that.

<details>
<summary><b>Full table: four policies, two simulators, 1× and 2×</b></summary>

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

</details>

<details>
<summary><b>How they walk: distance, smoothness, foot slip and torque</b></summary>

MuJoCo, 2× randomization.

| | Baseline | CPF | N3 | N10 |
|---|---:|---:|---:|---:|
| Distance in surviving trials (m, ideal 7.5) | **5.77 ± 0.61** | 4.39 ± 0.45 | 5.39 ± 0.29 | 5.32 ± 0.31 |
| Action smoothness (lower is better) | 1.886 | 1.962 | **1.475** | 1.752 |
| Foot slip (m/s, lower is better) | 2.047 | 1.948 | **1.890** | 1.929 |
| Foot clearance error (lower is better) | 0.0122 | 0.0125 | **0.0109** | 0.0196 |
| Base height variance (m², lower is better) | 0.0036 | 0.0053 | 0.0035 | **0.0028** |
| Joint torque variance (N²m², lower is better) | **21.86** | 24.39 | 24.38 | 24.76 |

N3 has the smoothest actions. The baseline walks furthest and varies its torque least. Many of the other gaps are small next to the 95% intervals in my slides. The survivors also differ between policies, so the distances do not compare the same episodes.

</details>

### Does it improve from trial to trial?

MuJoCo, 2×. Survival in the first trial and in the last trial the policy was trained for:

| | First trial (no earlier trial to remember) | Trained last trial | Change |
|---|---:|---:|---:|
| TXL-CPF | 38% | 40% | +2 points |
| TXL-CPF-N3 | 50% | 41% | −9 points |
| TXL-CPF-N10 | 50% | 46% | −4 points |

**Not clearly.** N3 and N10 already beat the baseline's 33% in the first trial, before there is any earlier trial to remember. That suggests a more robust starting policy rather than adaptation. The short memory may be one reason that later trials do not help. I did not test that.

## Limits

- **Small samples:** 46% has a 95% interval of about 37 to 56% and 33% of about 25 to 43% (100 episodes each, Fisher's exact test, p = 0.08).
- **One training run per method,** so differences between training seeds are not measured.
- **Target missed:** no policy reached my 80% survival target at 2×.
- **One number is unconfirmed:** in Isaac Sim, N3 against the baseline is 63% against 46% (p = 0.02, not corrected for several comparisons), but a survival curve in my slides ends near 55% for the baseline.
- **Not reproducible from this repository alone:** the results come from my final course presentation (May 29, 2026), and the raw result files are not included.
- **Open question:** clearing the memory between trials would show whether memory causes the gain. I did not run that test.

## Experiment details

<details>
<summary><b>The four policies and the training settings</b></summary>

| Policy | Memory | Trials per training episode |
|---|---|---|
| MLP baseline (512, 256, 128) | None | One, 20 s long |
| TXL-CPF | Transformer | Random: 5 s trials within up to 45 s, then 15 s trials within up to 135 s |
| TXL-CPF-N3 | Transformer | 3 trials of 15 s |
| TXL-CPF-N10 | Transformer | 10 trials of 15 s |

CPF stands for "continue past fall". All four share the same robot, main reward terms and randomization, and trained for 7,200 PPO iterations (clip 0.2, γ 0.99, λ 0.95, learning rate 1e-4). The transformers also receive two trial signals that the baseline does not: a trial-boundary flag and the progress within the trial.

**Test task:** walk forward at 0.5 m/s on flat ground with random pushes and a constant external force, in 15 s trials, with 100 episodes per condition. The table reports the last trial that each policy was trained for (trial 1 for the baseline, 3 for N3, 10 for CPF and N10).

</details>

<details>
<summary><b>What was randomized</b></summary>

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

</details>

<details>
<summary><b>How each metric is defined</b></summary>

- **Survival:** share of trials that reach 15 s without a fall. Target: 80%.
- **Velocity error:** length of the difference between commanded and actual horizontal velocity, averaged over time. My slides call it RMSE. Target: under 0.30 m/s. A robot that stands still scores 0.50 m/s.
- **Reward per step:** the training reward divided by the number of steps.
- **Action smoothness:** squared second difference of the actions, ‖aₜ − 2aₜ₋₁ + aₜ₋₂‖². Lower is smoother.
- **Foot slip:** foot speed at the moment of touchdown.

</details>

<details>
<summary><b>What is in this repository</b></summary>

The results above come from my final course presentation (May 29, 2026). The repository has the training setups and trained checkpoints for all four policies, and the evaluation scripts for both simulators. The raw result files and training curves of the final runs are not included, so the tables here cannot be recomputed from this repository. Logs in `logs/` come from earlier variants with a longer training run, and their numbers differ.

Also here, but not part of the results above: a later variant with a privileged critic (PG-TXL, see [`docs/PG_TXL_design.md`](docs/PG_TXL_design.md)) and simulation training code for the Unitree B1.

</details>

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

## References

1. M. Liu, D. Pathak, A. Agarwal. [LocoFormer: Generalist Locomotion via Long-context Adaptation](https://proceedings.mlr.press/v305/liu25a.html). CoRL 2025. [arXiv:2509.23745](https://arxiv.org/abs/2509.23745). The method this project follows.
2. Z. Dai, Z. Yang, Y. Yang, J. Carbonell, Q. V. Le, R. Salakhutdinov. [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860). ACL 2019. Memory across segments.
3. O. Press, N. A. Smith, M. Lewis. [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409). ICLR 2022. The position encoding used here (ALiBi).
4. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv 2017. The training algorithm.
5. J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel. [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). arXiv 2017.
6. M. Mittal et al. [Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning](https://arxiv.org/abs/2511.04831). arXiv 2025. The training simulator framework.

**Software:** built on [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) (Apache 2.0), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
