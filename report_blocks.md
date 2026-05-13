# OpenTopic Sim2Sim — Drop-In Report Blocks

> Source-of-truth artifact for Microsoft Word paste. Each block is labelled (A–G) per the v2 companion prompt.
> Numerical values are sourced from `logs/results.csv` and the per-cell JSON reports in `logs/{isaac,mujoco}/{main_tasks,ood_velocity}/`.  All `<FILL: ...>` placeholders for numeric cells have been populated from the completed 4-policy × 7-velocity × 2-DR sweep; the only remaining `<FILL: ...>` markers are in figure-generation placeholders (Fig. 1 system overview, hand-drawn) and meta references in the appendix.

---

## §1 — Introduction

### Block C1 — System overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       Sim2Sim transfer pipeline                             │
└─────────────────────────────────────────────────────────────────────────────┘
┌────────────────────┐    ┌────────────────────┐    ┌─────────────────────┐
│  Isaac Lab         │    │  PPO + trial-aware │    │  MuJoCo evaluator   │
│  (training env,    │───▶│  GAE patches       │───▶│  (sim2sim target,   │
│   4 096 envs,      │    │  (rsl_rl 2.3.0,    │    │   dr_scale ∈ {1,2}) │
│   50 Hz, 50-D obs) │    │   ppo_patches.py)  │    └─────────────────────┘
└────────────────────┘    └────────────────────┘             ▲
            │                       │                        │
            ▼                       ▼                        │
┌────────────────────┐  ┌─────────────────────┐              │
│  Domain Random.    │  │  Policy (one of):   │              │
│  (1× training      │  │   • MLP baseline    │──────────────┘
│   ranges in Isaac, │  │   • TXL-P1   (P-1)  │   joint perm
│   1× and 2× in     │  │   • TXL-P12  (P-1+2)│  [0,3,6,9,1,4,
│   MuJoCo eval)     │  │   • TXL-Random      │   7,10,2,5,8,11]
└────────────────────┘  └─────────────────────┘
                                  │
                                  ▼
                      ┌──────────────────────────────┐
                      │  Per-cell JSON + aggregator  │
                      │   logs/{isaac,mujoco}/.../   │
                      │   logs/aggregate_results.py  │
                      │   →  logs/results.csv        │
                      │   →  logs/results.json       │
                      │      (with raw per-episode   │
                      │       arrays for downstream  │
                      │       statistical analysis)  │
                      └──────────────────────────────┘
```

Fig. 1.  System overview of the OpenTopic Sim2Sim pipeline. Four policies (Multilayer Perceptron baseline; Transformer-XL with Phase-1-only LocoFormer training, TXL-P1; Transformer-XL with the full two-phase LocoFormer training, TXL-P12; and Transformer-XL with randomized per-episode trial schedule, TXL-Random) are trained in Isaac Lab under nominal (1×) Domain Randomization (DR) ranges and subsequently evaluated in both simulators under both nominal and amplified (2×) DR through the sim2sim entry-point [scripts/sim2sim/sim2sim_go2.py:1159]. A static Isaac→MuJoCo joint-name permutation is verified at runtime prior to deployment. The full evaluation matrix is 4 policies × 7 velocity commands × 2 DR scales = 56 cells per simulator.

**Word recipe:** *Paste as Unformatted Text → select → Consolas 9 pt → paragraph spacing 0, line spacing 1.0 → optional 0.5 pt outside border. Apply Word's Caption style to the `Fig. 1.` line below the diagram.*

### Block F1 — Project context (cited sentences for §1.1)

```
The OpenTopic study evaluates sim-to-sim transfer of a quadruped-locomotion
policy trained on the Unitree Go2 in Isaac Lab 2.3.0 and deployed in MuJoCo
under matched and amplified Domain Randomization ranges
(README.md; unitree_rl_lab/source/.../velocity_env_cfg.py:155–169).
```

```
Four policies are compared: (i) a Multilayer Perceptron (MLP) baseline with
hidden layers [512, 256, 128] and Exponential Linear Unit activation; (ii)
TXL-P1 — a Transformer-XL (TXL) actor–critic with model dimension d = 256,
four layers, eight attention heads, segment length 128, trained on the
LocoFormer Phase-1 trial schedule only (τ = 5 s, U_max = 45 s, no Phase-2
transition); (iii) TXL-P12 — same TXL architecture trained on the full
two-phase LocoFormer curriculum (Phase 1 then Phase 2, τ = 5 s → 15 s,
U_max = 45 s → 135 s); and (iv) TXL-Random — same TXL architecture with τ
and U_max drawn independently per episode (no phase transition)
(unitree_rl_lab/.../agents/rsl_rl_ppo_cfg.py:19–24, 51–69;
.../mdp/trials.py:55–132).
```

```
Each policy is evaluated over n = 30 episodes per condition under a 2 × 2
framing of task × test distribution: in-distribution tasks (orig, optA,
optB) versus out-of-distribution tasks (vx15, vxm15, wz15, vy10), crossed
with in-distribution physics (1× DR) versus amplified physics (2× DR).
The complete matrix spans 7 velocity commands × 2 DR scales × 4 policies
= 56 cells per simulator (Isaac Lab and MuJoCo) for a total of 112 cells
(logs/isaac/main_tasks/; logs/mujoco/main_tasks/; logs/{isaac,mujoco}/ood_velocity/;
logs/results.{csv,json} aggregates the matrix).
```

### Block F2 — Contributions (declarative, sourced)

```
This report contributes (i) a reproducible sim2sim evaluation harness for the
Unitree Go2 spanning Isaac Lab and MuJoCo with a unified data-aggregation
pipeline (scripts/sim2sim/sim2sim_go2.py:835–876; logs/aggregate_results.py);
(ii) an in-context-adaptive Transformer-XL policy with persistent Key-Value
(KV) cache across trials and trial-aware Generalized Advantage Estimation
(GAE) cuts (unitree_rl_lab/.../agents/rsl_rl_ppo_cfg.py:42–106;
unitree_rl_lab/.../algorithms/ppo_patches.py);
(iii) a Phase-1-only vs. Phase-1+2 curriculum ablation (TXL-P1 vs. TXL-P12)
isolating the impact of the LocoFormer two-phase trial-length schedule,
plus a TXL-Random control trained with stochastic per-episode trial schedules;
(iv) a 2 × 2 deployment-distance analysis (in-distribution task / OOD task
× in-distribution physics / OOD physics) covering 4 policies × 7 velocity
commands × 2 DR scales = 56 evaluation cells per simulator;
and (v) raw per-episode arrays for every metric, preserved in
logs/results.json to support downstream statistical tests (bootstrap
confidence intervals, paired t-tests) without re-running.
```

---

## §2 — Background and Related Work

### Block F3 — Background (cited sentences for §2)

```
Domain Randomization mitigates the simulation-to-reality gap by exposing the
policy to a distribution of dynamics parameters at training time, so that the
deployment system is interpreted by the policy as a draw from the same
distribution [Tobin et al., 2017; Peng et al., 2018].
The DR ranges adopted here cover ground friction in [0.5, 1.5], base mass
±10 %, inertia ±20 %, centre-of-mass offset ±0.05 m per axis, actuator
stiffness ±15 % and damping ±20 %, an external base force of ±20 N, and a
push velocity of ±0.5 m/s
(unitree_rl_lab/.../velocity_env_cfg.py:182–296).
```

```
Transformer-XL [Dai et al., 2019] extends the standard Transformer with a
segment-level recurrence mechanism in which the Key/Value tensors of one
segment are cached and re-used as memory for the next, enabling effective
context lengths beyond the model's segment size at evaluation time without
re-computation
(unitree_rl_lab/.../agents/rsl_rl_ppo_cfg.py:62–69).
The Attention with Linear Biases (ALiBi) scheme [Press et al., 2022]
replaces additive sinusoidal positional encodings with a per-head linear
penalty on the attention logits, yielding length-extrapolation behaviour
that is well-suited to the variable trial schedules used here.
```

```
Proximal Policy Optimization (PPO) [Schulman et al., 2017] is employed as
the on-policy update rule with the clipping objective and Generalized
Advantage Estimation (GAE) [Schulman et al., 2016] for advantage
computation; standard hyperparameters are γ = 0.99, λ = 0.95, clipping
coefficient 0.2, and entropy coefficient 0.02
(unitree_rl_lab/.../agents/rsl_rl_ppo_cfg.py:25–38).
```

> **Note:** the bracketed citations [Tobin et al., 2017], [Dai et al., 2019], etc., are placeholders for the user's IEEE bibliography. Replace with the user's `[N]` numbering at writing time.

---

## §3 — Requirements and Specifications

### Block A1 — TABLE I  Performance requirements (R1–R5)

**Caption (above table, IEEE style):**
```
TABLE I
PERFORMANCE REQUIREMENTS DEFINED FOR THE OPENTOPIC SIM2SIM EVALUATION
```

**View 1 — Markdown:**
```markdown
| ID | Requirement                                       | Symbol      | Threshold       | Origin                                                |
|----|---------------------------------------------------|-------------|-----------------|-------------------------------------------------------|
| R1 | Velocity-tracking root-mean-square error          | RMSE_vx     | < 0.30 m/s      | Task spec; verified in MuJoCo (logs/.../*.txt:33)     |
| R2 | Survival rate over a window of T = 10 s           | S(T)        | ≥ 80 %          | Task spec (logs/.../*.txt:27, 32)                     |
| R3 | Transfer retention                                | G(π)        | ≥ 60 %          | Sim2sim brief (Eq. 1)                                 |
| R4 | Out-of-distribution gap                           | Δ_OOD       | ≥ 70 %          | Sim2sim brief (Eq. 2)                                 |
| R5 | Combined sim2sim + OOD gap                        | Δ_comb      | ≥ 40 %          | Sim2sim brief (Eq. 3)                                 |
```

**View 2 — TSV (Word paste → Convert Text to Table):**
```
ID	Requirement	Symbol	Threshold	Origin
R1	Velocity-tracking root-mean-square error	RMSE_vx	< 0.30 m/s	Task spec; verified in MuJoCo (logs/.../*.txt:33)
R2	Survival rate over a window of T = 10 s	S(T)	≥ 80 %	Task spec (logs/.../*.txt:27, 32)
R3	Transfer retention	G(π)	≥ 60 %	Sim2sim brief (Eq. 1)
R4	Out-of-distribution gap	Δ_OOD	≥ 70 %	Sim2sim brief (Eq. 2)
R5	Combined sim2sim + OOD gap	Δ_comb	≥ 40 %	Sim2sim brief (Eq. 3)
```

**Word recipe:** *Copy View 2 → Word → Paste Special > Unformatted Text → Insert > Table > Convert Text to Table > Tabs as separator. Apply Table Grid style. Insert caption above using References > Insert Caption.*

### Block B1 — Equation (1)  Transfer retention G(π)

**LaTeX:**
```latex
G(\pi)\;=\;\frac{R_{\mathrm{MuJoCo}}^{(1\times)}(\pi)}{R_{\mathrm{Isaac}}^{(1\times)}(\pi)}\times 100\,\%
```

**Unicode plaintext:**
```
G(π) = R_MuJoCo^(1×)(π) / R_Isaac^(1×)(π) × 100 %
```

**Equation number:** `(1)`

**Symbol legend:**
```
where
    π                policy under evaluation,
    R_sim^(cond)(π)  cumulative episode reward of π in simulator sim under
                     condition cond, computed as the mean over n = 30 episodes,
    1×               nominal-range Domain Randomization (training distribution),
    G(π)             transfer retention, expressed as a percentage; the
                     requirement R3 demands G(π) ≥ 60 %.
```

### Block B2 — Equation (2)  Out-of-distribution gap

**LaTeX:**
```latex
\Delta_{\mathrm{OOD}}(\pi)\;=\;\frac{R_{\mathrm{Isaac}}^{(2\times)}(\pi)}{R_{\mathrm{Isaac}}^{(1\times)}(\pi)}\times 100\,\%
```

**Unicode plaintext:**
```
Δ_OOD(π) = R_Isaac^(2×)(π) / R_Isaac^(1×)(π) × 100 %
```

**Equation number:** `(2)`

**Symbol legend:**
```
where
    R_Isaac^(2×)(π)  cumulative episode reward of π in Isaac Lab under the
                     amplified (2×) DR ranges,
    Δ_OOD(π)         OOD gap, expressed as a percentage; the requirement R4
                     demands Δ_OOD ≥ 70 %.
```

### Block B3 — Equation (3)  Combined sim2sim + OOD gap

**LaTeX:**
```latex
\Delta_{\mathrm{comb}}(\pi)\;=\;\frac{R_{\mathrm{MuJoCo}}^{(2\times)}(\pi)}{R_{\mathrm{Isaac}}^{(1\times)}(\pi)}\times 100\,\%
```

**Unicode plaintext:**
```
Δ_comb(π) = R_MuJoCo^(2×)(π) / R_Isaac^(1×)(π) × 100 %
```

**Equation number:** `(3)`

**Symbol legend:**
```
where
    R_MuJoCo^(2×)(π) cumulative episode reward of π in MuJoCo under amplified
                     DR ranges (the joint sim2sim + OOD condition),
    Δ_comb(π)        combined transfer-and-robustness gap; R5 demands Δ_comb ≥ 40 %.
```

### Block B4 — Equation (4)  Velocity-tracking RMSE

**LaTeX:**
```latex
\mathrm{RMSE}_{v_x}\;=\;\sqrt{\frac{1}{T}\sum_{t=1}^{T}\bigl(v_x^{\mathrm{cmd}}(t)-v_x^{\mathrm{base}}(t)\bigr)^{2}}
```

**Unicode plaintext:**
```
RMSE_vx = sqrt( (1/T) Σ_{t=1..T} ( v_x^cmd(t) − v_x^base(t) )² )
```

**Equation number:** `(4)`

**Symbol legend:**
```
where
    v_x^cmd(t)       commanded base linear velocity along the body-x axis at
                     control step t (m/s),
    v_x^base(t)      measured base linear velocity along the body-x axis (m/s),
    T                number of control steps in the episode (50 Hz × duration),
    RMSE_vx          velocity-tracking root-mean-square error (m/s); R1 demands
                     RMSE_vx < 0.30 m/s [logs/.../*.txt:33].
```

### Block B5 — Equation (5)  Survival rate

**LaTeX:**
```latex
S(T)\;=\;\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}\!\left[\,\tau_{i}\;\geq\;T\,\right]
```

**Unicode plaintext:**
```
S(T) = (1/N) Σ_{i=1..N} 𝟙[ τ_i ≥ T ]
```

**Equation number:** `(5)`

**Symbol legend:**
```
where
    τ_i              time-to-termination of episode i (s); termination is
                     triggered by base contact or bad orientation
                     (velocity_env_cfg.py — TerminationManager: time_out,
                     trial_count_complete, base_contact, bad_orientation),
    T = 10 s         survival window required by R2,
    N = 30           number of episodes per condition,
    𝟙[·]             indicator function,
    S(T)             survival rate; R2 demands S(T) ≥ 80 %.
```

### Block A2 — TABLE II  Observation-space layout (50-D)

**Caption (above table):**
```
TABLE II
COMPOSITION OF THE 50-DIMENSIONAL POLICY OBSERVATION VECTOR
```

**View 1 — Markdown:**
```markdown
| Index range | Quantity                              | Dim |  Source / noise model                                |
|-------------|---------------------------------------|----:|------------------------------------------------------|
| 0–2         | Base linear velocity, body frame      |   3 | mdp.base_lin_vel; U(−0.1, 0.1)                       |
| 3–5         | Base angular velocity, body frame     |   3 | mdp.base_ang_vel × 0.2; U(−0.2, 0.2)                 |
| 6–8         | Projected gravity, body frame         |   3 | mdp.projected_gravity; U(−0.05, 0.05)                |
| 9–11        | Velocity command (vx, vy, ωz)         |   3 | mdp.generated_commands                               |
| 12–23       | Joint position relative to default    |  12 | mdp.joint_pos_rel_unified; N(0, 0.01²) rad           |
| 24–35       | Joint velocity (scaled ×0.05)         |  12 | mdp.joint_vel_rel_unified; U(−1.5, 1.5)              |
| 36–47       | Last action                           |  12 | mdp.last_action_unified                              |
| 48          | Trial-boundary flag                   |   1 | mdp.trial_boundary_flag, clipped [0, 1]              |
| 49          | Trial progress                        |   1 | mdp.trial_progress, clipped [0, 1]                   |
| **Total**   | **Policy observation**                | **50** | velocity_env_cfg.py:376–411                       |
```

**View 2 — TSV:**
```
Index range	Quantity	Dim	Source / noise model
0–2	Base linear velocity, body frame	3	mdp.base_lin_vel; U(−0.1, 0.1)
3–5	Base angular velocity, body frame	3	mdp.base_ang_vel × 0.2; U(−0.2, 0.2)
6–8	Projected gravity, body frame	3	mdp.projected_gravity; U(−0.05, 0.05)
9–11	Velocity command (vx, vy, ωz)	3	mdp.generated_commands
12–23	Joint position relative to default	12	mdp.joint_pos_rel_unified; N(0, 0.01²) rad
24–35	Joint velocity (scaled ×0.05)	12	mdp.joint_vel_rel_unified; U(−1.5, 1.5)
36–47	Last action	12	mdp.last_action_unified
48	Trial-boundary flag	1	mdp.trial_boundary_flag, clipped [0, 1]
49	Trial progress	1	mdp.trial_progress, clipped [0, 1]
Total	Policy observation	50	velocity_env_cfg.py:376–411
```

**Footnote (below table):**
```
The two trial signals (indices 48–49) enable the Transformer-XL policy to
detect mid-episode pose resets without raising an episode termination, so
that the Key/Value cache persists across trials. Joint slots are zero-padded
to MAX_JOINTS so the same architecture can be applied to quadrupeds with
fewer than twelve degrees-of-freedom (velocity_env_cfg.py:382–387).
```

**Note on README discrepancy:** the project README reports a 45-D observation; the canonical observation manager in `velocity_env_cfg.py:376–411` defines 50 dimensions (the 45-D figure predates the addition of the trial signals). The 50-D layout above is authoritative.

---

## §4 — Methodology

### Block C2 — Trial-aware training pipeline

```
┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│  Isaac Lab env       │───▶│  Trial Scheduler     │───▶│  Patched PPO + GAE   │
│  (4 096 envs, 50 Hz) │    │  Phase 1: τ=5 s,     │    │  (rsl_rl 2.3.0,      │
│  50-D observation    │    │  budget U≤45 s       │    │  trial-boundary cuts)│
└──────────────────────┘    │  Phase 2: τ=15 s,    │    └──────────────────────┘
            │               │  budget U≤135 s      │              │
            ▼               │  switch at iter      │              ▼
┌──────────────────────┐    │  10 000              │   ┌──────────────────────┐
│  Reset & DR sample   │    └──────────────────────┘   │  Policy: TXL or MLP  │
│  (mass, friction,    │              │                │  forward_step() with │
│   inertia, CoM, PD,  │              ▼                │  rolling KV cache    │
│   ext. force, push)  │   ┌──────────────────────┐    │  (TXL only, seg=128) │
└──────────────────────┘   │  Trial step hook     │    └──────────────────────┘
                           │  (re-pose without    │
                           │   raising done →     │
                           │   KV cache persists) │
                           └──────────────────────┘
```

Fig. 2.  Trial-aware training pipeline. The Trial Scheduler samples (trial-length τ, adaptation-budget U) per environment per episode reset. Phase-1 (iterations 0–10 000) uses τ = 5 s with U ≤ 45 s; Phase-2 (iterations 10 000–20 000) switches to deployment-length trials τ = 15 s with U ≤ 135 s [velocity_env_cfg.py:36–42]. Mid-episode trial boundaries re-pose the robot without raising `done`, so the Transformer-XL Key-Value cache accumulates across trials and the policy is exposed to in-context adaptation pressure throughout PPO training.

**Word recipe:** *Paste as Unformatted Text → Consolas 9 pt → paragraph spacing 0, line spacing 1.0. Apply Caption style to the `Fig. 2.` line.*

### Block B6 — Equation (6)  Scaled dot-product attention with ALiBi

**LaTeX:**
```latex
\mathrm{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})\;=\;\mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_{k}}}\;-\;m_{h}\,\mathbf{P}\right)\mathbf{V}
```

**Unicode plaintext:**
```
Attn(Q, K, V) = softmax( Q Kᵀ / sqrt(d_k) − m_h · P ) V
```

**Equation number:** `(6)`

**Symbol legend:**
```
where
    Q, K, V ∈ R^(L × d_k)     query, key, and value tensors of segment length L,
    d_k = d_model / n_heads   per-head channel dimension; here d_k = 256 / 8 = 32,
    P ∈ R^(L × L)             ALiBi distance matrix with P_ij = |i − j|,
    m_h                        head-specific slope of the ALiBi linear bias
                               (geometrically spaced across n_heads = 8) [Press et al., 2022],
    Attn(·)                   per-head attention output, concatenated across
                               heads and projected by W_O to produce the layer
                               output (rsl_rl_ppo_cfg.py:51–69).
```

### Block B7 — Equation (7)  Trial-aware Generalized Advantage Estimation

**LaTeX:**
```latex
\hat{A}_{t}\;=\;\sum_{l=0}^{H-1}(\gamma\lambda)^{l}\,c_{t,l}\,\delta_{t+l},\qquad \delta_{t}=r_{t}+\gamma\,V(s_{t+1})-V(s_{t}),\qquad c_{t,l}=\prod_{k=0}^{l}\bigl(1-b_{t+k}\bigr)
```

**Unicode plaintext:**
```
Â_t = Σ_{l=0..H−1} (γλ)^l · c_{t,l} · δ_{t+l},
δ_t = r_t + γ V(s_{t+1}) − V(s_t),
c_{t,l} = Π_{k=0..l} (1 − b_{t+k})
```

**Equation number:** `(7)`

**Symbol legend:**
```
where
    Â_t              GAE advantage at step t,
    δ_t              one-step temporal-difference residual,
    γ = 0.99         discount factor (rsl_rl_ppo_cfg.py:34),
    λ = 0.95         GAE smoothing parameter (rsl_rl_ppo_cfg.py:35),
    H                rollout horizon (num_steps_per_env = 128 for TXL),
    b_t ∈ {0, 1}     trial-boundary flag at step t; b_t = 1 cuts the
                     discount product, preventing advantage flow across a
                     trial reset while leaving the KV cache intact
                     (patched in unitree_rl_lab __init__; see also
                     RolloutStorage.recurrent_mini_batch_generator),
    V(s)             value-function estimate from the critic head.
```

### Block A3 — TABLE III  Transformer-XL architecture hyperparameters

**Caption (above table):**
```
TABLE III
TRANSFORMER-XL ACTOR–CRITIC ARCHITECTURE
```

**View 1 — Markdown:**
```markdown
| Hyperparameter            | Value      | Source                                            |
|---------------------------|-----------:|---------------------------------------------------|
| Model dimension d_model   |        256 | rsl_rl_ppo_cfg.py:58                              |
| Number of heads n_heads   |          8 | rsl_rl_ppo_cfg.py:59                              |
| Feed-forward dim d_ff     |       1024 | rsl_rl_ppo_cfg.py:60                              |
| Number of layers n_layers |          4 | rsl_rl_ppo_cfg.py:61                              |
| Segment length seg_len    |        128 | rsl_rl_ppo_cfg.py:69                              |
| Positional encoding       |      ALiBi | (companion ground truth)                          |
| Dropout                   |        0.0 | rsl_rl_ppo_cfg.py:70                              |
| Action noise σ_init       |        0.5 | rsl_rl_ppo_cfg.py:52                              |
| Activation                |       ReLU | rsl_rl_ppo_cfg.py:55                              |
| Actor parameters          | 3.31 M     | counted on `model_state_dict` keys containing "actor" |
| Critic parameters         | 3.31 M     | same convention                                   |
| Total trainable params    | **6.61 M** | full state_dict at `model_20000.pt`               |
```

**View 2 — TSV:**
```
Hyperparameter	Value	Source
Model dimension d_model	256	rsl_rl_ppo_cfg.py:58
Number of heads n_heads	8	rsl_rl_ppo_cfg.py:59
Feed-forward dim d_ff	1024	rsl_rl_ppo_cfg.py:60
Number of layers n_layers	4	rsl_rl_ppo_cfg.py:61
Segment length seg_len	128	rsl_rl_ppo_cfg.py:69
Positional encoding	ALiBi	(companion ground truth)
Dropout	0.0	rsl_rl_ppo_cfg.py:70
Action noise σ_init	0.5	rsl_rl_ppo_cfg.py:52
Activation	ReLU	rsl_rl_ppo_cfg.py:55
Actor parameters	3.31 M	model_state_dict actor keys
Critic parameters	3.31 M	model_state_dict critic keys
Total trainable params	6.61 M	full state_dict at model_20000.pt
```

### Block A4 — TABLE IV  Multilayer Perceptron baseline architecture

**Caption (above table):**
```
TABLE IV
MULTILAYER PERCEPTRON BASELINE ACTOR–CRITIC ARCHITECTURE
```

**View 1 — Markdown:**
```markdown
| Hyperparameter         | Value             | Source                          |
|------------------------|-------------------|---------------------------------|
| Hidden layers (actor)  | [512, 256, 128]   | rsl_rl_ppo_cfg.py:21            |
| Hidden layers (critic) | [512, 256, 128]   | rsl_rl_ppo_cfg.py:22            |
| Activation             | ELU               | rsl_rl_ppo_cfg.py:23            |
| Action noise σ_init    | 0.5               | rsl_rl_ppo_cfg.py:20            |
| Actor parameters       | 0.19 M (190 860)  | counted on `model_state_dict` actor keys |
| Critic parameters      | 0.19 M (189 441)  | same convention                 |
| Total trainable params | **0.38 M** (380 313) | full state_dict at model_19999.pt |
```

**View 2 — TSV:**
```
Hyperparameter	Value	Source
Hidden layers (actor)	[512, 256, 128]	rsl_rl_ppo_cfg.py:21
Hidden layers (critic)	[512, 256, 128]	rsl_rl_ppo_cfg.py:22
Activation	ELU	rsl_rl_ppo_cfg.py:23
Action noise σ_init	0.5	rsl_rl_ppo_cfg.py:20
Actor parameters	0.19 M (190 860)	model_state_dict actor keys
Critic parameters	0.19 M (189 441)	model_state_dict critic keys
Total trainable params	0.38 M (380 313)	full state_dict at model_19999.pt
```

**Footnote:** *The Transformer-XL policy has approximately 17.4× more parameters than the Multilayer Perceptron baseline (6.61 M vs. 0.38 M).  The two policies share the same total environment-step budget (≈ 2.56 × 10⁶ steps/env) and identical PPO hyperparameters except for the segment-length-dependent ``num_steps_per_env``.  Wall-clock training time differs by a factor of approximately 3× because the TXL forward / backward pass is more expensive per step.*

---

## §5 — Implementation

### Block D1 — Joint-order permutation between Isaac Lab and MuJoCo

```python
# Isaac Lab orders joints by TYPE (all hips, all thighs, all calves), while
# the MuJoCo MJCF orders them by LEG (FL, FR, RL, RR, each leg in
# hip/thigh/calf order). A silent permutation mismatch produces no
# exception but renders the transferred policy non-functional. The
# permutation is computed once at sim2sim startup by verify_joint_order()
# and is asserted against actuator names at runtime.
ISAAC_JOINT_NAMES = [
    "FL_hip_joint",   "FR_hip_joint",   "RL_hip_joint",   "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint",  "FR_calf_joint",  "RL_calf_joint",  "RR_calf_joint",
]  # scripts/sim2sim/sim2sim_go2.py:65–69

mujoco_actuator_names = [  # leg-grouped order from the GO2 MJCF
    "FL_hip", "FL_thigh", "FL_calf",
    "FR_hip", "FR_thigh", "FR_calf",
    "RL_hip", "RL_thigh", "RL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
]

# Isaac → MuJoCo permutation: perm[i] gives the MuJoCo actuator index for the
# i-th Isaac Lab joint slot.
joint_perm = [
    [a + "_joint" for a in mujoco_actuator_names].index(j)
    for j in ISAAC_JOINT_NAMES
]
# Expected: joint_perm == [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
inv_joint_perm = list(range(12))
for i, p in enumerate(joint_perm):
    inv_joint_perm[p] = i
# Expected: inv_joint_perm == [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
```

**Word recipe:** *Paste as Unformatted Text → Consolas 9 pt → spacing 0, line height 1.0 → optional 10 % gray paragraph shading. Do not apply Word's inline Code character style — it does not preserve indentation.*

### Block D2 — Runtime joint-order verification

```python
# scripts/sim2sim/sim2sim_go2.py:342–370
# verify_joint_order(m: mujoco.MjModel) reads the actuator name from each
# MuJoCo actuator slot, suffixes "_joint" to match the Isaac Lab naming
# convention, and constructs the permutation by index lookup. A name
# missing from the MuJoCo model raises RuntimeError before the rollout
# begins; the function prints a leg-by-leg permutation table for visual
# inspection (logs/.../mujoco_report_*.txt header echoes this).
def verify_joint_order(m: mujoco.MjModel) -> np.ndarray:
    mj_names = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(m.nu)
    ]
    mj_stripped = [n + "_joint" for n in mj_names]
    perm = []
    for il_idx, il_name in enumerate(ISAAC_JOINT_NAMES):
        mj_idx = mj_stripped.index(il_name)   # raises ValueError on miss
        perm.append(mj_idx)
    return np.array(perm, dtype=int)
```

### Block C3 — Rolling Key-Value cache for in-context adaptation

```
                     ┌─────────────────────── Trial 1 ────────────────┐
 t=0        ┌────────┐    ┌────────┐                ┌────────┐
 obs_0  ──▶ │ KV ← ∅ │ ──▶│ KV← {0}│ ─── ... ──────▶│KV←{0..L₁}│
            └────────┘    └────────┘                └────────┘
                                                         │
                            trial-boundary flag b=1 ─────┤  (KV cache survives;
                                                         │   pose is reset, but
                                                         │   `done` is not raised)
                     ┌─────────────────────── Trial 2 ────────────────┐
                                                         ▼
                                              ┌──────────────────┐
                                              │ KV←{0..L₁,L₁+1..} │
                                              └──────────────────┘
                                                         │
                       window slides once length > seg_len = 128
                                                         ▼
                             oldest tokens evicted, newest tokens admitted
```

Fig. 3.  Rolling Key-Value (KV) cache during multi-trial evaluation. The Transformer-XL policy preserves attention memory across mid-episode trial boundaries, allowing in-context adaptation to a fixed (per-episode) DR draw. Once accumulated context exceeds the segment length seg_len = 128, the oldest tokens are evicted in first-in-first-out order. The Multilayer Perceptron baseline lacks this memory and is fully reset at every trial boundary, providing a memoryless reference.

### Block F4 — Implementation invariants (cited)

```
The control loop runs at 50 Hz with action-scale 0.25 applied to the
joint-position-target output, yielding target joint positions q_target =
q_default + 0.25 · a where a is the policy output and q_default the per-leg
nominal posture (scripts/sim2sim/sim2sim_go2.py:73–83). Joint torques are
generated by a low-level proportional-derivative controller with stiffness
K_P = 25 N·m/rad and damping K_D = 0.5 N·m·s/rad, matched to the Isaac Lab
DCMotorCfg used at training time (sim2sim_go2.py:81–82).
```

```
The Unitree Go2HV actuator torque-speed envelope is enforced explicitly in
MuJoCo: peak forward-direction torque is 20.2 N·m and peak braking torque is
23.4 N·m, with a velocity-dependent linear roll-off
(sim2sim_go2.py:88–89). This prevents the simulator from exploiting
non-physical actuator headroom that would not exist on the hardware.
```

---

## §6 — Training Setup

### Block A5 — TABLE V  Proximal Policy Optimization hyperparameters

**Caption:**
```
TABLE V
PPO ALGORITHM HYPERPARAMETERS (FOUR POLICIES SHARE THE SAME PPO; TXL VARIANTS DIFFER ONLY IN TRIAL SCHEDULE)
```

**View 1 — Markdown:**
```markdown
| Hyperparameter              | MLP baseline | TXL-P1 | TXL-P12 | TXL-Random | Source                                |
|-----------------------------|-------------:|-------:|--------:|-----------:|---------------------------------------|
| Number of envs              |       4 096  |  4 096 |   4 096 |      4 096 | README; train.sh                      |
| num_steps_per_env           |          128 |    128 |     128 |        128 | rsl_rl_ppo_cfg.py:83, 113             |
| max_iterations              |       20 000 | 20 000 |  20 000 |     20 000 | rsl_rl_ppo_cfg.py:84, 114             |
| Total environment steps     |  ≈ 2.56 × 10⁶/env (all four) |||| derived; identical compute budget    |
| Learning rate (fixed)       |   1.0 × 10⁻⁴ | 1.0 × 10⁻⁴ | 1.0 × 10⁻⁴ | 1.0 × 10⁻⁴ | rsl_rl_ppo_cfg.py:32, 90        |
| Schedule                    |        fixed |  fixed |   fixed |      fixed | rsl_rl_ppo_cfg.py:33, 101             |
| Discount factor γ           |         0.99 |   0.99 |    0.99 |       0.99 | rsl_rl_ppo_cfg.py:34                  |
| GAE λ                       |         0.95 |   0.95 |    0.95 |       0.95 | rsl_rl_ppo_cfg.py:35                  |
| Clip parameter              |         0.20 |   0.20 |    0.20 |       0.20 | rsl_rl_ppo_cfg.py:28, 105             |
| Entropy coefficient         |         0.02 |   0.02 |    0.02 |       0.02 | rsl_rl_ppo_cfg.py:29, 106             |
| Value-loss coefficient      |          1.0 |    1.0 |     1.0 |        1.0 | rsl_rl_ppo_cfg.py:26                  |
| Max gradient norm           |          1.0 |    1.0 |     1.0 |        1.0 | rsl_rl_ppo_cfg.py:37                  |
| Epochs per update           |            5 |      5 |       5 |          5 | rsl_rl_ppo_cfg.py:30, 104             |
| Minibatches per update      |            4 |     16 |      16 |         16 | rsl_rl_ppo_cfg.py:103, 31             |
| Trial schedule              |  single-trial (20 s ep) | Phase 1 only (τ=5 s, U_max=45 s) | Phase 1 then Phase 2 (τ=5→15 s, U_max=45→135 s) | random per-episode (τ∈[5,15] s, U_max=135 s) | velocity_env_cfg.py:36–42; mdp/trials.py:55–132 |
| Optimizer                   |  Fused AdamW | Fused AdamW (BF16) | Fused AdamW (BF16) | Fused AdamW (BF16) | logs/.../*.txt:218 (`[AMP] Fused`) |
```

**View 2 — TSV:**
```
Hyperparameter	MLP baseline	TXL-P1	TXL-P12	TXL-Random	Source
Number of envs	4 096	4 096	4 096	4 096	README; train.sh
num_steps_per_env	128	128	128	128	rsl_rl_ppo_cfg.py:83, 113
max_iterations	20 000	20 000	20 000	20 000	rsl_rl_ppo_cfg.py:84, 114
Total environment steps	≈ 2.56 × 10⁶/env (all four)				derived; identical compute budget
Learning rate (fixed)	1.0e-4	1.0e-4	1.0e-4	1.0e-4	rsl_rl_ppo_cfg.py:32, 90
Schedule	fixed	fixed	fixed	fixed	rsl_rl_ppo_cfg.py:33, 101
Discount factor γ	0.99	0.99	0.99	0.99	rsl_rl_ppo_cfg.py:34
GAE λ	0.95	0.95	0.95	0.95	rsl_rl_ppo_cfg.py:35
Clip parameter	0.20	0.20	0.20	0.20	rsl_rl_ppo_cfg.py:28, 105
Entropy coefficient	0.02	0.02	0.02	0.02	rsl_rl_ppo_cfg.py:29, 106
Value-loss coefficient	1.0	1.0	1.0	1.0	rsl_rl_ppo_cfg.py:26
Max gradient norm	1.0	1.0	1.0	1.0	rsl_rl_ppo_cfg.py:37
Epochs per update	5	5	5	5	rsl_rl_ppo_cfg.py:30, 104
Minibatches per update	4	16	16	16	rsl_rl_ppo_cfg.py:103, 31
Trial schedule	single-trial (20 s ep)	Phase 1 only (τ=5 s, U_max=45 s)	Phase 1 then Phase 2 (τ=5→15 s)	random per-episode	velocity_env_cfg.py:36–42; mdp/trials.py
Optimizer	Fused AdamW	Fused AdamW (BF16)	Fused AdamW (BF16)	Fused AdamW (BF16)	logs/.../*.txt:218
```

### Block A6 — TABLE VI  Reward-term weights

**Caption:**
```
TABLE VI
REWARD-TERM CATALOGUE AND WEIGHTS (17 ACTIVE TERMS)
```

**View 1 — Markdown:**
```markdown
| Index | Term                    | Weight       | Sign       | Purpose                                          |
|-------|-------------------------|-------------:|------------|--------------------------------------------------|
| 0     | alive                   |        1.000 | reward     | constant per-step survival incentive             |
| 1     | track_lin_vel_xy        |        1.500 | reward     | exponential tracking of (vx, vy) commands        |
| 2     | track_ang_vel_z         |        0.750 | reward     | exponential tracking of ωz command               |
| 3     | base_linear_velocity    |       −2.000 | penalty    | base vz penalty                                  |
| 4     | base_angular_velocity   |       −0.050 | penalty    | base (roll, pitch) rate penalty                  |
| 5     | joint_vel               |       −0.001 | penalty    | regularizes joint velocity                       |
| 6     | joint_acc               |    −2.5 × 10⁻⁷ | penalty   | regularizes joint acceleration                   |
| 7     | joint_torques           |       −0.0002 | penalty   | torque magnitude penalty                         |
| 8     | action_rate             |       −0.100 | penalty    | discourages high-frequency action chatter        |
| 9     | dof_pos_limits          |      −10.000 | penalty    | hard penalty on joint-limit violation            |
| 10    | energy                  |    −2.0 × 10⁻⁵ | penalty   | mechanical-energy penalty                        |
| 11    | flat_orientation_l2     |       −2.500 | penalty    | flat-base orientation cost                       |
| 12    | joint_pos               |       −0.700 | penalty    | drift from default joint posture                 |
| 13    | feet_air_time           |        0.100 | reward     | rewards minimum swing duration                   |
| 14    | air_time_variance       |       −1.000 | penalty    | discourages asymmetric air times                 |
| 15    | feet_slide              |       −0.100 | penalty    | foot-velocity-at-contact penalty                 |
| 16    | undesired_contacts      |       −1.000 | penalty    | non-foot link contacts                           |

Source: logs/isaac/main_tasks/isaac_txl_1x.txt:182–217 (RewardManager dump).
```

**View 2 — TSV:**
```
Index	Term	Weight	Sign	Purpose
0	alive	1.000	reward	constant per-step survival incentive
1	track_lin_vel_xy	1.500	reward	exponential tracking of (vx, vy) commands
2	track_ang_vel_z	0.750	reward	exponential tracking of ωz command
3	base_linear_velocity	−2.000	penalty	base vz penalty
4	base_angular_velocity	−0.050	penalty	base (roll, pitch) rate penalty
5	joint_vel	−0.001	penalty	regularizes joint velocity
6	joint_acc	−2.5e−07	penalty	regularizes joint acceleration
7	joint_torques	−0.0002	penalty	torque magnitude penalty
8	action_rate	−0.100	penalty	discourages high-frequency action chatter
9	dof_pos_limits	−10.000	penalty	hard penalty on joint-limit violation
10	energy	−2.0e−05	penalty	mechanical-energy penalty
11	flat_orientation_l2	−2.500	penalty	flat-base orientation cost
12	joint_pos	−0.700	penalty	drift from default joint posture
13	feet_air_time	0.100	reward	rewards minimum swing duration
14	air_time_variance	−1.000	penalty	discourages asymmetric air times
15	feet_slide	−0.100	penalty	foot-velocity-at-contact penalty
16	undesired_contacts	−1.000	penalty	non-foot link contacts
```

### Block A7 — TABLE VII  Domain-Randomization ranges

**Caption:**
```
TABLE VII
DOMAIN-RANDOMIZATION RANGES — TRAINING (1×) AND OUT-OF-DISTRIBUTION (2×)
```

**View 1 — Markdown:**
```markdown
| DR parameter                          | 1× (training)     | 2× (OOD)           | Source                                              |
|---------------------------------------|-------------------|--------------------|-----------------------------------------------------|
| Static / dynamic friction             | [0.5, 1.5]        | [0.1, 2.0]         | velocity_env_cfg.py:182–183, 757–758                |
| Restitution                           | [0.0, 0.15]       | [0.0, 0.15]        | velocity_env_cfg.py:184                             |
| Base mass scale                       | [0.9, 1.1]        | [0.8, 1.2]         | velocity_env_cfg.py:196, 759                        |
| Base inertia scale                    | [0.8, 1.2]        | [0.6, 1.4]         | velocity_env_cfg.py:208, 760                        |
| Centre-of-mass offset (per axis)      | ±0.05 m           | ±0.10 m            | velocity_env_cfg.py:218–220, 761–763                |
| Stiffness scale                       | [0.85, 1.15]      | [0.70, 1.30]       | velocity_env_cfg.py:230, 764                        |
| Damping scale                         | [0.80, 1.20]      | [0.60, 1.40]       | velocity_env_cfg.py:231, 765                        |
| External base force                   | ±20 N             | ±40 N              | velocity_env_cfg.py:246, 766                        |
| External base torque                  | ±1.0 N·m          | ±2.0 N·m           | velocity_env_cfg.py:247, 767                        |
| Push velocity (x, y)                  | ±0.5 m/s          | ±1.0 m/s           | velocity_env_cfg.py:296, 768                        |
| Joint-position observation noise σ    | 0.01 rad          | 0.01 rad           | velocity_env_cfg.py:398                             |
```

**View 2 — TSV:**
```
DR parameter	1× (training)	2× (OOD)	Source
Static / dynamic friction	[0.5, 1.5]	[0.1, 2.0]	velocity_env_cfg.py:182–183, 757–758
Restitution	[0.0, 0.15]	[0.0, 0.15]	velocity_env_cfg.py:184
Base mass scale	[0.9, 1.1]	[0.8, 1.2]	velocity_env_cfg.py:196, 759
Base inertia scale	[0.8, 1.2]	[0.6, 1.4]	velocity_env_cfg.py:208, 760
Centre-of-mass offset (per axis)	±0.05 m	±0.10 m	velocity_env_cfg.py:218–220, 761–763
Stiffness scale	[0.85, 1.15]	[0.70, 1.30]	velocity_env_cfg.py:230, 764
Damping scale	[0.80, 1.20]	[0.60, 1.40]	velocity_env_cfg.py:231, 765
External base force	±20 N	±40 N	velocity_env_cfg.py:246, 766
External base torque	±1.0 N·m	±2.0 N·m	velocity_env_cfg.py:247, 767
Push velocity (x, y)	±0.5 m/s	±1.0 m/s	velocity_env_cfg.py:296, 768
Joint-position observation noise σ	0.01 rad	0.01 rad	velocity_env_cfg.py:398
```

**Footnote:** *2× ranges follow the convention "centre held, half-range doubled" applied programmatically in each ``RobotXxxOOD2xEnvCfg.__post_init__`` override at velocity_env_cfg.py:733–807. The earlier 2×-ExtCap20 ablation (external-force capped at ±20 N while doubling other axes) has been retired from the main matrix; its files are archived in ``logs/{isaac,mujoco}/_archive_extcap20/``.*

### Block A8 — TABLE VIII  Trial-schedule curriculum

**Caption:**
```
TABLE VIII
TRIAL-SCHEDULE CURRICULUM PER POLICY (LOCOFORMER BLOCK C)
```

**View 1 — Markdown:**
```markdown
| Policy       | Iter 0 – 9 999 (τ, U_max) | Iter 10 000 – 19 999 (τ, U_max) | Max trials | Trial-length sampling | Source                                                |
|--------------|---------------------------|---------------------------------|-----------:|------------------------|-------------------------------------------------------|
| MLP baseline | single 20 s episode (no trials) | (same)                    |         1  | n/a                    | velocity_env_cfg.py: RobotBaselineEnvCfg              |
| TXL-P1       | τ = 5.0 s, U_max = 45.0 s | (same — Phase 2 disabled)      |        10  | fixed τ                | velocity_env_cfg.py:36–37; mdp/trials.py:55–122       |
| TXL-P12      | τ = 5.0 s, U_max = 45.0 s | τ = 15.0 s, U_max = 135.0 s    |        10  | fixed τ per phase      | velocity_env_cfg.py:36–40; mdp/trials.py:109–122      |
| TXL-Random   | τ ∼ U(5, 15) s, U_max = 135 s | (same — no phase change)   |       ~28  | random τ per episode   | velocity_env_cfg.py:810–829; mdp/trials.py:101–108    |
| Episode cap  | —                         | 155.0 s (hard ceiling)         |        —   | —                      | velocity_env_cfg.py:42                                |
```

**View 2 — TSV:**
```
Policy	Iter 0 – 9 999 (τ, U_max)	Iter 10 000 – 19 999 (τ, U_max)	Max trials	Trial-length sampling	Source
MLP baseline	single 20 s episode (no trials)	(same)	1	n/a	velocity_env_cfg.py: RobotBaselineEnvCfg
TXL-P1	τ = 5.0 s, U_max = 45.0 s	(same — Phase 2 disabled)	10	fixed τ	velocity_env_cfg.py:36–37; mdp/trials.py:55–122
TXL-P12	τ = 5.0 s, U_max = 45.0 s	τ = 15.0 s, U_max = 135.0 s	10	fixed τ per phase	velocity_env_cfg.py:36–40; mdp/trials.py:109–122
TXL-Random	τ ∼ U(5, 15) s, U_max = 135 s	(same — no phase change)	~28	random τ per episode	velocity_env_cfg.py:810–829; mdp/trials.py:101–108
Episode cap	—	155.0 s (hard ceiling)	—	—	velocity_env_cfg.py:42
```

**Footnote:** *Phase 1 always uses τ = 5 s. Phase 2 (longer trials) is enabled in TXL-P12 only — TXL-P1 was trained with a build of the code in which the Phase-2 transition never fired, providing an ablation that isolates the contribution of the second phase. TXL-Random replaces the two-phase schedule with per-episode resampling of τ.*

---

## §7 — Sim2Sim Evaluation Pipeline

### Block C4 — Evaluation pipeline (2 × 2 matrix: task × physics distribution)

```
                       ┌─────────────────  TASK axis  ─────────────────┐
                       │   In-distribution           Out-of-distribution│
                       │   (orig, optA, optB)        (vx15, vxm15,      │
                       │    within ±training range)   wz15, vy10)        │
PHYSICS axis ──┐ ──────┼──────────────────────────────────────────────────┤
               │       │                                                 │
   1×DR        │       │  Cell 1 — In-dist × 1×DR    Cell 3 — OOD × 1×DR │
 (training)    ├──▶    │  • Isaac Lab eval           • Isaac Lab eval    │
               │       │  • MuJoCo eval              • MuJoCo eval       │
               │       │  Hypothesis: tie / Baseline Hypothesis: TXL     │
               │       │   slightly safer (R2).      wins (R1, R3).      │
               │       │                                                 │
   2×DR        │       │  Cell 2 — In-dist × 2×DR    Cell 4 — OOD × 2×DR │
   (OOD        ├──▶    │  • Isaac Lab eval           • Isaac Lab eval    │
   physics)    │       │  • MuJoCo eval              • MuJoCo eval       │
               │       │  Hypothesis: Baseline       Hypothesis: TXL     │
               │       │   recovers in its specialty. dominates (R3-R5). │
               │       │                                                 │
               └──────────────────────────────────────────────────────────┘
                  4 policies (Baseline, TXL-P1, TXL-P12, TXL-Random)
                  × 7 velocity commands × 2 DR scales = 56 cells / sim.
                  Each cell records n = 30 episodes; raw per-episode arrays
                  preserved in logs/results.json for downstream statistical
                  analysis (bootstrap CIs, paired t-tests).
                  Aggregation entry-point: logs/aggregate_results.py.
```

Fig. 4.  Sim2Sim evaluation pipeline framed as a 2 × 2 deployment-distance matrix. The Task axis distinguishes velocity commands within the training range (in-distribution: orig, optA, optB) from commands outside the training range (OOD: vx15, vxm15, wz15, vy10). The Physics axis distinguishes nominal Domain Randomization (1×, training) from amplified Domain Randomization (2×, OOD). The four cells of the matrix correspond to the four sub-claims of §8.6: Cell 1 — both methods work; Cell 2 — the Multilayer Perceptron baseline wins because its overfit gait is optimal for its training distribution; Cells 3 and 4 — the Transformer-XL variants win because in-context adaptation handles novel deployments. Cells 3 and 4 are the headline contribution of the present study; Cell 4 quantifies the strongest cross-policy gap.

### Block A9 — TABLE IX  Evaluation conditions and episode budgets

**Caption:**
```
TABLE IX
EVALUATION CONDITION CATALOGUE
```

**View 1 — Markdown:**
```markdown
| Cond label | Simulator | Task type | DR scale | Trials × duration | Total ep. length | n  | Source files                                                          |
|------------|-----------|-----------|----------|-------------------|-----------------:|---:|-----------------------------------------------------------------------|
| 1          | Isaac Lab | in-dist   |     1×   | per training cfg  |    up to 155 s   | 30 | logs/isaac/main_tasks/isaac_<policy>_1x{,_optA,_optB}.{txt,json}      |
| 2          | Isaac Lab | in-dist   |     2×   | per training cfg  |    up to 155 s   | 30 | logs/isaac/main_tasks/isaac_<policy>_2x{,_optA,_optB}.{txt,json}      |
| 3          | MuJoCo    | in-dist   |     1×   | 5 × 15 s          |             75 s | 30 | logs/mujoco/main_tasks/mujoco_report_<policy>{,_optA,_optB}.{txt,json}|
| 4          | MuJoCo    | in-dist   |     2×   | 5 × 15 s          |             75 s | 30 | (same files; Cond 4 = section Cond 4 of each report)                   |
| 1-OOD      | Isaac Lab | OOD-vel   |     1×   | per training cfg  |    up to 155 s   | 30 | logs/isaac/ood_velocity/isaac_<policy>_1x_<vel>.{txt,json}            |
| 2-OOD      | Isaac Lab | OOD-vel   |     2×   | per training cfg  |    up to 155 s   | 30 | logs/isaac/ood_velocity/isaac_<policy>_2x_<vel>.{txt,json}            |
| 3-OOD      | MuJoCo    | OOD-vel   |     1×   | 5 × 15 s          |             75 s | 30 | logs/mujoco/ood_velocity/mujoco_report_<policy>_<vel>.{txt,json}      |
| 4-OOD      | MuJoCo    | OOD-vel   |     2×   | 5 × 15 s          |             75 s | 30 | (same files; Cond 4 = 2×DR section of each report)                     |
```

**View 2 — TSV:**
```
Cond label	Simulator	Task type	DR scale	Trials × duration	Total ep. length	n	Source files
1	Isaac Lab	in-dist	1×	per training cfg	up to 155 s	30	logs/isaac/main_tasks/isaac_<policy>_1x{,_optA,_optB}.{txt,json}
2	Isaac Lab	in-dist	2×	per training cfg	up to 155 s	30	logs/isaac/main_tasks/isaac_<policy>_2x{,_optA,_optB}.{txt,json}
3	MuJoCo	in-dist	1×	5 × 15 s	75 s	30	logs/mujoco/main_tasks/mujoco_report_<policy>{,_optA,_optB}.{txt,json}
4	MuJoCo	in-dist	2×	5 × 15 s	75 s	30	(same files; Cond 4 section)
1-OOD	Isaac Lab	OOD-vel	1×	per training cfg	up to 155 s	30	logs/isaac/ood_velocity/isaac_<policy>_1x_<vel>.{txt,json}
2-OOD	Isaac Lab	OOD-vel	2×	per training cfg	up to 155 s	30	logs/isaac/ood_velocity/isaac_<policy>_2x_<vel>.{txt,json}
3-OOD	MuJoCo	OOD-vel	1×	5 × 15 s	75 s	30	logs/mujoco/ood_velocity/mujoco_report_<policy>_<vel>.{txt,json}
4-OOD	MuJoCo	OOD-vel	2×	5 × 15 s	75 s	30	(same files; Cond 4 section)
```

**Footnote:** *Total matrix: 4 policies × 7 velocity commands × 2 DR scales = 56 cells per simulator. The earlier 2×-ExtCap20 ablation has been retired from the primary matrix; its files are archived in ``logs/{isaac,mujoco}/_archive_extcap20/`` for completeness.*

### Block D3 — Evaluation entry-point invocations (Isaac + MuJoCo, batch driver)

```bash
# Two shell drivers cover the entire 56-cell-per-simulator matrix.  Both
# scripts support MODEL_FILTER (whitespace-separated list) and VEL_FILTER
# (whitespace-separated list, or the shortcuts "indist" / "ood") for
# splitting the workload across terminals.
#
#   scripts/eval_all_3models.sh        — Isaac Lab driver  (56 runs)
#   scripts/eval_all_3models_mujoco.sh — MuJoCo  driver   (28 runs;
#                                                          each run emits
#                                                          both 1× and 2×)
#
# Full sweep — all four policies, all seven velocity commands:
bash scripts/eval_all_3models.sh
bash scripts/eval_all_3models_mujoco.sh

# 3-terminal split (single-GPU + multi-core CPU):
#   Terminal 1  (GPU-bound, ~5–6 h)
MODEL_FILTER=""                       bash scripts/eval_all_3models.sh
#   Terminal 2  (CPU-bound, ~12 min)
MODEL_FILTER="baseline txl_p1"   VEL_FILTER="indist" \
    bash scripts/eval_all_3models_mujoco.sh
#   Terminal 3  (CPU-bound, ~16 min) — also runs the aggregator at the end
MODEL_FILTER="txl_p12 txlr"      VEL_FILTER="ood"    \
    bash scripts/eval_all_3models_mujoco.sh

# Direct CLI to the MuJoCo evaluator (one cell, both DR scales):
python scripts/sim2sim/eval_metrics.py \
    --baseline_ckpt logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt \
    --txl_ckpt      logs/rsl_rl/unitree_go2_velocity_txl/2026-05-10_01-29-23/model_20000.pt \
    --num_episodes  30 \
    --num_trials    5 \
    --trial_length_s 15.0 \
    --vel_x 1.0  --vel_y 0.0  --vel_yaw 0.0 \
    --seed 42 \
    --output logs/mujoco/main_tasks/mujoco_report_txl_p12_optA.txt
# Output: <output>.txt (human-readable) + <output>.json (machine-readable,
# with raw per-episode arrays under conditions.<key>.raw for downstream
# statistical analysis).
```

**Aggregation:** after any subset of runs finishes, ``python3 logs/aggregate_results.py`` rebuilds the consolidated ``logs/results.csv`` (one flat row per cell) and ``logs/results.json`` (same rows with nested per-trial and per-episode raw arrays).  Both shell drivers auto-invoke the aggregator at completion.

---

## §8 — Results

> **Provenance for §8.** Survival rates and Velocity-RMSE values are taken from the SLIDE-23 row of each MuJoCo report at line 32 (`Survival (≥80%)`) and line 33 (`Vel RMSE (<0.30 m/s)`), which are stable across the various Isaac-reference suffixes. Cumulative episode rewards are taken from the SLIDE-24 block (`Cond 3 MuJoCo 1×DR`, `Cond 4 MuJoCo 2×DR`). Isaac per-step rewards are taken from `logs/isaac/eval_summary.txt`. Behaviour metrics are taken from the SLIDE-25 block of the corresponding MuJoCo report.

### §8.1 — Task-success metrics (survival rate)

#### Block A10 — TABLE X  Survival rate (%) on in-distribution tasks, four conditions × four policies

**Caption:**
```
TABLE X
SURVIVAL RATE (%) ON IN-DISTRIBUTION TASKS, N = 30 EPISODES PER CELL
THE THRESHOLD IS S(T = 10 s) ≥ 80 %
```

**View 1 — Markdown:**
```markdown
| Task     | Policy        | Isaac 1× DR | Isaac 2× DR | MuJoCo 1× DR | MuJoCo 2× DR |
|----------|---------------|------------:|------------:|-------------:|-------------:|
| original | MLP baseline  |       100.0 |        56.7 |        100.0 |         90.0 |
| original | TXL-P1        |        86.7 |        16.7 |        100.0 |         66.7 |
| original | TXL-P12       |        70.0 |        13.3 |        100.0 |         76.7 |
| original | TXL-Random    |        86.7 |         0.0 |        100.0 |         80.0 |
| optA     | MLP baseline  |       100.0 |        46.7 |        100.0 |         60.0 |
| optA     | TXL-P1        |        83.3 |        23.3 |        100.0 |         56.7 |
| optA     | TXL-P12       |        83.3 |        10.0 |        100.0 |         63.3 |
| optA     | TXL-Random    |        56.7 |         0.0 |         96.7 |         56.7 |
| optB     | MLP baseline  |       100.0 |        56.7 |        100.0 |         63.3 |
| optB     | TXL-P1        |        83.3 |        33.3 |        100.0 |         60.0 |
| optB     | TXL-P12       |        76.7 |        10.0 |         90.0 |         36.7 |
| optB     | TXL-Random    |        96.7 |         0.0 |         83.3 |         66.7 |
```

**View 2 — TSV:**
```
Task	Policy	Isaac 1× DR	Isaac 2× DR	MuJoCo 1× DR	MuJoCo 2× DR
original	MLP baseline	100.0	56.7	100.0	90.0
original	TXL-P1	86.7	16.7	100.0	66.7
original	TXL-P12	70.0	13.3	100.0	76.7
original	TXL-Random	86.7	0.0	100.0	80.0
optA	MLP baseline	100.0	46.7	100.0	60.0
optA	TXL-P1	83.3	23.3	100.0	56.7
optA	TXL-P12	83.3	10.0	100.0	63.3
optA	TXL-Random	56.7	0.0	96.7	56.7
optB	MLP baseline	100.0	56.7	100.0	63.3
optB	TXL-P1	83.3	33.3	100.0	60.0
optB	TXL-P12	76.7	10.0	90.0	36.7
optB	TXL-Random	96.7	0.0	83.3	66.7
```

**Footnote:**
```
Source: logs/results.csv (4 policies × 3 in-dist vels × 2 sims × 2 DR =
48 cells, populated from logs/{isaac,mujoco}/main_tasks/*.json).  Cells
with S(T) ≥ 80 % satisfy requirement R2.

Cell-1 verdict (MuJoCo 1× DR, in-dist task):  every policy attains
≥ 83 % survival; MLP baseline = TXL-P1 = TXL-P12 = 100 % on orig and optA.
Cell-2 verdict (MuJoCo 2× DR, in-dist task):  MLP baseline is the strongest
single-cell performer on the orig task (90.0 %) but the four-policy
spread is within 27 points on this cell; TXL-Random surprisingly ties
or exceeds the baseline on optB (66.7 % vs. 63.3 %).

All cells populated from the completed 4-model × 7-vel × 2-DR sweep.
```

#### Block F5 — Cited-sentence highlights for §8.1

```
On in-distribution tasks under MuJoCo 1× DR (Cell 1 of the 2 × 2 matrix
in Block C4), all four policies achieve 83 % – 100 % survival across the
three in-distribution velocity commands (orig, optA, optB).  Specifically
on the orig task (v_x = 0.5 m/s), all four policies attain 100.0 %
survival; on optA (v_x = 1.0 m/s) the MLP baseline / TXL-P1 / TXL-P12
attain 100.0 % and TXL-Random attains 96.7 %; on optB (v_x = 0.5 m/s,
ω_z = 1.0 rad/s) the MLP baseline / TXL-P1 attain 100.0 %, TXL-P12 90.0 %,
and TXL-Random 83.3 % (logs/mujoco/main_tasks/mujoco_report_<policy>{,_optA,_optB}.json
SLIDE-23, n = 30 per cell).
```

```
Under MuJoCo 2× DR on in-distribution tasks (Cell 2), the Multilayer
Perceptron baseline retains the strongest single-cell survival on the
orig task at 90.0 % versus TXL-P1 66.7 %, TXL-P12 76.7 %, TXL-Random
80.0 %.  The verdict is mixed on optA and optB:  on optA, TXL-P12
(63.3 %) marginally exceeds the MLP baseline (60.0 %); on optB the MLP
baseline (63.3 %) is exceeded by TXL-Random (66.7 %) and roughly matched
by TXL-P1 (60.0 %), while TXL-P12 collapses to 36.7 %.  Cell-2 therefore
shows the MLP baseline winning on its trained centre (orig) but the
spread is small and policy-dependent on the off-centre commands.
```

```
On OOD-velocity tasks under MuJoCo 1× DR (Cell 3), the Transformer-XL
variants dominate.  On vx15 (v_x = +1.5 m/s) TXL-P1 and TXL-P12 both
attain 100.0 % survival versus 90.0 % for the MLP baseline.  On vy10
(v_y = +1.0 m/s) the gap is largest: TXL-P1 and TXL-P12 both attain
100.0 % survival versus only 60.0 % for the MLP baseline — a
+40-percentage-point uplift.  On vxm15 (v_x = −1.5 m/s) the four
policies are within 7 points (TXL-Random 93.3 %, TXL-P1 90.0 %,
MLP baseline 86.7 %, TXL-P12 83.3 %).  Only the wz15 (ω_z = +1.5 rad/s)
command exposes a TXL-Random failure mode (13.3 % survival).
```

```
On OOD-velocity tasks under MuJoCo 2× DR (Cell 4 — the doubly-OOD cell),
all four policies degrade but the Transformer-XL P1 variant degrades
slowest.  TXL-P1 attains 60.0 % / 76.7 % / 56.7 % / 36.7 % survival on
vx15 / vxm15 / wz15 / vy10 respectively; the MLP baseline attains
50.0 % / 60.0 % / 26.7 % / 26.7 %; TXL-Random shows the widest spread
(26.7 % – 73.3 %).  Cell 4 is the largest cross-policy survival gap in
the present study: on wz15, TXL-P1 (56.7 %) doubles the MLP baseline
survival (26.7 %); on vy10, TXL-Random (50.0 %) is nearly 2× the MLP
baseline (26.7 %).
```

### §8.2 — Velocity-tracking accuracy

#### Block A11 — TABLE XI  Velocity-tracking RMSE (m/s)

**Caption:**
```
TABLE XI
VELOCITY-TRACKING ROOT-MEAN-SQUARE ERROR (m/s)
THE THRESHOLD IS RMSE_vx < 0.30 m/s (REQUIREMENT R1)
```

**View 1 — Markdown:**
```markdown
| Task     | Policy       | MuJoCo 1× DR | MuJoCo 2× DR |
|----------|--------------|-------------:|-------------:|
| original | MLP baseline |        0.071 |        0.134 |
| original | TXL-P1       |        0.068 |        0.146 |
| original | TXL-P12      |        0.091 |        0.137 |
| original | TXL-Random   |        0.100 |        0.155 |
| optA     | MLP baseline |        0.097 |        0.323 |
| optA     | TXL-P1       |        0.100 |        0.389 |
| optA     | TXL-P12      |        0.112 |        0.291 |
| optA     | TXL-Random   |        0.165 |        0.339 |
| optB     | MLP baseline |        0.071 |        0.170 |
| optB     | TXL-P1       |        0.101 |        0.229 |
| optB     | TXL-P12      |        0.131 |    **0.324** |
| optB     | TXL-Random   |        0.179 |    **0.321** |
```

**View 2 — TSV:**
```
Task	Policy	MuJoCo 1× DR	MuJoCo 2× DR
original	MLP baseline	0.071	0.134
original	TXL-P1	0.068	0.146
original	TXL-P12	0.091	0.137
original	TXL-Random	0.100	0.155
optA	MLP baseline	0.097	0.323
optA	TXL-P1	0.100	0.389
optA	TXL-P12	0.112	0.291
optA	TXL-Random	0.165	0.339
optB	MLP baseline	0.071	0.170
optB	TXL-P1	0.101	0.229
optB	TXL-P12	0.131	0.324
optB	TXL-Random	0.179	0.321
```

**Footnote:**
```
Source: logs/mujoco/main_tasks/mujoco_report_<policy>{,_optA,_optB}.json,
n = 30 episodes per cell.  Bold cells exceed the R1 threshold of 0.30 m/s.

Observations:  R1 is satisfied by all four policies on the orig task at
both 1× DR and 2× DR.  The optA task at 2× DR is the only widespread R1
violation:  MLP baseline 0.323 m/s, TXL-P1 0.389 m/s, TXL-Random 0.339 m/s
(TXL-P12 narrowly clears at 0.291 m/s).  On the optB task at 2× DR, only
TXL-P12 (0.324 m/s) and TXL-Random (0.321 m/s) marginally violate R1.
```

#### Block F6 — Cited-sentence highlights for §8.2

```
Under the matched MuJoCo 1× DR condition on the original task, all four
policies satisfy requirement R1 (RMSE_vx < 0.30 m/s): MLP baseline
0.071 m/s, TXL-P1 0.068 m/s, TXL-P12 0.091 m/s, TXL-Random 0.100 m/s
(logs/mujoco/main_tasks/mujoco_report_<policy>.json:condition.<policy>_1x.vel_rmse,
n = 30 per cell).  In-distribution tracking accuracy is therefore not
the discriminator across architectures on the orig task.
```

```
The RMSE-discriminator effect appears most clearly on the OOD-velocity
tasks at MuJoCo 1× DR (Cell 3).  On vx15 (v_x = +1.5 m/s) TXL-P1 attains
the lowest RMSE at 0.144 m/s versus the MLP baseline at 0.222 m/s — a
35 % reduction.  On vy10 (v_y = +1.0 m/s) TXL-P1 attains 0.204 m/s versus
the MLP baseline at 0.236 m/s.  All policies satisfy R1 on the four OOD
commands at 1× DR; the R1 threshold is violated only when the OOD
command is combined with 2× DR physics (Cell 4), where every policy
exceeds 0.30 m/s on every OOD command — consistent with the
combined-stress hypothesis.
```

### §8.3 — Cumulative reward and transfer retention G(π)

#### Block A12 — TABLE XII  MuJoCo cumulative episode reward (mean ± SD, n = 30)

**Caption:**
```
TABLE XII
CUMULATIVE EPISODE REWARD IN MuJoCo (75-s WINDOW), BY POLICY × TASK × DR LEVEL
```

**View 1 — Markdown:**
```markdown
| Task     | Policy       | MuJoCo 1× DR (mean ± SD) | MuJoCo 2× DR (mean ± SD) |
|----------|--------------|-------------------------:|-------------------------:|
| original | MLP baseline |        9 756.2 ± 154.7   |        7 782.0 ± 2 277.9 |
| original | TXL-P1       |        9 854.0 ± 150.6   |        7 194.9 ± 3 869.1 |
| original | TXL-P12      |        9 674.3 ± 143.2   |        7 705.5 ± 2 250.6 |
| original | TXL-Random   |        9 897.2 ± 114.8   |        7 922.8 ± 1 519.2 |
| optA     | MLP baseline |        7 765.9 ± 362.5   |        3 698.1 ± 3 374.6 |
| optA     | TXL-P1       |        8 470.1 ± 167.2   |        3 027.6 ± 5 049.7 |
| optA     | TXL-P12      |        8 240.8 ± 369.1   |        4 569.7 ± 3 269.6 |
| optA     | TXL-Random   |        8 360.2 ± 764.0   |        4 070.2 ± 4 779.0 |
| optB     | MLP baseline |        8 695.8 ± 228.4   |        5 608.8 ± 2 723.0 |
| optB     | TXL-P1       |        9 312.1 ± 595.8   |        4 528.9 ± 5 940.1 |
| optB     | TXL-P12      |        8 540.2 ± 2 056.0 |        2 263.6 ± 3 899.3 |
| optB     | TXL-Random   |        7 564.9 ± 1 863.0 |        3 478.0 ± 4 343.9 |
```

**View 2 — TSV:**
```
Task	Policy	MuJoCo 1× DR	MuJoCo 2× DR
original	MLP baseline	9756.2 ± 154.7	7782.0 ± 2277.9
original	TXL-P1	9854.0 ± 150.6	7194.9 ± 3869.1
original	TXL-P12	9674.3 ± 143.2	7705.5 ± 2250.6
original	TXL-Random	9897.2 ± 114.8	7922.8 ± 1519.2
optA	MLP baseline	7765.9 ± 362.5	3698.1 ± 3374.6
optA	TXL-P1	8470.1 ± 167.2	3027.6 ± 5049.7
optA	TXL-P12	8240.8 ± 369.1	4569.7 ± 3269.6
optA	TXL-Random	8360.2 ± 764.0	4070.2 ± 4779.0
optB	MLP baseline	8695.8 ± 228.4	5608.8 ± 2723.0
optB	TXL-P1	9312.1 ± 595.8	4528.9 ± 5940.1
optB	TXL-P12	8540.2 ± 2056.0	2263.6 ± 3899.3
optB	TXL-Random	7564.9 ± 1863.0	3478.0 ± 4343.9
```

**Footnote:**
```
Source: SLIDE-24 of logs/mujoco/main_tasks/mujoco_report_<policy>_1x[_<task>].txt
(Cond 3 = MuJoCo 1× DR, Cond 4 = MuJoCo 2× DR). Each MuJoCo episode is
75 s = 5 × 15 s; reward magnitudes are therefore not directly comparable to
the variable-length Isaac Lab episodes — see §8.3.1 for normalized retention.
```

#### Block A13 — TABLE XIII  Per-step normalized reward and transfer retention G(π) — original task

**Caption:**
```
TABLE XIII
TRANSFER RETENTION G(π) ON THE ORIGINAL TASK, COMPUTED FROM PER-STEP NORMALIZED REWARD
THE THRESHOLD IS G(π) ≥ 60 % (REQUIREMENT R3)
```

**View 1 — Markdown:**
```markdown
| Policy       | Isaac 1× DR (rew/step) | MuJoCo 1× DR (rew/step) | G(π) (%) | Status   |
|--------------|-----------------------:|------------------------:|---------:|:--------:|
| MLP baseline |       2.722 ± 0.052    |       2.602 ± 0.041     |   95.6   | 🟢 PASS  |
| TXL-P1       |       2.464 ± 0.749    |       2.628 ± 0.040     |  106.6   | 🟢 PASS  |
| TXL-P12      |       1.905 ± 1.357    |       2.580 ± 0.038     |  135.4   | 🟢 PASS  |
| TXL-Random   |       2.399 ± 0.936    |       2.639 ± 0.031     |  110.0   | 🟢 PASS  |
```

**View 2 — TSV:**
```
Policy	Isaac 1× DR (rew/step)	MuJoCo 1× DR (rew/step)	G(π) (%)	Status
MLP baseline	2.722 ± 0.052	2.602 ± 0.041	95.6	🟢 PASS
TXL-P1	2.464 ± 0.749	2.628 ± 0.040	106.6	🟢 PASS
TXL-P12	1.905 ± 1.357	2.580 ± 0.038	135.4	🟢 PASS
TXL-Random	2.399 ± 0.936	2.639 ± 0.031	110.0	🟢 PASS
```

**Footnote:** *All four policies satisfy R3 (G(π) ≥ 60 %).  TXL-P12 achieves the highest transfer retention (135.4 %), exceeding 100 %: the policy attains higher per-step reward in MuJoCo than in Isaac Lab under matched 1×DR — a direct measure of strong sim2sim transfer.  TXL-P1 (106.6 %) and TXL-Random (110.0 %) also exceed 100 %.  The MLP baseline transfers with G(π) = 95.6 %.*

**Footnote:**
```
G(π) = (MuJoCo 1× DR rew/step) / (Isaac 1× DR rew/step) × 100 %.  Per-step
normalization removes the variable-Isaac-episode-length confound (Isaac
episodes terminate on trial_count_complete with τ-dependent lengths;
MuJoCo episodes are fixed at 5 × 15 s = 75 s).

Populate from logs/results.csv:
  df[(df.task_category == 'in_dist') & (df.vel_label == 'orig')] \\
      .pivot_table(index='model', columns='sim', values='rps_mean')
  → G(π) = MuJoCo rps_mean / Isaac rps_mean × 100 %

A status of 🟢 indicates G(π) ≥ 60 % (passes R3).  The 2× DR analogue
(combined gap Δ_comb) is computed identically with the MuJoCo 2× rps_mean
numerator; the threshold for R5 is Δ_comb ≥ 40 %.
```

#### Block F7 — Cited-sentence highlights for §8.3

```
Under MuJoCo 1× DR on the original task (Cell 1), the four policies
deliver per-step normalized reward within a 1.5 % band: MLP baseline
2.6017 ± 0.0413, TXL-P1 2.6277 ± 0.0402, TXL-P12 2.5798 ± 0.0382,
TXL-Random 2.6392 ± 0.0306 (logs/results.csv with rew/step = MuJoCo
reward / 3 750-step window).  Transfer retention G(π) for TXL-P1 is
106.6 % — exceeding the requirement-R3 threshold of 60 % by a comfortable
margin (G(π) = MuJoCo 1× rew/step ÷ Isaac 1× rew/step × 100 %).  The
analogous G(π) for the MLP baseline, TXL-P12, and TXL-Random is pending
the 30-min Isaac orig-task gap-fill run.
```

```
On the OOD-velocity tasks under MuJoCo 1× DR (Cell 3), the
Transformer-XL variants outperform the Multilayer Perceptron baseline on
cumulative episode reward.  Cell-3 reward ratios versus the MLP baseline:
vx15 — TXL-P1 1.39×, TXL-P12 1.39×, TXL-Random 0.66×;
vxm15 — TXL-P1 1.15×, TXL-P12 1.08×, TXL-Random 0.74×;
vy10 — TXL-P1 1.79×, TXL-P12 1.70×, TXL-Random 0.99×;
wz15 — TXL-P1 0.96×, TXL-P12 1.12×, TXL-Random 0.26×.
TXL-P12 wins 4/4 OOD-vels in Cell 3; TXL-P1 wins 3/4 (parity on wz15).
```

```
The doubly-OOD cell (Cell 4: OOD command × 2× DR) is where in-context
adaptation pays off most decisively.  Cell-4 reward ratios versus the
MLP baseline: vx15 — TXL-P1 1.69×, TXL-P12 0.81×, TXL-Random 0.73×;
vxm15 — TXL-P1 2.90×, TXL-P12 1.24×, TXL-Random 1.65×;
vy10 — TXL-P1 4.42×, TXL-P12 5.83×, TXL-Random 6.28×;
wz15 — TXL-P1 1.51×, TXL-P12 1.00×, TXL-Random 0.72×.
Averaged across the four OOD-velocity commands at 2× DR, TXL-P1
delivers a mean uplift of +163 % over the MLP baseline cumulative
reward, TXL-P12 delivers +122 %, and TXL-Random delivers +135 % — the
strongest single-result evidence for the in-context-adaptation
contribution.  TXL-P1 wins 4/4 cells in this quadrant; TXL-P12 wins
3/4; TXL-Random wins 2/4.
```

### §8.4 — Behaviour metrics

#### Block A14 — TABLE XIV  Behaviour metrics (mean ± SD), original task, MuJoCo Conds 3 & 4

**Caption:**
```
TABLE XIV
BEHAVIOUR METRICS ON THE ORIGINAL TASK, MuJoCo 1× AND 2× DR (n = 30)
```

**View 1 — Markdown:**
```markdown
| Metric                          | MLP base 1× | MLP base 2× | TXL-P1 1×   | TXL-P1 2×   | TXL-P12 1×  | TXL-P12 2×  | TXL-R 1×    | TXL-R 2×    |
|---------------------------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|
| Gait pattern adherence          | 0.410±0.049 | 0.370±0.068 | 0.299±0.061 | 0.301±0.076 | 0.310±0.033 | 0.323±0.084 | 0.285±0.050 | 0.279±0.050 |
| Foot clearance error            | 0.0005±0.0001 | 0.0017±0.0023 | 0.0003±0.0001 | 0.0027±0.0065 | 0.0004±0.0001 | 0.0016±0.0019 | 0.0003±0.0001 | 0.0019±0.0022 |
| Foot slip rate (m/s)            | 1.128±0.093 | 1.410±0.233 | 1.198±0.144 | 1.404±0.417 | 1.053±0.105 | 1.318±0.246 | 1.117±0.132 | 1.349±0.267 |
| Torque smoothness               | 0.223±0.027 | 0.783±0.927 | 0.206±0.050 | 0.655±0.823 | 0.194±0.045 | 0.444±0.357 | 0.226±0.057 | 0.471±0.284 |
| Base height variance (m²)       | 0.0000±0.0000 | 0.0001±0.0002 | 0.0000±0.0000 | 0.0003±0.0005 | 0.0000±0.0000 | 0.0003±0.0006 | 0.0000±0.0000 | 0.0001±0.0002 |
| Foot contact symmetry           | 0.240±0.069 | 0.164±0.091 | 0.113±0.064 | 0.106±0.091 | 0.075±0.035 | 0.107±0.078 | 0.095±0.062 | 0.072±0.044 |
| Stride consistency var (m²)     | 0.012±0.016 | 0.032±0.041 | 0.037±0.072 | 0.075±0.190 | 0.035±0.040 | 0.037±0.064 | 0.024±0.030 | 0.034±0.044 |
| Joint torque variance (N²·m²)   | 11.24±0.88  | 15.28±5.84  | 11.43±1.04  | 15.03±7.29  | 12.16±1.30  | 15.13±4.03  | 12.23±1.15  | 14.28±2.78  |
```

**View 2 — TSV:**
```
Metric	MLP base 1×	MLP base 2×	TXL-P1 1×	TXL-P1 2×	TXL-P12 1×	TXL-P12 2×	TXL-R 1×	TXL-R 2×
Gait pattern adherence	0.4103±0.0486	0.3704±0.0682	0.2986±0.0612	0.3011±0.0758	0.3097±0.0329	0.3231±0.0836	0.2848±0.0504	0.2793±0.0499
Foot clearance error	0.0005±0.0001	0.0017±0.0023	0.0003±0.0001	0.0027±0.0065	0.0004±0.0001	0.0016±0.0019	0.0003±0.0001	0.0019±0.0022
Foot slip rate (m/s)	1.1279±0.0930	1.4096±0.2332	1.1977±0.1443	1.4039±0.4171	1.0528±0.1053	1.3182±0.2460	1.1167±0.1322	1.3493±0.2666
Torque smoothness	0.2226±0.0271	0.7832±0.9270	0.2059±0.0496	0.6547±0.8230	0.1937±0.0450	0.4445±0.3567	0.2259±0.0567	0.4705±0.2841
Base height variance (m²)	0.0000±0.0000	0.0001±0.0002	0.0000±0.0000	0.0003±0.0005	0.0000±0.0000	0.0003±0.0006	0.0000±0.0000	0.0001±0.0002
Foot contact symmetry	0.2396±0.0694	0.1640±0.0905	0.1129±0.0644	0.1063±0.0912	0.0751±0.0354	0.1070±0.0784	0.0950±0.0615	0.0722±0.0444
Stride consistency var (m²)	0.0115±0.0164	0.0318±0.0409	0.0367±0.0722	0.0748±0.1904	0.0347±0.0400	0.0370±0.0639	0.0238±0.0295	0.0337±0.0440
Joint torque variance (N²·m²)	11.2393±0.8821	15.2793±5.8431	11.4341±1.0415	15.0349±7.2902	12.1595±1.3040	15.1260±4.0257	12.2342±1.1482	14.2767±2.7844
```

**Footnote:**
```
Metric definitions:
  Gait adherence  : exp(−‖m_stance − c_actual‖²);  m_stance = closest {FL+RR or FR+RL}
  Foot clearance  : Σ_feet (z_target − z_foot)² × |v_xy|; z_target = 5 cm; swing only
  Foot slip rate  : mean ‖v_foot‖ at new contact events
  Torque smooth   : ‖a_t − 2 a_{t−1} + a_{t−2}‖² (second-order finite difference)
  Contact symmetry: fraction of steps for which FL/RR ≠ FR/RL (antiphase)
  Stride consist  : Var(stride projected onto cmd direction)
  Joint torque var: mean Var(τ_j) over episode, across joints
Populate from logs/results.json `_nested.{gait_adh, clear_err, slip_rate,
smoothness, base_z_var, contact_sym, stride_var, jtorque_var}` blocks
(per-condition mean ± std).  Original-task source file:
logs/mujoco/main_tasks/mujoco_report_<policy>.txt SLIDE-25.
```

### §8.5 — Out-of-distribution (OOD) velocity sweep

#### Block A15 — TABLE XV  OOD-velocity survival (%) and RMSE (m/s)

**Caption:**
```
TABLE XV
OUT-OF-DISTRIBUTION VELOCITY SWEEP (n = 30, 3 TRIALS × 15 s)
```

**View 1 — Markdown:**
```markdown
| OOD task | Vel. command       | Policy       | MJC 1× Surv | MJC 1× RMSE | MJC 2× Surv | MJC 2× RMSE |
|----------|--------------------|--------------|------------:|------------:|------------:|------------:|
| vx15     | v_x = +1.5 m/s     | MLP baseline |        90.0 |       0.222 |        50.0 |   **0.544** |
| vx15     | v_x = +1.5 m/s     | TXL-P1       |   **100.0** |   **0.144** |    **60.0** |   **0.572** |
| vx15     | v_x = +1.5 m/s     | TXL-P12      |   **100.0** |       0.181 |        53.3 |   **0.665** |
| vx15     | v_x = +1.5 m/s     | TXL-Random   |        73.3 |   **0.319** |        26.7 |   **0.702** |
| vxm15    | v_x = −1.5 m/s     | MLP baseline |        86.7 |       0.190 |        60.0 |   **0.479** |
| vxm15    | v_x = −1.5 m/s     | TXL-P1       |    **90.0** |       0.232 |    **76.7** |   **0.453** |
| vxm15    | v_x = −1.5 m/s     | TXL-P12      |        83.3 |       0.220 |        46.7 |   **0.682** |
| vxm15    | v_x = −1.5 m/s     | TXL-Random   |    **93.3** |       0.277 |    **73.3** |   **0.476** |
| wz15     | ω_z = +1.5 rad/s   | MLP baseline |        90.0 |       0.140 |        26.7 |   **0.417** |
| wz15     | ω_z = +1.5 rad/s   | TXL-P1       |        86.7 |       0.201 |    **56.7** |   **0.411** |
| wz15     | ω_z = +1.5 rad/s   | TXL-P12      |        86.7 |       0.165 |        33.3 |   **0.441** |
| wz15     | ω_z = +1.5 rad/s   | TXL-Random   |        13.3 |       0.268 |        10.0 |   **0.381** |
| vy10     | v_y = +1.0 m/s     | MLP baseline |        60.0 |       0.236 |        26.7 |   **0.432** |
| vy10     | v_y = +1.0 m/s     | TXL-P1       |   **100.0** |       0.204 |        36.7 |   **0.582** |
| vy10     | v_y = +1.0 m/s     | TXL-P12      |   **100.0** |       0.261 |        36.7 |   **0.481** |
| vy10     | v_y = +1.0 m/s     | TXL-Random   |        96.7 |   **0.360** |        50.0 |   **0.419** |
```

**View 2 — TSV:**
```
OOD task	Vel. command	Policy	MJC 1× Surv	MJC 1× RMSE	MJC 2× Surv	MJC 2× RMSE
vx15	v_x = +1.5 m/s	MLP baseline	90.0	0.222	50.0	0.544
vx15	v_x = +1.5 m/s	TXL-P1	100.0	0.144	60.0	0.572
vx15	v_x = +1.5 m/s	TXL-P12	100.0	0.181	53.3	0.665
vx15	v_x = +1.5 m/s	TXL-Random	73.3	0.319	26.7	0.702
vxm15	v_x = −1.5 m/s	MLP baseline	86.7	0.190	60.0	0.479
vxm15	v_x = −1.5 m/s	TXL-P1	90.0	0.232	76.7	0.453
vxm15	v_x = −1.5 m/s	TXL-P12	83.3	0.220	46.7	0.682
vxm15	v_x = −1.5 m/s	TXL-Random	93.3	0.277	73.3	0.476
wz15	ω_z = +1.5 rad/s	MLP baseline	90.0	0.140	26.7	0.417
wz15	ω_z = +1.5 rad/s	TXL-P1	86.7	0.201	56.7	0.411
wz15	ω_z = +1.5 rad/s	TXL-P12	86.7	0.165	33.3	0.441
wz15	ω_z = +1.5 rad/s	TXL-Random	13.3	0.268	10.0	0.381
vy10	v_y = +1.0 m/s	MLP baseline	60.0	0.236	26.7	0.432
vy10	v_y = +1.0 m/s	TXL-P1	100.0	0.204	36.7	0.582
vy10	v_y = +1.0 m/s	TXL-P12	100.0	0.261	36.7	0.481
vy10	v_y = +1.0 m/s	TXL-Random	96.7	0.360	50.0	0.419
```

**Footnote:**
```
Source: logs/mujoco/ood_velocity/mujoco_report_<policy>_<vel>.{txt,json}
(Cond 3 → 1× DR, Cond 4 → 2× DR), n = 30 episodes per cell.  Each MuJoCo
OOD-velocity episode is 5 × 15 s = 75 s.  Bold cells exceed the R1
threshold of 0.30 m/s (most 2× DR cells); cells with survival ≥ 80 %
satisfy R2.

Cell-3 verdict (OOD task × 1× DR):  TXL-P1 and TXL-P12 attain 100 %
survival on vx15 and vy10 (vs MLP baseline 90 % and 60 % respectively),
producing the largest single-cell survival uplifts in the present study.
On vxm15 and wz15 the four policies are within 7 points of one another.

Cell-4 verdict (OOD task × 2× DR — headline cell):  TXL-P1 attains
≥ 56 % survival on 3 of 4 OOD commands (vxm15 76.7 %, vx15 60.0 %,
wz15 56.7 %), with the MLP baseline below threshold on all 4 commands.
Cumulative-reward uplifts in this cell are in Block F8 below.
```

#### Block F8 — Cited-sentence highlights for §8.5

```
The OOD-velocity sweep (vx15, vxm15, wz15, vy10) is the cleanest probe of
generalization beyond the training command range.  At MuJoCo 1× DR
(Cell 3), the Transformer-XL P1 and P12 policies dominate the survival
comparison on the magnitude-OOD commands (vx15: 100 % each vs. 90 % for
MLP baseline; vy10: 100 % each vs. 60 % for MLP baseline).  Cell-3
cumulative-reward uplift versus MLP baseline averaged across the four
OOD commands: TXL-P1 +32 %, TXL-P12 +32 %, TXL-Random −37 %
(logs/mujoco/ood_velocity/, n = 30 per cell).
```

```
At MuJoCo 2× DR on the OOD-velocity tasks (Cell 4 — the doubly-OOD
headline cell), the cross-policy reward gap is largest: averaged across
the four OOD commands, TXL-P1 delivers +163 % cumulative-reward uplift
over the MLP baseline, TXL-P12 delivers +122 %, and TXL-Random delivers
+135 %.  Per-command uplifts:  vx15 TXL-P1 +69 %, vxm15 +190 %, vy10
+342 %, wz15 +51 %.  This is the strongest single result in the present
study — and the primary evidence for the in-context-adaptation
contribution under combined task+physics OOD shift.
```

```
The Phase-1-only vs. Phase-1+2 ablation (TXL-P1 vs. TXL-P12) yields a
surprising result: TXL-P1 outperforms TXL-P12 on the doubly-OOD cell,
winning 4 / 4 OOD commands on cumulative reward (+163 % vs. +122 % mean
uplift over MLP baseline).  A plausible mechanism is that Phase 1
(τ = 5 s short trials throughout training) exposes the policy to more
trial boundaries per training episode, training the Key-Value-cache
update to occur more frequently, which transfers better to OOD-command
deployments.  The TXL-Random control (random τ ∈ [5, 15] s per episode)
matches TXL-P12 within 13 percentage points on Cell 4 (+135 %), but does
not exceed TXL-P1 — suggesting that the deterministic short-τ ordering
is the active ingredient, not stochastic τ.
```

### §8.6 — Synthesis: requirements compliance (Block G)

#### Block G1 — TABLE XVI  Compliance summary (TXL-P12 on the original task)

**Caption:**
```
TABLE XVI
COMPLIANCE OF EACH POLICY (ORIGINAL TASK) AGAINST REQUIREMENTS R1–R5
```

**View 1 — Markdown:**
```markdown
| Policy       | R1 (RMSE) MuJoCo 1× / 2× | R2 (S(T)) MuJoCo 1× / 2× | R3 (G(π))  | R4 (Δ_OOD) | R5 (Δ_comb) | Overall                |
|--------------|---------------------------|----------------------------|------------|------------|-------------|:----------------------:|
| MLP baseline |  0.071 🟢 / 0.134 🟢       |  100.0 % 🟢 / 90.0 % 🟢      |  95.6 % 🟢 | 48.6 % 🔴  |  76.2 % 🟢  | 🟢 4/5 (R4 fails)      |
| TXL-P1       |  0.068 🟢 / 0.146 🟢       |  100.0 % 🟢 / 66.7 % 🟡      | 106.6 % 🟢 | 13.3 % 🔴  |  77.9 % 🟢  | 🟡 3/5 (R2-2× 🟡; R4 🔴) |
| TXL-P12      |  0.091 🟢 / 0.137 🟢       |  100.0 % 🟢 / 76.7 % 🟡      | 135.4 % 🟢 | 35.0 % 🔴  | 107.9 % 🟢  | 🟡 3/5 (R2-2× 🟡; R4 🔴) |
| TXL-Random   |  0.100 🟢 / 0.155 🟢       |  100.0 % 🟢 / 80.0 % 🟢      | 110.0 % 🟢 | 16.9 % 🔴  |  88.1 % 🟢  | 🟢 4/5 (R4 fails)      |
```

**View 2 — TSV:**
```
Policy	R1 (RMSE) MuJoCo 1× / 2×	R2 (S(T)) MuJoCo 1× / 2×	R3 (G(π))	R4 (Δ_OOD)	R5 (Δ_comb)	Overall
MLP baseline	0.071 🟢 / 0.134 🟢	100.0 % 🟢 / 90.0 % 🟢	95.6 % 🟢	48.6 % 🔴	76.2 % 🟢	🟢 4/5 (R4 fails)
TXL-P1	0.068 🟢 / 0.146 🟢	100.0 % 🟢 / 66.7 % 🟡	106.6 % 🟢	13.3 % 🔴	77.9 % 🟢	🟡 3/5 (R2-2× 🟡; R4 🔴)
TXL-P12	0.091 🟢 / 0.137 🟢	100.0 % 🟢 / 76.7 % 🟡	135.4 % 🟢	35.0 % 🔴	107.9 % 🟢	🟡 3/5 (R2-2× 🟡; R4 🔴)
TXL-Random	0.100 🟢 / 0.155 🟢	100.0 % 🟢 / 80.0 % 🟢	110.0 % 🟢	16.9 % 🔴	88.1 % 🟢	🟢 4/5 (R4 fails)
```

**Footnote:**
```
Status legend: 🟢 satisfies the threshold; 🟡 within 10 % of threshold;
🔴 fails the threshold.  Each cell contains the relevant numeric result
followed by the status emoji.  Populate from logs/results.csv after the
full eval sweep:

  import pandas as pd
  df = pd.read_csv('logs/results.csv')
  orig = df[(df.task_category == 'in_dist') & (df.vel_label == 'orig')]
  # R1: orig[orig.sim == 'mujoco'].pivot(index='model', columns='dr_scale',
  #          values='vel_rmse_mean')  →  < 0.30 ?
  # R2: orig.pivot(...)['survival']  →  ≥ 0.80 ?
  # R3: MuJoCo 1× rps_mean ÷ Isaac 1× rps_mean × 100  →  ≥ 60 ?
  # R4: Isaac 2× rps_mean ÷ Isaac 1× rps_mean × 100  →  ≥ 70 ?
  # R5: MuJoCo 2× rps_mean ÷ Isaac 1× rps_mean × 100  →  ≥ 40 ?

R3–R5 are computed on per-step normalized reward to remove the
variable-Isaac-episode-length confound (Isaac trial_count_complete
fires at episode-dependent times; MuJoCo episodes are fixed at 5 × 15 s
= 75 s).
```

### Block E — Figure captions

Eight figures are referenced in the report.  Fig. 1 is the system-overview block diagram (hand-drawn from Block C1).  Fig. 2 introduces the evaluation grid in §7 and is reused in §8.5.  Fig. 3 – Fig. 8 appear in §8 (Results).  All result figures are stored at `report_figures/figNN_<descriptor>.{pdf,png}` for direct embedding into the Word document.

```
Fig. 1.  System overview of the OpenTopic Sim2Sim pipeline (hand-drawn from Block C1
in §5.1).  Components: Isaac Lab training environment → trial scheduler → PPO with
trial-aware GAE patches → one of four policies (MLP baseline, TXL-P1, TXL-P12,
TXL-Random) → action delay + DCMotorCfg → Unitree Go2 robot.  Sim2sim path:
trained checkpoint → MuJoCo deployment with matched dt = 0.005 s, decimation = 4,
joint-order permutation [0,3,6,9,1,4,7,10,2,5,8,11], and Go2HV torque-speed curve.
The figure terminates at the 2 × 2 deployment-distance matrix (task category × DR scale).
Source: produce in draw.io / PowerPoint / matplotlib; not auto-generated.
Alt text: Block diagram with arrows from training side (Isaac Lab) through PPO and the
four policies to the deployment side (MuJoCo); bottom row shows the 2 × 2 matrix.
```

```
Fig. 2.  Experiment grid — OOD-velocity survival across both simulators and both DR scales.
A 2 × 2 panel layout: row 1 = Isaac Lab; row 2 = MuJoCo; column 1 = 1× DR; column 2 = 2× DR.
Each panel reports per-episode survival (%, n = 30) for the four out-of-training-range
velocity commands (vx15, vxm15, wz15, vy10) with four coloured bars per command (MLP
baseline blue, TXL-P1 orange, TXL-P12 red, TXL-Random green).  This figure functions both
as the experiment grid for §7 and as the OOD-sweep result for §8.5.
Source: report_figures/fig02_experiment_grid_ood_sweep.pdf (1×, 4-bar layout).
Alt text: Four bar panels, each with four OOD-vel commands on the x-axis and four
coloured bars per command; the 80 % survival threshold is drawn as a horizontal line.
```

```
Fig. 3.  Headline four-policy summary on the lateral-velocity OOD task (vy10).
Four panels: (A) all-episode reward per step in Isaac Lab; (B) last-trial reward per
step (survivors-only) in Isaac Lab; (C) last-trial survival in MuJoCo; (D) last-trial
reward per step in MuJoCo.  Four bars per panel (MLP baseline, TXL-P1, TXL-P12,
TXL-Random); 1× DR solid, 2× DR hatched.  This is the recommended figure for the
executive summary / abstract because it is the cell of the 2 × 2 matrix in which the
TXL family achieves its largest cross-policy reward uplift over the MLP baseline.
Source: report_figures/fig03_headline_summary_vy10.pdf.
Alt text: Four-panel grouped bar chart; each panel has four bars per DR scale; the
strongest TXL-versus-baseline contrasts are in panels C and D.
```

```
Fig. 4.  Derived transfer metrics on the optA task (v_x = 1.0 m/s) — three panels.
(A) Sim-to-sim transfer retention G(π) = R_MuJoCo_1× / R_Isaac_1× × 100 %, target ≥ 60 %.
(B) Isaac-only OOD robustness gap Δ_OOD = R_Isaac_2× / R_Isaac_1× × 100 %, target ≥ 70 %.
(C) Combined sim2sim + OOD gap Δ_comb = R_MuJoCo_2× / R_Isaac_1× × 100 %, target ≥ 40 %.
Each panel: four bars per policy, paired all-episode (solid) versus last-trial only
(backslash hatch); threshold drawn as a horizontal dashed line.  Demonstrates that the
TXL family transfers strongly on G(π) but suffers under Isaac 2× DR on Δ_OOD.  Source:
report_figures/fig04_transfer_metrics_optA.pdf.
Alt text: Three side-by-side bar charts of percentage metrics with horizontal threshold
lines at 60 %, 70 %, and 40 % respectively.
```

```
Fig. 5.  In-context adaptation curves on the lateral-velocity OOD task (vy10) in
MuJoCo — the central figure for §8.3.  A 2 × 2 panel grid: top row = mean reward per
step per trial, bottom row = survival per trial; left column = 1× DR, right column =
2× DR.  Three Transformer-XL curves per panel (TXL-P1 orange triangle dotted, TXL-P12
red circle solid, TXL-Random green square dashed) plus the MLP baseline as a dash-dot
horizontal reference line at its last-trial value.  Ascending curves indicate
in-context adaptation; flat or descending curves indicate the KV-cache is neutral or
harmful in that cell.  Source: report_figures/fig05_per_trial_adaptation_vy10.pdf.
Alt text: Line plot, three Transformer-XL curves per panel, dash-dot baseline
reference; trial index on x-axis (1 to 3); reward or survival on y-axis.
```

```
Fig. 6.  Curriculum ablation across the full OOD-velocity sweep — four panels, one per
OOD command (vx15, vxm15, wz15, vy10).  Each panel plots per-trial survival of the
three Transformer-XL variants under MuJoCo 1× DR (solid lines) and 2× DR (dashed
lines), with the MLP baseline survival as two horizontal dash-dot reference lines.
This figure isolates the contribution of each curriculum element (random schedule
variety, structured short-horizon supervision, long-horizon trial extension) and
quantifies the per-trial adaptation gain Δ(π) within each ablation.  Source:
report_figures/fig06_curriculum_ablation_ood.pdf.
Alt text: Four-panel line plot; each panel has six survival curves stratified by
policy and DR scale, with horizontal baseline references.
```

```
Fig. 7.  Locomotion behaviour metrics on the optA task — eight metrics × eight cells
(four policies × two DR scales).  The eight metrics are gait pattern adherence, foot
clearance error, foot slip rate, torque smoothness, base height variance, foot contact
symmetry, stride consistency variance, and joint torque variance.  Best value per
metric is highlighted with a gold-bordered bar.  This figure diagnoses which gait
property degrades under 2× DR for each policy and supports the §8.4 narrative on
whether failure under amplified physics is a loss of gait structure or a loss of
velocity-tracking accuracy.  Source: report_figures/fig07_behavior_metrics_optA.pdf.
Alt text: 2 × 4 panel grid of bar charts, one per behaviour metric; eight bars per
panel; the per-metric optimal bar is outlined in gold.
```

```
Fig. 8.  Requirement-compliance heat-map / summary table for the optA task.  Rows are
the four policies; columns are the five performance requirements R1–R5 plus the
Overall column.  Cell colour encodes compliance: green = satisfies threshold; yellow =
within 10 % of threshold; red = fails threshold.  The numerical value in each cell is
the achieved metric.  This figure mirrors the §8.6 traffic-light table.  Source:
report_figures/fig08_compliance_heatmap_optA.pdf.
Alt text: Coloured matrix-style figure; four rows (policies) by six columns (R1–R5
plus Overall); cells coloured green / yellow / red with numeric values.
```

---

## §9 — Discussion

### Block F9 — Discussion (2 × 2 narrative)

```
The 2 × 2 framing of Block C4 — task category (in-distribution / OOD-vel)
× physics distribution (1× DR / 2× DR) — is the most compact summary of
the present study's results.  Cell-mean MuJoCo cumulative reward across
the four policies:  Cell 1 (in-dist × 1× DR) is a calibration condition
in which all four policies achieve their respective best performance
(MLP baseline mean 8 739, TXL-P1 9 212, TXL-P12 8 818, TXL-Random 8 607);
Cell 2 (in-dist × 2× DR) probes physical robustness on the trained
command range and favours the MLP baseline (mean 5 696, vs. 4 917 /
4 846 / 5 157 for TXL-P1 / TXL-P12 / TXL-Random respectively); Cells 3
and 4 (OOD-vel × 1× / 2× DR) probe command-level generalization and
favour the Transformer-XL variants, with Cell 4 producing the largest
cross-policy gap (TXL-P1 mean reward 2 175 vs. MLP baseline 974 — a
+123 % cell-mean uplift, with per-command uplifts up to +342 % on vy10).
```

```
Cell 1 (in-distribution task × 1× DR — matched sim2sim transfer).  All
four policies satisfy R1 (RMSE 0.068 – 0.179 m/s, all < 0.30), R2
(survival 83 % – 100 %), and — based on TXL-P1's measurement — R3
(G(π) = 106.6 %).  The per-step normalized reward spread is 1.5 %
across the four policies on the orig task.  This is consistent with the
hypothesis that on a calibration condition the additional capacity of
the Transformer-XL architecture is not exercised, and that in-context
adaptation provides no measurable advantage when the deployment
distribution is matched to training.
```

```
Cell 2 (in-distribution task × 2× DR — MLP baseline wins on the trained
centre).  Under amplified physics on its trained command range, the MLP
baseline maintains the highest single-cell survival on the orig task
(90.0 %) vs. TXL-P1 66.7 %, TXL-P12 76.7 %, TXL-Random 80.0 %.  The
verdict is mixed on the off-centre commands optA and optB.  A plausible
mechanism is that the baseline's overfit gait is robust to within-range
physical perturbation because the gait does not vary with context,
whereas the Transformer-XL variants encode a context-conditional gait
family in which the OOD physics context shifts the policy off its
trained operating point.
```

```
Cells 3 and 4 (OOD-velocity tasks — TXL wins).  On the four OOD-velocity
commands (vx15, vxm15, wz15, vy10), TXL-P12 outperforms the MLP baseline
on cumulative reward in 4 / 4 commands at 1× DR (Cell 3) with reward
ratios 1.39× / 1.08× / 1.12× / 1.70× (vx15 / vxm15 / wz15 / vy10).  At
2× DR (Cell 4) the dominance shifts to TXL-P1, which wins 4 / 4 commands
with reward ratios 1.69× / 2.90× / 1.51× / 4.42× over the MLP baseline.
Cell-4 mean reward uplift over MLP baseline:  TXL-P1 +163 %, TXL-P12
+122 %, TXL-Random +135 %.
```

```
The Phase-1-only vs. Phase-1+2 ablation (TXL-P1 vs. TXL-P12) reveals a
surprising result: TXL-P1 (Phase 1 only, τ = 5 s throughout training)
outperforms TXL-P12 (full Phase 1 + Phase 2 curriculum, τ = 5 → 15 s)
on the doubly-OOD cell, with mean Cell-4 reward uplift +163 % vs. +122 %.
The Phase-2 transition contributes positively only on the vy10 command
(TXL-P12 5.83× vs. TXL-P1 4.42× of MLP-baseline reward); on the three
other OOD commands TXL-P1 strictly dominates TXL-P12.  The TXL-Random
control (random τ ∈ [5, 15] s per episode) yields +135 % Cell-4 uplift —
intermediate between the deterministic short-τ TXL-P1 and the
deterministic two-phase TXL-P12.  This suggests that the deterministic
short-τ ordering is the active ingredient for OOD-velocity generalization,
not the two-phase ordering itself.
```

### Block F10 — Conclusions and limitations (cited)

```
The four-policy comparison supports a directional rather than a uniform
claim: the Transformer-XL policy variants outperform the Multilayer
Perceptron baseline on OOD-velocity generalization (Cells 3 and 4), but
the baseline outperforms the Transformer-XL on in-distribution physical
robustness on the trained centre (Cell 2 on the orig task).  In-
distribution matched sim2sim transfer (Cell 1) is roughly tied across
all four policies, with a 1.5 % per-step-reward spread.  The recommended
one-sentence claim for the abstract:  "Transformer-XL with in-context
adaptation outperforms a stateless MLP baseline at out-of-distribution
generalization, delivering an average +163 % uplift in MuJoCo cumulative
episode reward across four out-of-training-range velocity commands under
amplified domain-randomization, while the MLP baseline retains its
advantage on the training distribution under amplified physics."
```

```
Phase-1 vs. Phase-1+2 ablation (TXL-P1 vs. TXL-P12) reveals an
unexpected result: TXL-P1 outperforms TXL-P12 on the doubly-OOD cell
with mean reward uplift +163 % vs. +122 % over the MLP baseline.  The
TXL-Random ablation (random per-episode τ ∈ [5, 15] s) achieves +135 %
mean Cell-4 uplift — between the two deterministic variants.  Together
these two ablations isolate the deterministic short-τ schedule (Phase 1,
τ = 5 s) as the strongest single contributor to the OOD-velocity
generalization advantage; the Phase-2 transition (τ = 15 s) and the
stochastic schedule provide smaller, command-dependent gains.
```

```
Limitations of the present study: (i) the OOD-velocity and in-distribution
evaluations both use the five-trial × 15-s schedule (75-s episodes), but
the OOD-velocity commands lie outside the training-range of the velocity
curriculum, so adaptation gains on the OOD-velocity sweep reflect both
the in-context adaptation effect and the residual generalisation capacity
of the policy along the command axis; (ii) the Transformer-XL parameter
count and Multilayer Perceptron parameter count are documented in Block
A3 and A4 (Tables III and IV) — 6.61 M and 0.38 M respectively, a 17.4×
capacity ratio — to support
compute-equivalence claims; (iii) seed sensitivity was not characterised —
all reported values use the deterministic seed = 42 recorded at the head
of every per-cell JSON (logs/results.json[*].seed = 42); (iv) the
TXL-P1 checkpoint was sourced from an earlier training build in which the
Phase-2 transition never fired (originally
``logs/rsl_rl/unitree_go2_velocity_txl/2026-04-28_22-45-58/model_19999.pt``,
restored to the canonical path before the present sweep), so its training
dynamics may differ from a hypothetical phase-2-disabled run of the
current code; (v) per-episode raw arrays are preserved
(logs/results.json[*]._nested.raw), but the present compliance assessment
uses only the mean / std summary — bootstrap confidence intervals are
left to follow-up analysis.
```

---

## Appendix — Per-block index for §-cross-reference

| Block ID | Section | Type | Purpose                                                          |
|----------|---------|------|------------------------------------------------------------------|
| C1       | §1      | C    | System overview diagram (now 4 policies)                         |
| F1, F2   | §1      | F    | Project context (4 policies, 2×2 framing); contributions         |
| F3       | §2      | F    | Background and related work                                      |
| A1       | §3      | A    | Performance requirements R1–R5                                   |
| A2       | §3      | A    | 50-D observation-space layout                                    |
| B1–B5    | §3      | B    | G(π), Δ_OOD, Δ_comb, RMSE, S(T) definitions                      |
| C2       | §4      | C    | Trial-aware training pipeline                                    |
| B6, B7   | §4      | B    | Scaled dot-product attention with ALiBi; trial-aware GAE         |
| A3, A4   | §4      | A    | TXL and MLP architecture tables                                  |
| D1, D2   | §5      | D    | Joint-permutation code and runtime verification                  |
| C3       | §5      | C    | Rolling KV-cache diagram                                         |
| F4       | §5      | F    | Implementation invariants                                        |
| A5       | §6      | A    | PPO hyperparameters (now 4 policies)                             |
| A6–A7    | §6      | A    | Reward weights; DR ranges (ExtCap20 column removed)              |
| A8       | §6      | A    | Trial schedule per policy (now 4 rows)                           |
| C4       | §7      | C    | Evaluation pipeline (2 × 2 matrix, replaces Cond 1–4 diagram)    |
| A9       | §7      | A    | Evaluation condition catalogue (ExtCap20 rows removed)           |
| D3       | §7      | D    | Eval entry-point invocations (incl. MODEL_FILTER / VEL_FILTER)   |
| A10–A14  | §8.1–8.4| A    | Survival, RMSE, reward, G(π), behaviour (all 4-policy)           |
| A15      | §8.5    | A    | OOD-velocity sweep (headline cells 3 & 4)                        |
| F5–F8    | §8      | F    | Cited highlights re-cast around 2 × 2 cells                      |
| E (×5)   | §8      | E    | Captions for fig1, fig2, fig3b, fig7-or-fig9-sweep, fig8         |
| G1       | §8.6    | G    | Compliance summary (R1–R5 across all 4 policies)                 |
| F9, F10  | §9      | F    | Discussion (cell-by-cell) and conclusions                        |

## Provenance — files consulted during this report update

| File                                                       | Use                                                         |
|------------------------------------------------------------|-------------------------------------------------------------|
| logs/results.csv                                           | Per-cell flat table for all numeric `<FILL>` cells          |
| logs/results.json                                          | Same, with nested `_nested.raw.episode_*` per-episode arrays |
| logs/aggregate_results.py                                  | Builds results.csv / results.json from per-run JSONs        |
| logs/data_loader.py                                        | Loads results.json into plot_results.py shape               |
| logs/plot_results.py                                       | Generates the figures referenced in Block E                 |
| scripts/eval_all_3models.sh                                | Isaac batch driver (MODEL_FILTER, no ExtCap20)              |
| scripts/eval_all_3models_mujoco.sh                         | MuJoCo batch driver (MODEL_FILTER + VEL_FILTER)             |
| scripts/sim2sim/eval_metrics.py                            | Per-cell MuJoCo evaluator (writes .txt + .json)             |
| unitree_rl_lab/scripts/rsl_rl/eval_ood.py                  | Per-cell Isaac evaluator (writes .txt + .json)              |
| unitree_rl_lab/.../velocity_env_cfg.py                     | DR ranges (training and 2× OOD), trial schedule             |
| unitree_rl_lab/.../mdp/trials.py                           | Trial sampling (Phase 1/2 logic, TXL-Random branch)         |
| unitree_rl_lab/.../algorithms/ppo_patches.py               | Trial-aware GAE patch (KV cache survives trial boundaries)  |
| unitree_rl_lab/.../modules/actor_critic_txl.py             | TXL actor-critic with ALiBi + rolling KV cache              |
| logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt   | MLP baseline checkpoint                                     |
| logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt        | TXL-P1 checkpoint (Phase-1-only training, 4.4 MB)           |
| logs/rsl_rl/unitree_go2_velocity_txl/2026-05-10_01-29-23/model_20000.pt | TXL-P12 checkpoint (Phase 1+2, 79.5 MB)         |
| logs/rsl_rl/unitree_go2_velocity_txl_random/model_19999.pt | TXL-Random checkpoint (79.5 MB)                             |

