# `logs/` — Layout Guide

Everything produced by training, evaluation, aggregation, and plotting lives
under this folder. Below is what each top-level entry contains and how the
pieces fit together.

```
logs/
├── README.md              ← this file
├── _scripts/              ← all analysis / plotting Python scripts
├── _archive/              ← deprecated / superseded outputs (kept for reference)
├── rsl_rl/                ← TRAINING — checkpoints + tensorboard event files
├── isaac/                 ← EVAL — Isaac Lab raw JSONs
├── mujoco/                ← EVAL — MuJoCo random-trial-schedule JSONs
├── mujoco_fixed9/         ← EVAL — MuJoCo fixed-9-trial JSONs (gold standard)
├── figures/               ← rendered PDF / PNG figures (per-task subdirs)
├── results.csv            ← AGGREGATED — flat table, one row per (sim, model, vel, dr) cell
└── results.json           ← AGGREGATED — same data, with nested per-trial fields
```

---

## `rsl_rl/` — Training output

One folder per experiment, then one timestamped subfolder per `train.py` invocation:

```
rsl_rl/
├── unitree_go2_velocity_baseline/<YYYY-MM-DD_HH-MM-SS>/
├── unitree_go2_velocity_txl/        ← canonical TXL (Phase 1 + Phase 2)
├── unitree_go2_velocity_txl_random/ ← TXL with τ ∼ U(5, 15)
├── unitree_go2_velocity_txl_hard/   ← TXL with wider DR + rough terrain
└── unitree_go2_velocity_txl_cpf/    ← TXL with Continue-Past-Fall training (new)
```

Inside each timestamped folder:
- `events.out.tfevents.*` — TensorBoard scalars (reward, loss, episode length)
- `model_*.pt` — checkpoint at every `save_interval` (200 iters for TXL variants)
- `params/` — full config snapshot from the launch
- `git/` — git diff at launch (for reproducibility)

The canonical "final" checkpoint is `model_19999.pt` for TXL variants
(20 000 iters total), `model_14800.pt` for TXL-Hard.

---

## `isaac/` and `mujoco/` — Evaluation JSONs

| Folder | Eval setup | What's inside |
|---|---|---|
| `isaac/main_tasks/`, `isaac/ood_velocity/` | Isaac Lab `eval_ood.py` | One JSON per `(model, dr_scale, velocity)` cell |
| `mujoco/main_tasks/`, `mujoco/ood_velocity/` | MuJoCo `eval_metrics.py` with **random** trial schedule | Same, but 30 episodes per condition × num_trials sampled per episode |
| `mujoco_fixed9/` | MuJoCo `eval_metrics.py` with **fixed 9 trials**, continue-past-fall | N = 30 at every trial slot — no survivor bias, no sampling shrinkage |
| `isaac/rough_field/`, `isaac/rough_field_2to5cm/` | Rough-terrain Isaac eval | Same JSON schema, terrain-stressed |

Each JSON has the schema:
```
{
  "vel_cmd": [vx, vy, vyaw],
  "num_episodes": 30,
  "num_trials": <fixed or 0 if random>,
  "random_trial_schedule": <bool>,
  "trial_length_s_range": <[lo, hi] or null>,
  "conditions": {
    "baseline_1x": {survival_rate, reward: {mean, std}, ..., raw: {trial_rewards, ..., trial_n_steps}},
    "baseline_2x": ...,
    "txl_1x":      ...,
    "txl_2x":      ...,
  }
}
```

---

## `_scripts/` — Analysis & plotting tools

Run all of these from the **repo root** (`/home/drl-68/OpenTopic/`):

```bash
# 1. Aggregate eval JSONs → flat CSV + nested JSON
python logs/_scripts/aggregate_results.py
   ↳ writes logs/results.csv  and  logs/results.json

# 2. Render the standard 8-figures-per-task set (uses results.json)
python logs/_scripts/plot_results.py
   ↳ writes logs/figures/task_<vel>/fig1…fig8.{pdf,png}

# 3. Render the fixed-9-trial figures (uses logs/mujoco_fixed9/*.json directly)
python logs/_scripts/plot_fixed9.py
python logs/_scripts/plot_recovery_grid.py
   ↳ writes logs/figures/fixed9/*.{pdf,png}
```

`data_loader.py` is a helper used by `plot_results.py` — it bridges the
flat `results.json` schema to the per-task data dicts the plotter expects.

---

## `figures/` — Rendered outputs

One subfolder per task variant; each contains the full set of `fig1`–`fig8`
figures plus the `fig9`/`fig10` cross-vel sweep where applicable:

```
figures/
├── task_original_vx0.5_wz0.0/      ← in-dist, the canonical task
├── task_optionA_vx1.0_wz0.0/       ← in-dist, faster forward
├── task_optionB_vx0.5_wz1.0/       ← in-dist, forward + max turn
├── task_vx15/                       ← OOD forward (vx = 1.5)
├── task_vxm15/                      ← OOD backward (vx = -1.5)
├── task_wz15/                       ← OOD yaw (wz = 1.5)
├── task_vy10/                       ← OOD lateral (vy = 1.0) — headline cell
├── task_ood_velocity_sweep/         ← cross-vel sweep (fig9, fig10)
└── fixed9/                          ← fixed-9-trial gold-standard figures
```

Each `figN` shows:
- `fig1` — Isaac reward comparison (per task)
- `fig2` — MuJoCo reward + survival
- `fig3` — Isaac in-context adaptation curves
- `fig3b` — MuJoCo in-context adaptation curves (with marker∝√n, ±SE)
- `fig3c` — MuJoCo conditional adaptation (eps with num_trials ≥ 8)
- `fig3d_<model>` — Per-episode-length decomposition (1 per TXL variant)
- `fig4` — Derived metrics (in-dist vs OOD gaps)
- `fig5` — Task-success summary
- `fig6` — Behavior metrics (gait, clearance, slip)
- `fig7` — OOD-gap heatmap
- `fig8` — Three-model summary

The `fixed9/` figures (`mujoco_fixed9_*_recovery_grid.{pdf,png}`) are the
methodologically cleanest evidence of in-context adaptation: per-episode
trial timelines with `✗` / `✓` per trial and gold arrows on `fail → alive`
recoveries.

---

## `_archive/` — Deprecated outputs

Kept for traceability / comparison, but **not** read by any active script:

| Folder | What it is |
|---|---|
| `broken_txl_p1/` | An early TXL-P1 run that had a buggy phase transition |
| `legacy_txl/` | Pre-Isaac-alignment TXL eval JSONs |
| `legacy_typos/` | Files with naming typos that were renamed/regenerated |
| `legacy_reports/` | Loose `.txt` summary files that lived at logs/ top level |
| `isaac_extcap20/` | An old Isaac ext-force-cap = 20 N ablation |

Safe to `rm -rf logs/_archive/` if disk space matters (≈ 2 MB total) and you
trust the live data is correct.

---

## Where the policies were trained from / evaluated against

| Model | Training task | Checkpoint reference |
|---|---|---|
| **Baseline (MLP)** | `Unitree-Go2-Velocity-Baseline` | `rsl_rl/unitree_go2_velocity_baseline/model_19999.pt` |
| **TXL-P1** (Phase-1-only) | `Unitree-Go2-Velocity-TXL` (early stop) | `rsl_rl/unitree_go2_velocity_txl/model_19999.pt` |
| **TXL-P12** (canonical) | `Unitree-Go2-Velocity-TXL` | `rsl_rl/unitree_go2_velocity_txl/2026-05-10_01-29-23/model_20000.pt` |
| **TXL-Random** | `Unitree-Go2-Velocity-TXL-Random` | `rsl_rl/unitree_go2_velocity_txl_random/model_19999.pt` |
| **TXL-CPF** (new) | `Unitree-Go2-Velocity-TXL-CPF` | `rsl_rl/unitree_go2_velocity_txl_cpf/<ts>/model_19999.pt` (training in progress) |

DR ranges and training command-velocity envelope are documented in the env
config: `unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py`.
