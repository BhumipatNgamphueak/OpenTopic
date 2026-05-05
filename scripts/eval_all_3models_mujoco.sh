#!/usr/bin/env bash
# eval_all_3models_mujoco.sh — 3-model × 3-condition MuJoCo sim2sim evaluation
#
# Models  : Baseline, TXL, TXL-Random
# Conditions per model:
#   1x    : training DR (dr_scale=1.0)
#   2x    : full 2× OOD (dr_scale=2.0)
#   2x_ec : 2× OOD with ext_force capped at ±20 N  [--ext_force_cap_n 20]
#           → all other DR at 2×; isolates ext_force contribution
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_all_3models_mujoco.sh [num_episodes] [num_trials]
#
# Output: one report per model in logs/mujoco_report_<model>.txt

set -e

NUM_EPS=${1:-30}
NUM_TRIALS=${2:-5}
TRIAL_LEN=15.0
SEED=42

BASELINE_CKPT="logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt"
TXL_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt"
TXLR_CKPT="logs/rsl_rl/unitree_go2_velocity_txl_random/model_19999.pt"

EVAL="scripts/sim2sim/eval_metrics.py"

echo "============================================================"
echo "  MuJoCo 3-Model Sim2Sim Eval"
echo "  episodes=${NUM_EPS}  trials(TXL)=${NUM_TRIALS}  trial_len=${TRIAL_LEN}s"
echo "============================================================"

mkdir -p logs

# ── Baseline ──────────────────────────────────────────────────────────────────
echo ""
echo "--- Baseline: 1x + 2x OOD + 2x OOD ExtCap20 ---"
python scripts/sim2sim/eval_metrics.py \
    --baseline_ckpt "${BASELINE_CKPT}" \
    --num_episodes  "${NUM_EPS}" \
    --num_trials    "${NUM_TRIALS}" \
    --trial_length_s "${TRIAL_LEN}" \
    --seed "${SEED}" \
    --output logs/mujoco_report_baseline.txt

echo ""
echo "--- Baseline: 2x OOD ExtCap20 (ext_force ±20N only) ---"
python scripts/sim2sim/eval_metrics.py \
    --baseline_ckpt "${BASELINE_CKPT}" \
    --num_episodes  "${NUM_EPS}" \
    --num_trials    "${NUM_TRIALS}" \
    --trial_length_s "${TRIAL_LEN}" \
    --ext_force_cap_n 20.0 \
    --seed "${SEED}" \
    --output logs/mujoco_report_baseline_2x_ec.txt

# ── TXL ───────────────────────────────────────────────────────────────────────
echo ""
echo "--- TXL: 1x + 2x OOD + 2x OOD ExtCap20 ---"
python scripts/sim2sim/eval_metrics.py \
    --baseline_ckpt "${BASELINE_CKPT}" \
    --txl_ckpt      "${TXL_CKPT}" \
    --num_episodes  "${NUM_EPS}" \
    --num_trials    "${NUM_TRIALS}" \
    --trial_length_s "${TRIAL_LEN}" \
    --seed "${SEED}" \
    --output logs/mujoco_report_txl.txt

echo ""
echo "--- TXL: 2x OOD ExtCap20 (ext_force ±20N only) ---"
python scripts/sim2sim/eval_metrics.py \
    --baseline_ckpt "${BASELINE_CKPT}" \
    --txl_ckpt      "${TXL_CKPT}" \
    --num_episodes  "${NUM_EPS}" \
    --num_trials    "${NUM_TRIALS}" \
    --trial_length_s "${TRIAL_LEN}" \
    --ext_force_cap_n 20.0 \
    --seed "${SEED}" \
    --output logs/mujoco_report_txl_2x_ec.txt

# ── TXL-Random ────────────────────────────────────────────────────────────────
echo ""
echo "--- TXL-Random: 1x + 2x OOD + 2x OOD ExtCap20 ---"
python scripts/sim2sim/eval_metrics.py \
    --baseline_ckpt "${BASELINE_CKPT}" \
    --txl_ckpt      "${TXLR_CKPT}" \
    --num_episodes  "${NUM_EPS}" \
    --num_trials    "${NUM_TRIALS}" \
    --trial_length_s "${TRIAL_LEN}" \
    --seed "${SEED}" \
    --output logs/mujoco_report_txlr.txt

echo ""
echo "--- TXL-Random: 2x OOD ExtCap20 (ext_force ±20N only) ---"
python scripts/sim2sim/eval_metrics.py \
    --baseline_ckpt "${BASELINE_CKPT}" \
    --txl_ckpt      "${TXLR_CKPT}" \
    --num_episodes  "${NUM_EPS}" \
    --num_trials    "${NUM_TRIALS}" \
    --trial_length_s "${TRIAL_LEN}" \
    --ext_force_cap_n 20.0 \
    --seed "${SEED}" \
    --output logs/mujoco_report_txlr_2x_ec.txt

echo ""
echo "============================================================"
echo "  MuJoCo reports saved to logs/mujoco_report_*.txt"
echo "  Conditions:"
echo "    1x    = training DR  (dr_scale=1.0)"
echo "    2x    = full 2x OOD  (dr_scale=2.0)"
echo "    2x_ec = 2x OOD, ext_force ±20N (ExtCap20)"
echo "============================================================"
