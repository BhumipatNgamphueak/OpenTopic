#!/usr/bin/env bash
# eval_all_3models.sh — 3-model × 3-condition Isaac Lab evaluation
#
# Models  : Baseline, TXL, TXL-Random
# Conditions per model:
#   1x    : training DR range
#   2x    : full 2× OOD (friction×2, mass×2, ext_force ±40N, push ±1m/s, ...)
#   2x_ec : 2× OOD with ext_force capped at ±20N (same as training)
#           → isolates how much the larger force alone costs
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_all_3models.sh [num_episodes] [num_envs]
#
# Output: logs/isaac_eval_3models.txt

set -e

NUM_EPS=${1:-30}
NUM_ENVS=${2:-20}
SEED=42

BASELINE_CKPT="logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt"
TXL_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt"
TXLR_CKPT="logs/rsl_rl/unitree_go2_velocity_txl_random/model_19999.pt"
EVAL_SCRIPT="unitree_rl_lab/scripts/rsl_rl/eval_ood.py"
OUT="logs/isaac_eval_3models.txt"

echo "============================================================"
echo "  Isaac Lab 3-Model Eval"
echo "  episodes=${NUM_EPS}  envs=${NUM_ENVS}"
echo "  Baseline   ckpt: ${BASELINE_CKPT}"
echo "  TXL        ckpt: ${TXL_CKPT}"
echo "  TXL-Random ckpt: ${TXLR_CKPT}"
echo "============================================================"

mkdir -p logs
> "$OUT"

run_cond() {
    local label="$1"
    local task="$2"
    local ckpt="$3"
    local out_file="logs/isaac_${label}.txt"

    echo ""
    echo "------------------------------------------------------------"
    echo "  Running: ${label}  (task=${task})"
    echo "------------------------------------------------------------"

    python -u "${EVAL_SCRIPT}" \
        --task "${task}" \
        --checkpoint "${ckpt}" \
        --num_envs "${NUM_ENVS}" \
        --num_episodes "${NUM_EPS}" \
        --headless \
        2>&1 | tee "${out_file}"

    CUM_LINE=$(grep   "Cum. reward"    "${out_file}" | tail -1)
    RPS_LINE=$(grep   "Cum. rew/step"  "${out_file}" | tail -1)
    LAST_LINE=$(grep  "Last-trial r/s" "${out_file}" | tail -1)
    COND_LINE=$(grep  "Cond. last r/s" "${out_file}" | tail -1)
    echo "${label} CUM    : ${CUM_LINE}"  >> "$OUT"
    echo "${label} RPS    : ${RPS_LINE}"  >> "$OUT"
    echo "${label} LAST   : ${LAST_LINE}" >> "$OUT"
    echo "${label} COND   : ${COND_LINE}" >> "$OUT"
    echo "  >> ${label} CUM  : ${CUM_LINE}"
    echo "  >> ${label} RPS  : ${RPS_LINE}"
    echo "  >> ${label} LAST : ${LAST_LINE}"
    echo "  >> ${label} COND : ${COND_LINE}"
}

# ── Baseline ──────────────────────────────────────────────────────────────────
run_cond "baseline_1x"    "Unitree-Go2-Velocity-Baseline"               "${BASELINE_CKPT}"
run_cond "baseline_2x"    "Unitree-Go2-Velocity-Baseline-OOD-2x"        "${BASELINE_CKPT}"
run_cond "baseline_2x_ec" "Unitree-Go2-Velocity-Baseline-OOD-2x-ExtCap20" "${BASELINE_CKPT}"

# ── TXL ───────────────────────────────────────────────────────────────────────
run_cond "txl_1x"    "Unitree-Go2-Velocity-TXL"               "${TXL_CKPT}"
run_cond "txl_2x"    "Unitree-Go2-Velocity-TXL-OOD-2x"        "${TXL_CKPT}"
run_cond "txl_2x_ec" "Unitree-Go2-Velocity-TXL-OOD-2x-ExtCap20" "${TXL_CKPT}"

# ── TXL-Random ────────────────────────────────────────────────────────────────
run_cond "txlr_1x"    "Unitree-Go2-Velocity-TXL-Random"               "${TXLR_CKPT}"
run_cond "txlr_2x"    "Unitree-Go2-Velocity-TXL-Random-OOD-2x"        "${TXLR_CKPT}"
run_cond "txlr_2x_ec" "Unitree-Go2-Velocity-TXL-Random-OOD-2x-ExtCap20" "${TXLR_CKPT}"

echo ""
echo "============================================================"
echo "  ISAAC LAB 3-MODEL RESULTS SUMMARY"
echo "  (ec = ExtCap20: 2x OOD but ext_force ±20 N, training level)"
echo "============================================================"
cat "$OUT"
echo "============================================================"
echo "  Full results saved to: ${OUT}"
