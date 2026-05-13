#!/usr/bin/env bash
# eval_4models_rough.sh — 4-model rough-field comparison (Isaac Lab).
#
# Terrain : 5×4 tiles × 8×8 m each, ~2–5 cm random bumps (ROUGH_FIELD_CFG).
# DR      : training-distribution (1×). Only the terrain differs.
# Vel cmd : vx=0.5 (default — pass argv to override).
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_4models_rough.sh [num_episodes] [num_envs] [vel_x]
#
# Output: logs/isaac/rough_field/isaac_rough_<model>.txt
#         logs/isaac/rough_field/eval_summary.txt

set -e

NUM_EPS=${1:-30}
NUM_ENVS=${2:-20}
VEL_X=${3:-0.5}
SEED=42

BASELINE_CKPT="logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt"
TXL_OLD_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/2026-05-09_14-33-22/model_14800.pt"
TXLR_CKPT="logs/rsl_rl/unitree_go2_velocity_txl_random/model_19999.pt"
TXL_NEW_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/2026-05-10_01-29-23/model_20000.pt"

EVAL_SCRIPT="unitree_rl_lab/scripts/rsl_rl/eval_ood.py"
OUT="logs/isaac/rough_field/eval_summary.txt"

echo "============================================================"
echo "  Isaac Lab Rough-Field 4-Model Eval"
echo "  episodes=${NUM_EPS}  envs=${NUM_ENVS}  vel_x=${VEL_X}"
echo "  Baseline ckpt   : ${BASELINE_CKPT}"
echo "  TXL old ckpt    : ${TXL_OLD_CKPT}"
echo "  TXL-Random ckpt : ${TXLR_CKPT}"
echo "  TXL new ckpt    : ${TXL_NEW_CKPT}"
echo "============================================================"

mkdir -p logs/isaac/rough_field
> "$OUT"

run_cond() {
    local label="$1"
    local task="$2"
    local ckpt="$3"
    local out_file="logs/isaac/rough_field/isaac_rough_${label}.txt"

    echo ""
    echo "------------------------------------------------------------"
    echo "  Running: ${label}  (task=${task})"
    echo "------------------------------------------------------------"

    python -u "${EVAL_SCRIPT}" \
        --task "${task}" \
        --checkpoint "${ckpt}" \
        --num_envs "${NUM_ENVS}" \
        --num_episodes "${NUM_EPS}" \
        --vel_x   "${VEL_X}" \
        --vel_y   0.0 \
        --vel_yaw 0.0 \
        --headless \
        2>&1 | tee "${out_file}"

    CUM_LINE=$(grep   "Cum. reward"    "${out_file}" | tail -1)
    SR_LINE=$(grep    "Success rate"   "${out_file}" | tail -1)
    LIN_LINE=$(grep   "Lin vel track"  "${out_file}" | tail -1)
    echo "${label} SR   : ${SR_LINE}"  >> "$OUT"
    echo "${label} CUM  : ${CUM_LINE}" >> "$OUT"
    echo "${label} LIN  : ${LIN_LINE}" >> "$OUT"
    echo "  >> ${label}"
    echo "      ${SR_LINE}"
    echo "      ${CUM_LINE}"
}

run_cond "baseline" "Unitree-Go2-Velocity-Baseline-RoughField"   "${BASELINE_CKPT}"
run_cond "txl_old"  "Unitree-Go2-Velocity-TXL-RoughField"        "${TXL_OLD_CKPT}"
run_cond "txlr"     "Unitree-Go2-Velocity-TXL-Random-RoughField" "${TXLR_CKPT}"
run_cond "txl_new"  "Unitree-Go2-Velocity-TXL-RoughField"        "${TXL_NEW_CKPT}"

echo ""
echo "============================================================"
echo "  ROUGH-FIELD 4-MODEL RESULTS"
echo "============================================================"
cat "$OUT"
echo "============================================================"
echo "  Full results in logs/isaac/rough_field/"
