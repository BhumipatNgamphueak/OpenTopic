#!/usr/bin/env bash
# eval_isaac_all.sh — Run all 4 Isaac Lab conditions and print cumulative rewards.
#
# 4 conditions (same DR ranges as MuJoCo eval_metrics.py):
#   Cond 1: Baseline  1×DR  (training range)
#   Cond 2: Baseline  2×DR  (OOD — matches RobotBaselineOODEnvCfg-2x)
#   Cond 3: TXL       1×DR  (training range)
#   Cond 4: TXL       2×DR  (OOD — matches RobotOODEvalEnvCfg-2x)
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_isaac_all.sh [num_episodes] [num_envs]
#
# Output: logs/isaac_eval_results.txt  (cumulative rewards to plug into MuJoCo report)

set -e

NUM_EPS=${1:-30}
NUM_ENVS=${2:-50}
SEED=42

BASELINE_CKPT="logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt"
TXL_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt"
EVAL_SCRIPT="unitree_rl_lab/scripts/rsl_rl/eval_ood.py"
OUT="logs/isaac_eval_results.txt"

echo "============================================================"
echo "  Isaac Lab 4-Condition Eval"
echo "  episodes=${NUM_EPS}  envs=${NUM_ENVS}"
echo "  Baseline ckpt: ${BASELINE_CKPT}"
echo "  TXL ckpt:      ${TXL_CKPT}"
echo "============================================================"

mkdir -p logs

> "$OUT"   # clear output file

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

    # Extract cumulative reward line
    REWARD_LINE=$(grep "Cum. reward" "${out_file}" | tail -1)
    echo "${label}: ${REWARD_LINE}" >> "$OUT"
    echo ""
    echo "  >> ${label}: ${REWARD_LINE}"
}

run_cond "baseline_1x"  "Unitree-Go2-Velocity-Baseline"          "${BASELINE_CKPT}"
run_cond "baseline_2x"  "Unitree-Go2-Velocity-Baseline-OOD-2x"  "${BASELINE_CKPT}"
run_cond "txl_1x"       "Unitree-Go2-Velocity-TXL"               "${TXL_CKPT}"
run_cond "txl_2x"       "Unitree-Go2-Velocity-TXL-OOD-2x"        "${TXL_CKPT}"

echo ""
echo "============================================================"
echo "  ISAAC LAB RESULTS SUMMARY"
echo "============================================================"
cat "$OUT"
echo ""
echo "  Plug these into the MuJoCo report:"
echo "    --isaac_baseline_1x <reward from baseline_1x>"
echo "    --isaac_baseline_2x <reward from baseline_2x>"
echo "    --isaac_txl_1x      <reward from txl_1x>"
echo "    --isaac_txl_2x      <reward from txl_2x>"
echo "============================================================"
echo "  Full results saved to: ${OUT}"
