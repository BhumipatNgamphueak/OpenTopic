#!/usr/bin/env bash
# eval_txl_only_mujoco.sh — Run only the TXL slice of eval_all_3models_mujoco.sh.
# Same 3 DR conditions × 3 velocity commands.
#
# Baseline path is skipped (eval_metrics.py was patched to make
# --baseline_ckpt optional). Only the TXL policy is evaluated.
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_txl_only_mujoco.sh [num_episodes] [num_trials]

set -e

NUM_EPS=${1:-30}
NUM_TRIALS=${2:-5}
TRIAL_LEN=15.0
SEED=42

BASELINE_CKPT="logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt"
TXL_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt"

EVAL="scripts/sim2sim/eval_metrics.py"

echo "============================================================"
echo "  MuJoCo TXL-Only Sim2Sim Eval"
echo "  episodes=${NUM_EPS}  trials=${NUM_TRIALS}  trial_len=${TRIAL_LEN}s"
echo "  TXL ckpt:      ${TXL_CKPT}"
echo "  Baseline ckpt (reference): ${BASELINE_CKPT}"
echo "============================================================"

mkdir -p logs/mujoco/main_tasks

run_mujoco() {
    local label="$1";       shift
    local b_ckpt="$1";      shift
    local txl_arg="";       local cap_arg=""
    local vel_x=0.5;        local vel_yaw=0.0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --txl_ckpt)        txl_arg="--txl_ckpt $2"; shift 2 ;;
            --ext_force_cap_n) cap_arg="--ext_force_cap_n $2"; shift 2 ;;
            --vel_x)           vel_x="$2";   shift 2 ;;
            --vel_yaw)         vel_yaw="$2"; shift 2 ;;
            *) shift ;;
        esac
    done

    local out_file="logs/mujoco/main_tasks/mujoco_report_${label}.txt"
    echo ""
    echo "--- ${label}  (vx=${vel_x} wz=${vel_yaw}) ---"

    python "${EVAL}" \
        ${txl_arg} \
        --num_episodes   "${NUM_EPS}" \
        --num_trials     "${NUM_TRIALS}" \
        --trial_length_s "${TRIAL_LEN}" \
        --vel_x          "${vel_x}" \
        --vel_yaw        "${vel_yaw}" \
        ${cap_arg} \
        --seed "${SEED}" \
        --output "${out_file}"
}

# ── TXL ───────────────────────────────────────────────────────────────────────
run_mujoco "txl_1x"         "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"                         --vel_x 0.5 --vel_yaw 0.0
run_mujoco "txl_1x_optA"    "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"                         --vel_x 1.0 --vel_yaw 0.0
run_mujoco "txl_1x_optB"    "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"                         --vel_x 0.5 --vel_yaw 1.0

run_mujoco "txl_2x"         "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"                         --vel_x 0.5 --vel_yaw 0.0
run_mujoco "txl_2x_optA"    "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"                         --vel_x 1.0 --vel_yaw 0.0
run_mujoco "txl_2x_optB"    "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"                         --vel_x 0.5 --vel_yaw 1.0

run_mujoco "txl_2x_ec"      "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"  --ext_force_cap_n 20.0  --vel_x 0.5 --vel_yaw 0.0
run_mujoco "txl_2x_ec_optA" "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"  --ext_force_cap_n 20.0  --vel_x 1.0 --vel_yaw 0.0
run_mujoco "txl_2x_ec_optB" "${BASELINE_CKPT}" --txl_ckpt "${TXL_CKPT}"  --ext_force_cap_n 20.0  --vel_x 0.5 --vel_yaw 1.0

echo ""
echo "============================================================"
echo "  TXL-ONLY MuJoCo reports saved to logs/mujoco/main_tasks/"
echo "============================================================"
