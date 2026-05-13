#!/usr/bin/env bash
# eval_all_3models_mujoco.sh — 3-model × 3-condition × 3-velocity MuJoCo sim2sim evaluation
#
# Models     : Baseline, TXL, TXL-Random
# Conditions : 1x | 2x | 2x_ec
# Vel cmds   : original (vx=0.5 wz=0.0) | optA (vx=1.0 wz=0.0) | optB (vx=0.5 wz=1.0)
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_all_3models_mujoco.sh [num_episodes] [num_trials]
#
# Output: logs/mujoco_report_<model>_<cond>_<vel>.txt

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
echo "  original: vx=0.5 wz=0.0 | optA: vx=1.0 wz=0.0 | optB: vx=0.5 wz=1.0"
echo "============================================================"

mkdir -p logs

# run_mujoco <label> <baseline_ckpt> [--txl_ckpt <path>] [--ext_force_cap_n <n>] <vel_x> <vel_yaw>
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

    local out_file="logs/mujoco_report_${label}.txt"
    echo ""
    echo "--- ${label}  (vx=${vel_x} wz=${vel_yaw}) ---"

    python "${EVAL}" \
        --baseline_ckpt  "${b_ckpt}" \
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

# ── Baseline ──────────────────────────────────────────────────────────────────
run_mujoco "baseline_1x"         "${BASELINE_CKPT}"                          --vel_x 0.5 --vel_yaw 0.0
run_mujoco "baseline_1x_optA"    "${BASELINE_CKPT}"                          --vel_x 1.0 --vel_yaw 0.0
run_mujoco "baseline_1x_optB"    "${BASELINE_CKPT}"                          --vel_x 0.5 --vel_yaw 1.0

run_mujoco "baseline_2x"         "${BASELINE_CKPT}"                          --vel_x 0.5 --vel_yaw 0.0
run_mujoco "baseline_2x_optA"    "${BASELINE_CKPT}"                          --vel_x 1.0 --vel_yaw 0.0
run_mujoco "baseline_2x_optB"    "${BASELINE_CKPT}"                          --vel_x 0.5 --vel_yaw 1.0

run_mujoco "baseline_2x_ec"      "${BASELINE_CKPT}"  --ext_force_cap_n 20.0  --vel_x 0.5 --vel_yaw 0.0
run_mujoco "baseline_2x_ec_optA" "${BASELINE_CKPT}"  --ext_force_cap_n 20.0  --vel_x 1.0 --vel_yaw 0.0
run_mujoco "baseline_2x_ec_optB" "${BASELINE_CKPT}"  --ext_force_cap_n 20.0  --vel_x 0.5 --vel_yaw 1.0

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

# ── TXL-Random ────────────────────────────────────────────────────────────────
run_mujoco "txlr_1x"         "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"                         --vel_x 0.5 --vel_yaw 0.0
run_mujoco "txlr_1x_optA"    "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"                         --vel_x 1.0 --vel_yaw 0.0
run_mujoco "txlr_1x_optB"    "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"                         --vel_x 0.5 --vel_yaw 1.0

run_mujoco "txlr_2x"         "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"                         --vel_x 0.5 --vel_yaw 0.0
run_mujoco "txlr_2x_optA"    "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"                         --vel_x 1.0 --vel_yaw 0.0
run_mujoco "txlr_2x_optB"    "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"                         --vel_x 0.5 --vel_yaw 1.0

run_mujoco "txlr_2x_ec"      "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"  --ext_force_cap_n 20.0  --vel_x 0.5 --vel_yaw 0.0
run_mujoco "txlr_2x_ec_optA" "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"  --ext_force_cap_n 20.0  --vel_x 1.0 --vel_yaw 0.0
run_mujoco "txlr_2x_ec_optB" "${BASELINE_CKPT}" --txl_ckpt "${TXLR_CKPT}"  --ext_force_cap_n 20.0  --vel_x 0.5 --vel_yaw 1.0

echo ""
echo "============================================================"
echo "  MuJoCo reports saved to logs/mujoco_report_*.txt"
echo "  Conditions:"
echo "    1x    = training DR  (dr_scale=1.0)"
echo "    2x    = full 2x OOD  (dr_scale=2.0)"
echo "    2x_ec = 2x OOD, ext_force ±20N (ExtCap20)"
echo "  Vel cmds:"
echo "    (none) = original: vx=0.5 wz=0.0"
echo "    _optA  = vx=1.0 wz=0.0"
echo "    _optB  = vx=0.5 wz=1.0"
echo "============================================================"
