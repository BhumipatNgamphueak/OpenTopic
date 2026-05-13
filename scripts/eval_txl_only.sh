#!/usr/bin/env bash
# eval_txl_only.sh — Run only the TXL slice of eval_all_3models.sh against the
# latest trained TXL checkpoint. Same 3 DR conditions × 3 velocity commands.
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_txl_only.sh [num_episodes] [num_envs]
#
# Output: logs/isaac/main_tasks/isaac_txl_*.txt + summary in logs/isaac/eval_txl_only.txt

set -e

NUM_EPS=${1:-30}
NUM_ENVS=${2:-20}
SEED=42

TXL_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt"
EVAL_SCRIPT="unitree_rl_lab/scripts/rsl_rl/eval_ood.py"
OUT="logs/isaac/eval_txl_only.txt"

echo "============================================================"
echo "  Isaac Lab TXL-Only Eval"
echo "  episodes=${NUM_EPS}  envs=${NUM_ENVS}"
echo "  TXL ckpt: ${TXL_CKPT}"
echo "============================================================"

mkdir -p logs/isaac/main_tasks
> "$OUT"

run_cond() {
    local label="$1"
    local task="$2"
    local ckpt="$3"
    local vel_x="$4"
    local vel_y="$5"
    local vel_yaw="$6"
    local out_file="logs/isaac/main_tasks/isaac_${label}.txt"

    echo ""
    echo "------------------------------------------------------------"
    echo "  Running: ${label}  (task=${task}  vx=${vel_x} vy=${vel_y} wz=${vel_yaw})"
    echo "------------------------------------------------------------"

    python -u "${EVAL_SCRIPT}" \
        --task "${task}" \
        --checkpoint "${ckpt}" \
        --num_envs "${NUM_ENVS}" \
        --num_episodes "${NUM_EPS}" \
        --vel_x   "${vel_x}" \
        --vel_y   "${vel_y}" \
        --vel_yaw "${vel_yaw}" \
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

# ── TXL ───────────────────────────────────────────────────────────────────────
run_cond "txl_1x"         "Unitree-Go2-Velocity-TXL"                  "${TXL_CKPT}"  0.5 0.0 0.0
run_cond "txl_1x_optA"    "Unitree-Go2-Velocity-TXL"                  "${TXL_CKPT}"  1.0 0.0 0.0
run_cond "txl_1x_optB"    "Unitree-Go2-Velocity-TXL"                  "${TXL_CKPT}"  0.5 0.0 1.0

run_cond "txl_2x"         "Unitree-Go2-Velocity-TXL-OOD-2x"           "${TXL_CKPT}"  0.5 0.0 0.0
run_cond "txl_2x_optA"    "Unitree-Go2-Velocity-TXL-OOD-2x"           "${TXL_CKPT}"  1.0 0.0 0.0
run_cond "txl_2x_optB"    "Unitree-Go2-Velocity-TXL-OOD-2x"           "${TXL_CKPT}"  0.5 0.0 1.0

run_cond "txl_2x_ec"      "Unitree-Go2-Velocity-TXL-OOD-2x-ExtCap20"  "${TXL_CKPT}"  0.5 0.0 0.0
run_cond "txl_2x_ec_optA" "Unitree-Go2-Velocity-TXL-OOD-2x-ExtCap20"  "${TXL_CKPT}"  1.0 0.0 0.0
run_cond "txl_2x_ec_optB" "Unitree-Go2-Velocity-TXL-OOD-2x-ExtCap20"  "${TXL_CKPT}"  0.5 0.0 1.0

echo ""
echo "============================================================"
echo "  TXL-ONLY RESULTS SUMMARY"
echo "  original: vx=0.5 wz=0.0 | optA: vx=1.0 wz=0.0 | optB: vx=0.5 wz=1.0"
echo "  ec = ExtCap20: 2x OOD but ext_force ±20 N (training level)"
echo "============================================================"
cat "$OUT"
echo "============================================================"
echo "  Full summary saved to: ${OUT}"
