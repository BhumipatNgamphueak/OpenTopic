#!/usr/bin/env bash
# eval_4models_rough_mujoco.sh — 4-model × 2-terrain rough-field eval in MuJoCo.
#
# Terrains:
#   LOW  = 2–5 cm random bumps (scene_rough_low.xml)
#   HIGH = 5–10 cm random bumps (scene_rough_high.xml)
# Both scenes have a 1 m flat platform around the origin for safe spawning.
#
# Models     : Baseline, TXL (old=14800), TXL-Random, TXL (latest=20000)
# Vel cmd    : vx=0.5 m/s
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_4models_rough_mujoco.sh [num_episodes] [num_trials]
#
# Output: logs/mujoco/rough_field/mujoco_rough_<model>_<terrain>.txt

set -e

NUM_EPS=${1:-30}
NUM_TRIALS=${2:-5}
TRIAL_LEN=15.0
SEED=42

MJ_DIR="/home/drl-68/t_s_policy/cts_rma_project/mujoco_menagerie/unitree_go2"
SCENE_LOW="${MJ_DIR}/scene_rough_low.xml"
SCENE_HIGH="${MJ_DIR}/scene_rough_high.xml"

BASELINE_CKPT="logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt"
TXL_OLD_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/2026-05-09_14-33-22/model_14800.pt"
TXLR_CKPT="logs/rsl_rl/unitree_go2_velocity_txl_random/model_19999.pt"
TXL_NEW_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/2026-05-10_01-29-23/model_20000.pt"

EVAL="scripts/sim2sim/eval_metrics.py"

echo "============================================================"
echo "  MuJoCo Rough-Field 4-Model × 2-Terrain Eval"
echo "  episodes=${NUM_EPS}  trials=${NUM_TRIALS}  trial_len=${TRIAL_LEN}s"
echo "  LOW  terrain : ${SCENE_LOW}"
echo "  HIGH terrain : ${SCENE_HIGH}"
echo "============================================================"

mkdir -p logs/mujoco/rough_field

run_mj() {
    local label="$1"; shift
    local scene="$1"; shift
    local arch="$1"; shift   # "baseline" or "txl"
    local ckpt="$1"; shift

    local out_file="logs/mujoco/rough_field/mujoco_rough_${label}.txt"
    local args=()
    if [[ "$arch" == "baseline" ]]; then
        args+=( --baseline_ckpt "${ckpt}" )
    else
        args+=( --txl_ckpt "${ckpt}" )
    fi

    echo ""
    echo "--- ${label}  (scene=$(basename "${scene}")  arch=${arch}) ---"

    python "${EVAL}" \
        "${args[@]}" \
        --scene_xml      "${scene}" \
        --num_episodes   "${NUM_EPS}" \
        --num_trials     "${NUM_TRIALS}" \
        --trial_length_s "${TRIAL_LEN}" \
        --vel_x          0.5 \
        --vel_yaw        0.0 \
        --seed "${SEED}" \
        --output "${out_file}"
}

# ── LOW terrain (2–5 cm bumps) ───────────────────────────────────────────────
run_mj "baseline_low" "${SCENE_LOW}"  baseline "${BASELINE_CKPT}"
run_mj "txl_old_low"  "${SCENE_LOW}"  txl      "${TXL_OLD_CKPT}"
run_mj "txlr_low"     "${SCENE_LOW}"  txl      "${TXLR_CKPT}"
run_mj "txl_new_low"  "${SCENE_LOW}"  txl      "${TXL_NEW_CKPT}"

# ── HIGH terrain (5–10 cm bumps) ─────────────────────────────────────────────
run_mj "baseline_high" "${SCENE_HIGH}" baseline "${BASELINE_CKPT}"
run_mj "txl_old_high"  "${SCENE_HIGH}" txl      "${TXL_OLD_CKPT}"
run_mj "txlr_high"     "${SCENE_HIGH}" txl      "${TXLR_CKPT}"
run_mj "txl_new_high"  "${SCENE_HIGH}" txl      "${TXL_NEW_CKPT}"

echo ""
echo "============================================================"
echo "  Reports saved to logs/mujoco/rough_field/"
echo "  Run: python3 scripts/summarize_txl_eval.py to aggregate"
echo "============================================================"
