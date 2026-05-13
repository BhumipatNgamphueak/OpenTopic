#!/usr/bin/env bash
<<<<<<< HEAD
# eval_all_3models.sh — 2×2 narrative experiment matrix in Isaac Lab.
# (Script name kept for backward compatibility; now runs 4 models.)
#
# Cells:
#   In-dist task  × 1×DR  (Cell 1)  — orig / optA / optB
#   In-dist task  × 2×DR  (Cell 2)  — same vels, 2×DR-OOD task
#   OOD task      × 1×DR  (Cell 3)  — vx15 / vxm15 / wz15 / vy10
#   OOD task      × 2×DR  (Cell 4)  — same OOD vels, 2×DR-OOD task
#
# Models:
#   baseline  — Pure DR  (MLP, no memory)
#   txl_p1    — TXL phase 1 only         (LocoFormer Block C, no phase 2 transition)
#   txl_p12   — TXL phase 1 + phase 2    (full LocoFormer, canonical TXL)
#   txlr      — TXL with random trial range (independent tau per episode)
#
# Total runs : 7 vels × 2 DR × 4 models = 56
#
# IMPORTANT: The phase-1-only checkpoint path below is currently a SYMLINK to
# the phase 1+2 weights. Restore your phase-1-only backup at that path before
# running, or txl_p1 and txl_p12 will produce identical results.
=======
# eval_all_3models.sh — 3-model × 3-condition Isaac Lab evaluation
#
# Models  : Baseline, TXL, TXL-Random
# Conditions per model:
#   1x    : training DR range
#   2x    : full 2× OOD (friction×2, mass×2, ext_force ±40N, push ±1m/s, ...)
#   2x_ec : 2× OOD with ext_force capped at ±20N (same as training)
#           → isolates how much the larger force alone costs
>>>>>>> parent of 771ca2b (update)
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_all_3models.sh [num_episodes] [num_envs]
#
<<<<<<< HEAD
# Output:
#   logs/isaac/main_tasks/isaac_<model>_<dr>{,_optA,_optB}.txt
#   logs/isaac/ood_velocity/isaac_<model>_<dr>_<vel>.txt
#   logs/isaac/eval_summary.txt
=======
# Output: logs/isaac_eval_3models.txt
>>>>>>> parent of 771ca2b (update)

set -e

NUM_EPS=${1:-30}
NUM_ENVS=${2:-20}
SEED=42

BASELINE_CKPT="logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt"
TXL_P1_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt"
TXL_P12_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/2026-05-10_01-29-23/model_20000.pt"
TXLR_CKPT="logs/rsl_rl/unitree_go2_velocity_txl_random/model_19999.pt"
EVAL_SCRIPT="unitree_rl_lab/scripts/rsl_rl/eval_ood.py"
OUT="logs/isaac/eval_summary.txt"

echo "============================================================"
echo "  Isaac Lab — 2×2 Eval Matrix (in-dist/OOD task × 1×/2× DR)"
echo "  episodes=${NUM_EPS}  envs=${NUM_ENVS}  seed=${SEED}"
echo "  Models: baseline, txl_p1 (phase 1), txl_p12 (phase 1+2), txlr"
echo "============================================================"

# Verify phase-1-only checkpoint isn't a symlink to phase-1+2 (would defeat the comparison)
if [ -L "$TXL_P1_CKPT" ] && [ "$(readlink -f "$TXL_P1_CKPT")" = "$(readlink -f "$TXL_P12_CKPT")" ]; then
    echo ""
    echo "  ⚠  WARNING: TXL_P1_CKPT is a symlink to TXL_P12_CKPT."
    echo "     Phase 1 and Phase 1+2 will produce identical results."
    echo "     Restore the phase-1-only backup at:"
    echo "       $TXL_P1_CKPT"
    echo "     Or press Ctrl-C now to abort."
    echo ""
    sleep 5
fi

mkdir -p logs/isaac/main_tasks logs/isaac/ood_velocity
> "$OUT"

run_cond() {
<<<<<<< HEAD
    local label="$1" task="$2" ckpt="$3" vel_x="$4" vel_y="$5" vel_yaw="$6"
    # Route output by label suffix: OOD-velocity → ood_velocity/, else main_tasks/.
    local subdir="main_tasks"
    case "$label" in
        *_vx15|*_vxm15|*_wz15|*_vy10) subdir="ood_velocity" ;;
    esac
    local out_file="logs/isaac/${subdir}/isaac_${label}.txt"
    local json_file="logs/isaac/${subdir}/isaac_${label}.json"
=======
    local label="$1"
    local task="$2"
    local ckpt="$3"
    local out_file="logs/isaac_${label}.txt"
>>>>>>> parent of 771ca2b (update)

    echo ""
    echo "------------------------------------------------------------"
    echo "  Running: ${label}  (task=${task})"
    echo "------------------------------------------------------------"

    python -u "${EVAL_SCRIPT}" \
        --task "${task}" \
        --checkpoint "${ckpt}" \
        --num_envs "${NUM_ENVS}" \
        --num_episodes "${NUM_EPS}" \
<<<<<<< HEAD
        --vel_x   "${vel_x}" \
        --vel_y   "${vel_y}" \
        --vel_yaw "${vel_yaw}" \
        --output_json "${json_file}" \
=======
>>>>>>> parent of 771ca2b (update)
        --headless \
        2>&1 | tee "${out_file}"

    local cum  rps last cond
    cum=$(grep  "Cum. reward"    "${out_file}" | tail -1)
    rps=$(grep  "Cum. rew/step"  "${out_file}" | tail -1)
    last=$(grep "Last-trial r/s" "${out_file}" | tail -1)
    cond=$(grep "Cond. last r/s" "${out_file}" | tail -1)
    {
        echo "${label} CUM    : ${cum}"
        echo "${label} RPS    : ${rps}"
        echo "${label} LAST   : ${last}"
        echo "${label} COND   : ${cond}"
    } >> "$OUT"
    echo "  >> ${label}  CUM=${cum}  RPS=${rps}  LAST=${last}  COND=${cond}"
}

<<<<<<< HEAD
# Velocity matrix: "suffix vel_x vel_y vel_yaw"
# Sentinel _ORIG_ replaces an empty suffix (bash `read` collapses leading whitespace).
IN_DIST_VELS=(
    "_ORIG_   0.5  0.0  0.0"   # orig
    "_optA    1.0  0.0  0.0"
    "_optB    0.5  0.0  1.0"
)
OOD_VELS=(
    "_vx15    1.5  0.0  0.0"
    "_vxm15  -1.5  0.0  0.0"
    "_wz15    1.0  0.0  1.5"
    "_vy10    0.5  1.0  0.0"
)

# Model matrix: "label  task_stem  ckpt"
# 1×DR task = Unitree-Go2-Velocity-<stem>
# 2×DR task = Unitree-Go2-Velocity-<stem>-OOD-2x
# Both txl_p1 and txl_p12 use the same TXL task (the difference is in the ckpt).
MODELS=(
    "baseline  Baseline    ${BASELINE_CKPT}"
    "txl_p1    TXL         ${TXL_P1_CKPT}"
    "txl_p12   TXL         ${TXL_P12_CKPT}"
    "txlr      TXL-Random  ${TXLR_CKPT}"
)

# Optional: MODEL_FILTER="baseline txl_p1" bash ... → run only those models.
if [ -n "$MODEL_FILTER" ]; then
    FILTERED=()
    for row in "${MODELS[@]}"; do
        lbl=$(echo "$row" | awk '{print $1}')
        if [[ " $MODEL_FILTER " == *" $lbl "* ]]; then
            FILTERED+=("$row")
        fi
    done
    MODELS=("${FILTERED[@]}")
    echo "  MODEL_FILTER active: running only ${MODEL_FILTER}"
fi

for model_row in "${MODELS[@]}"; do
    read -r m_lbl m_stem m_ckpt <<< "${model_row}"
    for dr in 1x 2x; do
        if [ "$dr" = "1x" ]; then
            task="Unitree-Go2-Velocity-${m_stem}"
        else
            task="Unitree-Go2-Velocity-${m_stem}-OOD-2x"
        fi
        echo ""; echo "##### ${m_lbl} × ${dr} #####"
        for vel_row in "${IN_DIST_VELS[@]}" "${OOD_VELS[@]}"; do
            read -r suffix vx vy wz <<< "${vel_row}"
            [ "$suffix" = "_ORIG_" ] && suffix=""
            label="${m_lbl}_${dr}${suffix}"
            run_cond "${label}" "${task}" "${m_ckpt}" "${vx}" "${vy}" "${wz}"
        done
    done
done

echo ""
echo "============================================================"
echo "  ISAAC LAB 2×2 MATRIX RESULTS (4 models)"
echo "  In-dist vels: orig (0.5/0), optA (1.0/0), optB (0.5/1)"
echo "  OOD     vels: vx15 (+1.5), vxm15 (-1.5), wz15 (+1.5), vy10 (vy=+1)"
echo "  Conditions  : 1×DR (training), 2×DR (OOD physics)"
echo "  Models      : baseline, txl_p1, txl_p12, txlr"
=======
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
>>>>>>> parent of 771ca2b (update)
echo "============================================================"
cat "$OUT"
echo "============================================================"
echo "  Full results saved to: ${OUT}"

# Build the consolidated results.csv / results.json across all eval runs.
echo ""
echo "[aggregate] Building logs/results.csv from all per-run JSONs..."
python3 logs/aggregate_results.py
