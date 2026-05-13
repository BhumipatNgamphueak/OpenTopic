#!/usr/bin/env bash
<<<<<<< HEAD
# eval_all_3models_mujoco.sh — 2×2 narrative experiment matrix in MuJoCo sim2sim.
# (Script name kept for backward compatibility; now runs 4 models.)
#
# Each MuJoCo eval run produces both Cond 3 (1×DR) and Cond 4 (2×DR) in one
# report, so we run once per (model, velocity) pair — both DR cells fall out
# of the same invocation.
#
# Cells produced:
#   In-dist task  × 1×DR  (Cell 1)  — Cond 3 of orig / optA / optB reports
#   In-dist task  × 2×DR  (Cell 2)  — Cond 4 of the same reports
#   OOD task      × 1×DR  (Cell 3)  — Cond 3 of vx15 / vxm15 / wz15 / vy10 reports
#   OOD task      × 2×DR  (Cell 4)  — Cond 4 of the same reports
#
# Models:
#   baseline  — Pure DR  (MLP, no memory)
#   txl_p1    — TXL phase 1 only         (LocoFormer, no phase 2 transition)
#   txl_p12   — TXL phase 1 + phase 2    (full LocoFormer, canonical TXL)
#   txlr      — TXL with random trial range (independent tau per episode)
#
# Total runs : 7 vels × 4 models = 28
#
# IMPORTANT: The phase-1-only checkpoint path below is currently a SYMLINK to
# the phase 1+2 weights. Restore your phase-1-only backup at that path before
# running, or txl_p1 and txl_p12 will produce identical results.
=======
# eval_all_3models_mujoco.sh — 3-model × 3-condition MuJoCo sim2sim evaluation
#
# Models  : Baseline, TXL, TXL-Random
# Conditions per model:
#   1x    : training DR (dr_scale=1.0)
#   2x    : full 2× OOD (dr_scale=2.0)
#   2x_ec : 2× OOD with ext_force capped at ±20 N  [--ext_force_cap_n 20]
#           → all other DR at 2×; isolates ext_force contribution
>>>>>>> parent of 771ca2b (update)
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/eval_all_3models_mujoco.sh [num_episodes] [num_trials]
#
<<<<<<< HEAD
# Output:
#   logs/mujoco/main_tasks/mujoco_report_<model>{,_optA,_optB}.txt
#   logs/mujoco/ood_velocity/mujoco_report_<model>_<vel>.txt
=======
# Output: one report per model in logs/mujoco_report_<model>.txt
>>>>>>> parent of 771ca2b (update)

set -e

NUM_EPS=${1:-100}
# Random schedule: num_trials ~ Uniform{1..9} per episode (matches Isaac
# Phase-2 training distribution).  --num_trials is ignored under
# --random_trial_schedule; arg-2 kept only for backward compat with old logs.
NUM_TRIALS=${2:-5}
TRIAL_LEN=15.0
ADAPT_BUDGET=135.0
SEED=42

BASELINE_CKPT="logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt"
TXL_P1_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt"
TXL_P12_CKPT="logs/rsl_rl/unitree_go2_velocity_txl/2026-05-10_01-29-23/model_20000.pt"
TXLR_CKPT="logs/rsl_rl/unitree_go2_velocity_txl_random/model_19999.pt"

EVAL="scripts/sim2sim/eval_metrics.py"

echo "============================================================"
<<<<<<< HEAD
echo "  MuJoCo — 2×2 Eval Matrix (in-dist/OOD task × 1×/2× DR)"
echo "  episodes=${NUM_EPS}  trials=${NUM_TRIALS}  trial_len=${TRIAL_LEN}s  seed=${SEED}"
echo "  Models: baseline, txl_p1 (phase 1), txl_p12 (phase 1+2), txlr"
echo "  Each report produces both 1×DR (Cond 3) and 2×DR (Cond 4) numbers."
=======
echo "  MuJoCo 3-Model Sim2Sim Eval"
echo "  episodes=${NUM_EPS}  trials(TXL)=${NUM_TRIALS}  trial_len=${TRIAL_LEN}s"
>>>>>>> parent of 771ca2b (update)
echo "============================================================"

# Verify phase-1-only checkpoint isn't a symlink to phase-1+2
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

<<<<<<< HEAD
mkdir -p logs/mujoco/main_tasks logs/mujoco/ood_velocity

# Per-model trial-schedule profiles (must match each policy's training distribution).
#   baseline : no trial structure in training (single 20-s episodes). For paired
#              comparison we run baseline-only with the Phase-2 schedule (the
#              canonical deployment-target schedule).
#   txl_p1   : Phase 1 only        — tau = 5 s,  U_max = 45 s
#   txl_p12  : Phase 1+2 (Phase 2) — tau = 15 s, U_max = 135 s
#   txlr     : TXL-Random          — tau ~ U(5,15) per episode, U_max = 135 s
sched_args_for() {
    case "$1" in
        baseline) echo "--trial_length_s 15 --adaptation_budget_s_max 135" ;;
        txl_p1)   echo "--trial_length_s 5  --adaptation_budget_s_max 45"  ;;
        txl_p12)  echo "--trial_length_s 15 --adaptation_budget_s_max 135" ;;
        txlr)     echo "--trial_length_s_range 5 15 --adaptation_budget_s_max 135" ;;
        *)        echo "--trial_length_s 15 --adaptation_budget_s_max 135" ;;
    esac
}

# run_mujoco <label> <model_kind> <baseline_ckpt> [--txl_ckpt <path>] [--vel_x <vx>] [--vel_y <vy>] [--vel_yaw <wz>]
run_mujoco() {
    local label="$1";       shift
    local model_kind="$1";  shift
    local b_ckpt="$1";      shift
    local txl_arg="";
    local vel_x=0.5;        local vel_y=0.0;        local vel_yaw=0.0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --txl_ckpt) txl_arg="--txl_ckpt $2"; shift 2 ;;
            --vel_x)    vel_x="$2";              shift 2 ;;
            --vel_y)    vel_y="$2";              shift 2 ;;
            --vel_yaw)  vel_yaw="$2";            shift 2 ;;
            *) shift ;;
        esac
    done

    # Route by label suffix: OOD-vel → ood_velocity/, else main_tasks/.
    local subdir="main_tasks"
    case "$label" in
        *_vx15|*_vxm15|*_wz15|*_vy10) subdir="ood_velocity" ;;
    esac
    local out_file="logs/mujoco/${subdir}/mujoco_report_${label}.txt"

    local sched_args
    sched_args="$(sched_args_for "${model_kind}")"

    echo ""
    echo "--- ${label}  (vx=${vel_x} vy=${vel_y} wz=${vel_yaw}  sched=${sched_args}) ---"

    python "${EVAL}" \
        --baseline_ckpt  "${b_ckpt}" \
        ${txl_arg} \
        --num_episodes   "${NUM_EPS}" \
        --random_trial_schedule \
        ${sched_args} \
        --vel_x          "${vel_x}" \
        --vel_y          "${vel_y}" \
        --vel_yaw        "${vel_yaw}" \
        --seed "${SEED}" \
        --output "${out_file}"
}

# Velocity matrix: "label_suffix vel_x vel_y vel_yaw"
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

# Optional: VEL_FILTER="orig optA optB" bash ... → run only those vels.
#   Use labels orig, optA, optB, vx15, vxm15, wz15, vy10.
#   Or use shortcuts: VEL_FILTER="indist" or VEL_FILTER="ood".
_vel_label_of() {
    case "$1" in
        _ORIG_) echo "orig" ;;
        *) echo "${1#_}" ;;
    esac
}
if [ -n "$VEL_FILTER" ]; then
    # Expand shortcuts
    case " $VEL_FILTER " in
        *" indist "*) VEL_FILTER="${VEL_FILTER//indist/orig optA optB}" ;;
    esac
    case " $VEL_FILTER " in
        *" ood "*) VEL_FILTER="${VEL_FILTER//ood/vx15 vxm15 wz15 vy10}" ;;
    esac
    FILT_IN=(); FILT_OOD=()
    for vel_row in "${IN_DIST_VELS[@]}"; do
        suffix=$(echo "$vel_row" | awk '{print $1}')
        lbl=$(_vel_label_of "$suffix")
        [[ " $VEL_FILTER " == *" $lbl "* ]] && FILT_IN+=("$vel_row")
    done
    for vel_row in "${OOD_VELS[@]}"; do
        suffix=$(echo "$vel_row" | awk '{print $1}')
        lbl=$(_vel_label_of "$suffix")
        [[ " $VEL_FILTER " == *" $lbl "* ]] && FILT_OOD+=("$vel_row")
    done
    IN_DIST_VELS=("${FILT_IN[@]}")
    OOD_VELS=("${FILT_OOD[@]}")
    echo "  VEL_FILTER active: ${VEL_FILTER}"
    if [ "${#IN_DIST_VELS[@]}" -eq 0 ] && [ "${#OOD_VELS[@]}" -eq 0 ]; then
        echo "  ⚠  WARNING: VEL_FILTER matched 0 velocities. Check labels."
        exit 1
    fi
fi

# Model definitions: "label|txl_ckpt_path"  (baseline uses empty txl_ckpt)
declare -a MODEL_DEFS=(
    "baseline|"
    "txl_p1|${TXL_P1_CKPT}"
    "txl_p12|${TXL_P12_CKPT}"
    "txlr|${TXLR_CKPT}"
)

# Optional: MODEL_FILTER="baseline txl_p1" bash ... → run only those models.
if [ -n "$MODEL_FILTER" ]; then
    FILTERED=()
    for d in "${MODEL_DEFS[@]}"; do
        lbl="${d%%|*}"
        if [[ " $MODEL_FILTER " == *" $lbl "* ]]; then
            FILTERED+=("$d")
        fi
    done
    MODEL_DEFS=("${FILTERED[@]}")
    echo "  MODEL_FILTER active: running only ${MODEL_FILTER}"
fi

for d in "${MODEL_DEFS[@]}"; do
    lbl="${d%%|*}"
    ckpt="${d##*|}"
    echo ""; echo "##### MuJoCo · ${lbl} #####"
    for vel_row in "${IN_DIST_VELS[@]}" "${OOD_VELS[@]}"; do
        read -r suffix vx vy wz <<< "${vel_row}"
        [ "$suffix" = "_ORIG_" ] && suffix=""
        if [ -z "$ckpt" ]; then
            run_mujoco "${lbl}${suffix}" "${lbl}" "${BASELINE_CKPT}" \
                --vel_x "${vx}" --vel_y "${vy}" --vel_yaw "${wz}"
        else
            run_mujoco "${lbl}${suffix}" "${lbl}" "${BASELINE_CKPT}" \
                --txl_ckpt "${ckpt}" \
                --vel_x "${vx}" --vel_y "${vy}" --vel_yaw "${wz}"
        fi
    done
done

echo ""
echo "============================================================"
echo "  MuJoCo reports saved to logs/mujoco/{main_tasks,ood_velocity}/"
echo "  Each .txt file contains Cond 3 (1×DR) and Cond 4 (2×DR)."
=======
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
>>>>>>> parent of 771ca2b (update)
echo "============================================================"

# Build the consolidated results.csv / results.json across all eval runs.
echo ""
echo "[aggregate] Building logs/results.csv from all per-run JSONs..."
python3 logs/aggregate_results.py
