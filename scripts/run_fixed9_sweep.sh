#!/usr/bin/env bash
# Fixed-9-trial sweep: <TXL variant> + Baseline. Every episode runs all 9
# trials, continue past fall, no random scheduling. N=30 episodes per
# condition → N=30 at every trial slot — no survivor bias, no sampling
# shrinkage. Matches the protocol that produced the old TXL-P12 results.
#
# Output: logs/mujoco_fixed9/mujoco_fixed9_<tag>_<task>.{txt,json}
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/run_fixed9_sweep.sh                          # default: TXL-P12
#   bash scripts/run_fixed9_cpf_sweep.sh                      # TXL-CPF (after training)
#   VEL_FILTER="orig vy10" bash scripts/run_fixed9_sweep.sh
#   VEL_FILTER="ood"       bash scripts/run_fixed9_sweep.sh
#
# Override the TXL model under test via env vars:
#   MODEL_CKPT=/path/to/checkpoint.pt MODEL_TAG=my_tag \
#       bash scripts/run_fixed9_sweep.sh

set -e

PY=/home/drl-68/miniconda3/envs/env_isaaclab/bin/python
EVAL=scripts/sim2sim/eval_metrics.py

BASELINE=logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt

# Model under test — defaults to TXL-P12, override with MODEL_CKPT / MODEL_TAG.
MODEL_CKPT=${MODEL_CKPT:-logs/rsl_rl/unitree_go2_velocity_txl/2026-05-10_01-29-23/model_20000.pt}
MODEL_TAG=${MODEL_TAG:-txl_p12}

OUT=logs/mujoco_fixed9
mkdir -p "$OUT"

echo "[fixed9] model_tag=${MODEL_TAG}"
echo "[fixed9] model_ckpt=${MODEL_CKPT}"

# Velocity matrix:  label  vx  vy  wz
VELS=(
    "orig    0.5  0.0  0.0"
    "optA    1.0  0.0  0.0"
    "optB    0.5  0.0  1.0"
    "vx15    1.5  0.0  0.0"
    "vxm15  -1.5  0.0  0.0"
    "wz15    1.0  0.0  1.5"
    "vy10    0.5  1.0  0.0"
)

# Apply VEL_FILTER if set
if [ -n "$VEL_FILTER" ]; then
    case " $VEL_FILTER " in
        *" indist "*) VEL_FILTER="${VEL_FILTER//indist/orig optA optB}" ;;
    esac
    case " $VEL_FILTER " in
        *" ood "*) VEL_FILTER="${VEL_FILTER//ood/vx15 vxm15 wz15 vy10}" ;;
    esac
    FILT=()
    for row in "${VELS[@]}"; do
        lbl=$(echo "$row" | awk '{print $1}')
        [[ " $VEL_FILTER " == *" $lbl "* ]] && FILT+=("$row")
    done
    VELS=("${FILT[@]}")
    echo "  VEL_FILTER active: ${VEL_FILTER}"
fi

echo "============================================================"
echo "  Fixed-9-Trial Sweep — TXL-P12 vs Baseline"
echo "  ${#VELS[@]} task(s) · 30 episodes/cond · 9 trials/episode · 15s/trial"
echo "  N=30 at every trial slot (continue past fall, no random schedule)"
echo "============================================================"

for row in "${VELS[@]}"; do
    read -r LBL VX VY WZ <<< "$row"
    OUT_FILE="${OUT}/mujoco_fixed9_${MODEL_TAG}_${LBL}.txt"
    echo ""
    echo "--- ${LBL}  (vx=${VX} vy=${VY} wz=${WZ})  tag=${MODEL_TAG} ---"
    "$PY" "$EVAL" \
        --baseline_ckpt "$BASELINE" \
        --txl_ckpt      "$MODEL_CKPT" \
        --num_episodes  30 \
        --num_trials    9 \
        --trial_length_s 15.0 \
        --vel_x "$VX" --vel_y "$VY" --vel_yaw "$WZ" \
        --seed 42 \
        --output "$OUT_FILE"
done

echo ""
echo "============================================================"
echo "  Done.  Outputs in ${OUT}/"
echo "  Next: python logs/_scripts/plot_fixed9.py + python logs/_scripts/plot_recovery_grid.py"
echo "============================================================"
