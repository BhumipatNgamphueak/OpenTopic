#!/usr/bin/env bash
# Fixed-9-trial sweep for the TXL-CPF policy — IDENTICAL eval protocol to the
# TXL-P12 sweep (run_fixed9_sweep.sh), so the resulting JSONs slot into the
# same plot_recovery_grid.py / plot_fixed9.py pipeline and give a direct
# apples-to-apples comparison.
#
# Output: logs/mujoco_fixed9/mujoco_fixed9_txl_cpf_<task>.{txt,json}
#
# Usage (from /home/drl-68/OpenTopic):
#   bash scripts/run_fixed9_cpf_sweep.sh                      # all 7 tasks
#   VEL_FILTER="vy10" bash scripts/run_fixed9_cpf_sweep.sh    # just headline
#   VEL_FILTER="ood"  bash scripts/run_fixed9_cpf_sweep.sh    # 4 OOD vels
#
# Pre-req: TXL-CPF training has produced model_19999.pt.  Pass an explicit
# path via CPF_CKPT if your timestamped folder differs.

set -e

# Auto-locate the most recent TXL-CPF checkpoint if not overridden.
if [ -z "$CPF_CKPT" ]; then
    CPF_CKPT=$(ls -t \
        logs/rsl_rl/unitree_go2_velocity_txl_cpf/*/model_19999.pt \
        unitree_rl_lab/logs/rsl_rl/unitree_go2_velocity_txl_cpf/*/model_19999.pt \
        2>/dev/null | head -1)
fi

if [ -z "$CPF_CKPT" ] || [ ! -f "$CPF_CKPT" ]; then
    echo "[error] No TXL-CPF checkpoint found at model_19999.pt."
    echo "        Tried:"
    echo "          logs/rsl_rl/unitree_go2_velocity_txl_cpf/*/model_19999.pt"
    echo "          unitree_rl_lab/logs/rsl_rl/unitree_go2_velocity_txl_cpf/*/model_19999.pt"
    echo "        Either wait for training to finish, or pass an explicit"
    echo "        intermediate checkpoint via CPF_CKPT, e.g.:"
    echo "          CPF_CKPT=logs/rsl_rl/.../model_10000.pt bash $0"
    exit 1
fi

echo "[cpf-sweep] using checkpoint: $CPF_CKPT"
MODEL_CKPT="$CPF_CKPT" MODEL_TAG="txl_cpf" bash scripts/run_fixed9_sweep.sh
