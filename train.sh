#!/bin/bash
# Train GO2 with generalized velocity commands using PPO.
#
# Defaults to the Transformer-XL policy (LocoFormer Block A). Override with
# TASK=Unitree-Go2-Velocity to train the MLP baseline instead.
#
# Usage:
#   ./train.sh                                 # train TXL policy from scratch
#   TASK=Unitree-Go2-Velocity ./train.sh       # train MLP baseline
#   ./train.sh --num_envs 2048                 # set parallel environments
#   ./train.sh --max_iterations 500            # quick test run

ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
export UNITREE_MODEL_DIR="${UNITREE_MODEL_DIR:-/home/drl-68/robot_lab_4.5.0/source/robot_lab/data/Robots/Unitree}"
TASK="${TASK:-Unitree-Go2-Velocity-TXL}"
SCRIPT="$ISAACLAB_PATH/scripts/reinforcement_learning/rsl_rl/train.py"

# Override with local copy if present (absolute path, survives cd)
LOCAL_SCRIPT="$REPO_DIR/unitree_rl_lab/scripts/rsl_rl/train.py"
if [ -f "$LOCAL_SCRIPT" ]; then
    SCRIPT="$LOCAL_SCRIPT"
fi

if [ ! -f "$ISAACLAB_PATH/isaaclab.sh" ]; then
    echo "ERROR: Isaac Lab not found at $ISAACLAB_PATH"
    echo "Set ISAACLAB_PATH to your IsaacLab installation directory."
    exit 1
fi

echo "=============================="
echo " Training: GO2 Velocity       "
echo " Task: $TASK"
echo "=============================="

cd "$ISAACLAB_PATH"
./isaaclab.sh -p "$SCRIPT" \
    --task "$TASK" \
    --headless \
    "$@"
