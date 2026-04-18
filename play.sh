#!/bin/bash
# Play / test a trained GO2 velocity policy.
#
# Defaults to the Transformer-XL task. Override with
# TASK=Unitree-Go2-Velocity to play the MLP baseline.
#
# Usage:
#   ./play.sh                                    # TXL task, pick latest checkpoint
#   TASK=Unitree-Go2-Velocity ./play.sh          # MLP baseline task
#   ./play.sh --checkpoint <path/to/model.pt>    # use a specific checkpoint
#   ./play.sh --num_envs 4                       # run 4 environments

ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
export UNITREE_MODEL_DIR="${UNITREE_MODEL_DIR:-/home/drl-68/robot_lab_4.5.0/source/robot_lab/data/Robots/Unitree}"
TASK="${TASK:-Unitree-Go2-Velocity-TXL}"
SCRIPT="$ISAACLAB_PATH/scripts/reinforcement_learning/rsl_rl/play.py"

# Override with local copy if present (absolute path, survives cd)
LOCAL_SCRIPT="$REPO_DIR/unitree_rl_lab/scripts/rsl_rl/play.py"
if [ -f "$LOCAL_SCRIPT" ]; then
    SCRIPT="$LOCAL_SCRIPT"
fi

if [ ! -f "$ISAACLAB_PATH/isaaclab.sh" ]; then
    echo "ERROR: Isaac Lab not found at $ISAACLAB_PATH"
    echo "Set ISAACLAB_PATH to your IsaacLab installation directory."
    exit 1
fi

# Default pre-trained checkpoint — only used for the MLP baseline task.
DEFAULT_CHECKPOINT="$REPO_DIR/trained_models/mlp.pt"

if [[ "$*" != *"--checkpoint"* && "$TASK" == "Unitree-Go2-Velocity" && -f "$DEFAULT_CHECKPOINT" ]]; then
    CHECKPOINT_ARG="--checkpoint $DEFAULT_CHECKPOINT"
else
    CHECKPOINT_ARG=""
fi

echo "=============================="
echo " Playing: GO2 Velocity        "
echo " Task: $TASK"
echo "=============================="

cd "$ISAACLAB_PATH"
./isaaclab.sh -p "$SCRIPT" \
    --task "$TASK" \
    --num_envs 1 \
    $CHECKPOINT_ARG \
    "$@"
