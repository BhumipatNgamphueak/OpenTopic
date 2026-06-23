#!/bin/bash
# Play a trained Unitree B1 policy in Isaac Lab.
#
# Usage:
#   ./play_b1.sh                                              # latest terrain checkpoint
#   ./play_b1.sh --num_envs 4                                 # fewer envs for clearer view
#   ./play_b1.sh --checkpoint logs/rsl_rl/.../model_XXXX.pt  # specific checkpoint
#   TASK=Unitree-B1-Velocity-CTS ./play_b1.sh                # flat CTS task

ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
export UNITREE_MODEL_DIR="${UNITREE_MODEL_DIR:-/home/drl-68/robot_lab_4.5.0/source/robot_lab/data/Robots/Unitree}"
TASK="${TASK:-Unitree-B1-Velocity-CTS-Terrain}"

SCRIPT="$REPO_DIR/unitree_rl_lab/scripts/rsl_rl/play.py"
if [ ! -f "$SCRIPT" ]; then
    SCRIPT="$ISAACLAB_PATH/scripts/reinforcement_learning/rsl_rl/play.py"
fi

if [ ! -f "$ISAACLAB_PATH/isaaclab.sh" ]; then
    echo "ERROR: Isaac Lab not found at $ISAACLAB_PATH"
    exit 1
fi

B1_USD="$UNITREE_MODEL_DIR/B1/b1.usd"
if [ ! -f "$B1_USD" ]; then
    echo "ERROR: B1 USD not found at $B1_USD"
    exit 1
fi

echo "=============================="
echo " Playing: B1 Velocity"
echo " Task:    $TASK"
echo "=============================="

cd "$REPO_DIR"
"$ISAACLAB_PATH/isaaclab.sh" -p "$SCRIPT" \
    --task "$TASK" \
    "$@"
