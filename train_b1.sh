#!/bin/bash
# Train Unitree B1 with TXL or CTS+TXL policy.
#
# Usage:
#   ./train_b1.sh                                       # CTS+TXL, flat, 10k iter
#   TASK=Unitree-B1-Velocity-TXL-CPF ./train_b1.sh     # plain TXL-CPF baseline
#   TASK=Unitree-B1-Velocity-Baseline ./train_b1.sh    # MLP baseline
#   TASK=Unitree-B1-Velocity-CTS-Terrain ./train_b1.sh # terrain variant (2nd run)
#   ./train_b1.sh --num_envs 256                        # reduce envs for low VRAM
#   ./train_b1.sh --max_iterations 10                  # quick smoke test

ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
export UNITREE_MODEL_DIR="${UNITREE_MODEL_DIR:-/home/drl-68/robot_lab_4.5.0/source/robot_lab/data/Robots/Unitree}"
TASK="${TASK:-Unitree-B1-Velocity-CTS}"
SCRIPT="$REPO_DIR/unitree_rl_lab/scripts/rsl_rl/train.py"

if [ ! -f "$ISAACLAB_PATH/isaaclab.sh" ]; then
    echo "ERROR: Isaac Lab not found at $ISAACLAB_PATH"
    exit 1
fi

# Verify B1 USD exists before launching Isaac Sim (avoids 3-min startup then crash)
B1_USD="$UNITREE_MODEL_DIR/B1/b1.usd"
if [ ! -f "$B1_USD" ]; then
    echo "ERROR: B1 USD not found at $B1_USD"
    echo ""
    echo "Convert the URDF first:"
    echo "  git clone --depth 1 --filter=blob:none --sparse \\"
    echo "      https://github.com/unitreerobotics/unitree_ros.git /tmp/unitree_ros"
    echo "  cd /tmp/unitree_ros && git sparse-checkout set robots/b1_description"
    echo ""
    echo "  mkdir -p $UNITREE_MODEL_DIR/B1"
    echo "  $ISAACLAB_PATH/isaaclab.sh -p $ISAACLAB_PATH/scripts/tools/convert_urdf.py \\"
    echo "      /tmp/unitree_ros/robots/b1_description/urdf/b1.urdf \\"
    echo "      $B1_USD \\"
    echo "      --merge-joints --joint-stiffness 100.0 --joint-damping 2.0 --headless"
    exit 1
fi

echo "=============================="
echo " Training: B1 Velocity"
echo " Task: $TASK"
echo "=============================="

cd "$REPO_DIR"
"$ISAACLAB_PATH/isaaclab.sh" -p "$SCRIPT" \
    --task "$TASK" \
    --headless \
    "$@"
