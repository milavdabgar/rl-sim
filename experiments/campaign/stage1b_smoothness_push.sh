#!/bin/bash
# Stage 1b of HUMANOID_CURRICULUM.md: longer training runs at each robot's
# best-known DR range, to probe how far the existing reward design converges
# before deciding whether a redesign (e.g. LeRobot's arm-swing penalty) is
# actually needed.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
PY="$HOME/code/rl-sim/venv-isaac/bin/python"
LOGDIR="$C/logs_stage1b"
mkdir -p "$LOGDIR"

export LD_LIBRARY_PATH="$HOME/code/rl-sim/compat-libs:${LD_LIBRARY_PATH:-}"
export ISAACLAB_DIR="$HOME/code/rl-sim/references/IsaacLab"
export RL_LIB=rsl_rl

echo "=== Stage 1b smoothness push starting $(date) ==="

echo "$(date '+%F %H:%M') AiNex extended run start (3000 iters, DR 0.5-2.0)"
REGISTER_MODULE=ainex_register timeout 5400 "$PY" -u "$C/train_custom.py" \
  --task Isaac-Velocity-Flat-AiNex-v0 --headless --num_envs 4096 --seed 0 --max_iterations 3000 \
  env.events.add_base_mass.params.mass_distribution_params="[0.5,2.0]" \
  > "$LOGDIR/ainex_3000iter.log" 2>&1
echo "$(date '+%F %H:%M') AiNex extended run done, rc=$?"

echo "$(date '+%F %H:%M') LeRobot extended run start (3000 iters, DR 0.7-1.5)"
REGISTER_MODULE=lerobot_humanoid_register timeout 5400 "$PY" -u "$C/train_custom.py" \
  --task Isaac-Velocity-Flat-LeRobotHumanoid-v0 --headless --num_envs 4096 --seed 0 --max_iterations 3000 \
  env.events.add_base_mass.params.mass_distribution_params="[0.7,1.5]" \
  > "$LOGDIR/lerobot_3000iter.log" 2>&1
echo "$(date '+%F %H:%M') LeRobot extended run done, rc=$?"

echo "=== Stage 1b smoothness push complete $(date) ==="
