#!/usr/bin/env bash
# Record teaching/demo videos of trained policies (RTX 5080, headless, offscreen render).
# Usage: bash record_videos.sh [clip-name ...]   (no args = all clips below)
# Output: ~/code/rl-sim/results/videos/<clip>.mp4 (1280x720, 50 fps sim time, 12 s each)
# Uses play_latest.py (Isaac Sim 6) so the custom AiNex/LeRobot tasks are registered and rendering works.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
OUT="$HOME/code/rl-sim/results/videos"
mkdir -p "$OUT" "$C/logs_videos"
cd "$C" || exit 1
export LD_LIBRARY_PATH="$HOME/code/rl-sim/compat-libs:${LD_LIBRARY_PATH:-}"
# Vulkan sees only the NVIDIA driver, so the renderer never enumerates the AMD R9700 (reserved for
# ollama/TikZ) or the iGPU. (This alone did NOT fix Isaac Sim 5.1's camera segfault; the 6.0 stack did.)
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
# Isaac Sim 6 stack: 5.1's renderer segfaults with cameras on this machine (see play_latest.py).
PY="$HOME/code/rl-sim/venv-isaac-latest/bin/python"
H1="$C/logs/rsl_rl/h1_flat"
STEPS=600

# Camera follows robot 0 (neighbours stay in frame). Two framings: full-size LeRobot vs the small AiNex.
CAM_LR='env.viewer.origin_type=asset_root env.viewer.asset_name=robot env.viewer.eye=[2.6,2.6,1.3] env.viewer.lookat=[0.0,0.0,0.4]'
CAM_AX='env.viewer.origin_type=asset_root env.viewer.asset_name=robot env.viewer.eye=[1.0,1.0,0.5] env.viewer.lookat=[0.0,0.0,0.1]'
fwd() { echo "env.commands.base_velocity.ranges.lin_vel_x=[$1,$1] env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0] env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0] env.commands.base_velocity.heading_command=False env.commands.base_velocity.rel_standing_envs=0.0"; }

# name | register module | task | checkpoint | extra hydra overrides
CLIPS=(
  "lerobot_walk_0.8ms|lerobot_humanoid_register|Isaac-Velocity-Flat-LeRobotHumanoid-v0|$(ls -d $H1/*_C182)/model_19999.pt|$CAM_LR $(fwd 0.8)"
  "lerobot_run_1.3ms|lerobot_humanoid_register|Isaac-Velocity-Flat-LeRobotHumanoid-v0|$(ls -d $H1/*_C211)/model_19999.pt|$CAM_LR $(fwd 1.3)"
  "lerobot_bend_walk|lerobot_humanoid_register|Isaac-Velocity-Flat-LeRobotHumanoid-v0|$H1/2026-09-14_03-58-05/model_2999_freshopt.pt|$CAM_LR $(fwd 0.4) env.rewards.bend_down_height.weight=-10.0"
  "ainex_walk_0.8ms|ainex_register|Isaac-Velocity-Flat-AiNex-v0|$(ls -d $H1/*_C170)/model_19999.pt|$CAM_AX $(fwd 0.8)"
  "ainex_bend_walk|ainex_register|Isaac-Velocity-Flat-AiNex-v0|$HOME/logs/rsl_rl/h1_flat/2026-09-13_07-45-05/model_2999.pt|$CAM_AX $(fwd 0.3) env.rewards.bend_down_height.weight=-40.0"
  "lerobot_random_cmds|lerobot_humanoid_register|Isaac-Velocity-Flat-LeRobotHumanoid-v0|$(ls -d $H1/*_C211)/model_19999.pt|env.viewer.eye=[9.0,9.0,5.0] env.viewer.lookat=[0.0,0.0,0.0] env.viewer.origin_type=env"
)

want=" $* "
for row in "${CLIPS[@]}"; do
  IFS='|' read -r NAME REG TASK CKPT EXTRA <<<"$row"
  [ $# -gt 0 ] && [[ "$want" != *" $NAME "* ]] && continue
  [ -f "$CKPT" ] || { echo "[$NAME] missing checkpoint $CKPT"; continue; }
  echo "[$NAME] recording from $CKPT"
  VDIR="$(dirname "$CKPT")/videos/play"
  rm -f "$VDIR"/*.mp4
  # shellcheck disable=SC2086
  REGISTER_MODULE="$REG" timeout 900 "$PY" -u "$C/play_latest.py" --task "$TASK" --headless --video \
    --video_length "$STEPS" --num_envs 16 --checkpoint "$CKPT" $EXTRA > "$C/logs_videos/$NAME.log" 2>&1
  rc=$?
  MP4=$(ls -t "$VDIR"/*.mp4 2>/dev/null | head -1)
  if [ -n "$MP4" ]; then cp "$MP4" "$OUT/$NAME.mp4"; echo "[$NAME] rc=$rc -> $OUT/$NAME.mp4"
  else echo "[$NAME] rc=$rc, no video produced (see logs_videos/$NAME.log)"; fi
done
