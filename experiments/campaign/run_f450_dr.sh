#!/bin/bash
# Mass-DR sweep on Isaac-F450-Direct-v0 (the REAL F450 frame, not the
# generic Crazyflie-class proxy run_quadcopter_dr.sh used). Darshan's
# headline finding (realistic mass ranges show no clear reward
# degradation; only an extreme 10x range does) was established on the
# generic asset -- this repeats the same sweep methodology directly on
# his actual hardware's frame/inertia to check whether that finding
# transfers, now that the real F450 conversion+training pipeline works.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
PY="$HOME/code/rl-sim/venv-isaac/bin/python"
RESULTS="$C/results_f450_dr.tsv"
LOGDIR="$C/logs_f450_dr"
mkdir -p "$LOGDIR"
[ -f "$RESULTS" ] || printf 'id\tlevel\tseed\trc\twall_s\treward\n' > "$RESULTS"

export LD_LIBRARY_PATH="$HOME/code/rl-sim/compat-libs:${LD_LIBRARY_PATH:-}"
export ISAACLAB_DIR="$HOME/code/rl-sim/references/IsaacLab"
export REGISTER_MODULE=f450_register
export RL_LIB=rl_games

run_one() {
  local id="$1" lo="$2" hi="$3" seed="$4"
  local LOG="$LOGDIR/$id.log"
  local START=$(date +%s)
  cd "$C" || exit 1
  timeout 300 "$PY" -u train_custom.py \
    --task Isaac-F450-Direct-v0 --headless --num_envs 1024 --seed "$seed" --max_iterations 200 \
    env.events.robot_scale_mass.params.mass_distribution_params="[$lo,$hi]" > "$LOG" 2>&1
  local RC=$?
  local END=$(date +%s)
  local reward=$(grep -oE "rew_-?[0-9.]+\." "$LOG" | tail -1 | grep -oE '\-?[0-9.]+' | head -1)
  if [ "$RC" = "0" ] && grep -q '^Traceback (most recent call last):' "$LOG"; then RC=1; fi
  printf '%s\t[%s,%s]\t%s\t%s\t%s\t%s\n' "$id" "$lo" "$hi" "$seed" "$RC" "$((END-START))" "${reward:-NA}" >> "$RESULTS"
  [ "$RC" = "0" ] && gzip -f "$LOG"
}

echo "=== F450 mass-DR sweep starting $(date) ==="
i=0
for range in "1.0 1.0" "0.9 1.1" "0.7 1.3" "0.5 1.5" "0.3 3.0"; do
  for seed in 0 1 2; do
    id=$(printf "F%03d" "$i")
    read -r lo hi <<< "$range"
    echo "$(date '+%F %H:%M') start $id level=[$lo,$hi] seed=$seed"
    run_one "$id" "$lo" "$hi" "$seed"
    echo "$(date '+%F %H:%M') done  $id"
    i=$((i+1))
  done
done
echo "=== F450 mass-DR sweep complete $(date) ==="
