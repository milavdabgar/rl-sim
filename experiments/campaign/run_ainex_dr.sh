#!/bin/bash
# Mass-DR sensitivity sweep on Isaac-Velocity-Flat-AiNex-v0, using the
# corrected scale-based DR range (0.7, 1.5) found tonight -- H1's inherited
# absolute add-range (-5.0, 5.0) kg was a real bug on AiNex's 0.743 kg
# body_link (see ainex_register.py). This sweep checks whether AiNex's
# excellent fixed-mass-DR result (99.73% survival) holds across a range of
# mass uncertainty, matching Darshan's F450 sweep methodology, scaled to
# AiNex's locomotion task needing more iterations than a hover task to
# show meaningful gait behavior.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
PY="$HOME/code/rl-sim/venv-isaac/bin/python"
RESULTS="$C/results_ainex_dr.tsv"
LOGDIR="$C/logs_ainex_dr"
mkdir -p "$LOGDIR"
[ -f "$RESULTS" ] || printf 'id\tlevel\tseed\trc\twall_s\tfall_rate\tsurvival\n' > "$RESULTS"

export LD_LIBRARY_PATH="$HOME/code/rl-sim/compat-libs:${LD_LIBRARY_PATH:-}"
export ISAACLAB_DIR="$HOME/code/rl-sim/references/IsaacLab"
export REGISTER_MODULE=ainex_register
export RL_LIB=rsl_rl

run_one() {
  local id="$1" lo="$2" hi="$3" seed="$4"
  local LOG="$LOGDIR/$id.log"
  local START=$(date +%s)
  cd "$C" || exit 1
  timeout 1800 "$PY" -u train_custom.py \
    --task Isaac-Velocity-Flat-AiNex-v0 --headless --num_envs 4096 --seed "$seed" --max_iterations 1200 \
    env.events.add_base_mass.params.mass_distribution_params="[$lo,$hi]" > "$LOG" 2>&1
  local RC=$?
  local END=$(date +%s)
  local fall_rate=$(grep -oE "base_contact: [0-9.]+" "$LOG" | tail -1 | grep -oE '[0-9.]+')
  local survival=$(grep -oE "time_out: [0-9.]+" "$LOG" | tail -1 | grep -oE '[0-9.]+')
  if [ "$RC" = "0" ] && grep -q '^Traceback (most recent call last):' "$LOG"; then RC=1; fi
  printf '%s\t[%s,%s]\t%s\t%s\t%s\t%s\t%s\n' "$id" "$lo" "$hi" "$seed" "$RC" "$((END-START))" "${fall_rate:-NA}" "${survival:-NA}" >> "$RESULTS"
  [ "$RC" = "0" ] && gzip -f "$LOG"
}

echo "=== AiNex mass-DR sweep starting $(date) ==="
i=0
for range in "0.9 1.1" "0.7 1.5" "0.5 2.0"; do
  for seed in 0 1; do
    id=$(printf "A%03d" "$i")
    read -r lo hi <<< "$range"
    echo "$(date '+%F %H:%M') start $id level=[$lo,$hi] seed=$seed"
    run_one "$id" "$lo" "$hi" "$seed"
    echo "$(date '+%F %H:%M') done  $id"
    i=$((i+1))
  done
done
echo "=== AiNex mass-DR sweep complete $(date) ==="
