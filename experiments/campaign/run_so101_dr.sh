#!/bin/bash
# Arm-mass DR sensitivity sweep on Isaac-Reach-SO101-DR-v0, same methodology
# as run_f450_dr.sh -- the +/-30% scale range (0.7, 1.3) is already the fixed
# default in so101_arm_register.py's SO101DREventCfg, but was only ever
# smoketested (5.5s, 7680 steps), never trained to convergence or swept
# across ranges. This checks where mass uncertainty starts to hurt reach
# accuracy on Bhavin's actual arm, using the validated low-orientation-weight
# config (train_run6_final: 0.24m position error baseline).
set -u
C="$HOME/code/rl-sim/experiments/campaign"
PY="$HOME/code/rl-sim/venv-isaac/bin/python"
RESULTS="$C/results_so101_dr.tsv"
LOGDIR="$C/logs_so101_dr"
mkdir -p "$LOGDIR"
[ -f "$RESULTS" ] || printf 'id\tlevel\tseed\trc\twall_s\tpos_error\treward\n' > "$RESULTS"

export LD_LIBRARY_PATH="$HOME/code/rl-sim/compat-libs:${LD_LIBRARY_PATH:-}"
export ISAACLAB_DIR="$HOME/code/rl-sim/references/IsaacLab"
export REGISTER_MODULE=so101_arm_register
export RL_LIB=rsl_rl

run_one() {
  local id="$1" lo="$2" hi="$3" seed="$4"
  local LOG="$LOGDIR/$id.log"
  local START=$(date +%s)
  cd "$C" || exit 1
  timeout 900 "$PY" -u train_custom.py \
    --task Isaac-Reach-SO101-DR-v0 --headless --num_envs 4096 --seed "$seed" --max_iterations 800 \
    env.events.arm_scale_mass.params.mass_distribution_params="[$lo,$hi]" > "$LOG" 2>&1
  local RC=$?
  local END=$(date +%s)
  local pos_error=$(grep -oE "position_error: [0-9.]+" "$LOG" | tail -1 | grep -oE '[0-9.]+')
  local reward=$(grep -oE "Mean reward: *-?[0-9.]+" "$LOG" | tail -1 | grep -oE '\-?[0-9.]+$')
  if [ "$RC" = "0" ] && grep -q '^Traceback (most recent call last):' "$LOG"; then RC=1; fi
  printf '%s\t[%s,%s]\t%s\t%s\t%s\t%s\t%s\n' "$id" "$lo" "$hi" "$seed" "$RC" "$((END-START))" "${pos_error:-NA}" "${reward:-NA}" >> "$RESULTS"
  [ "$RC" = "0" ] && gzip -f "$LOG"
}

echo "=== SO-101 arm mass-DR sweep starting $(date) ==="
i=0
for range in "1.0 1.0" "0.9 1.1" "0.7 1.3" "0.5 1.5" "0.3 3.0"; do
  for seed in 0 1 2; do
    id=$(printf "S%03d" "$i")
    read -r lo hi <<< "$range"
    echo "$(date '+%F %H:%M') start $id level=[$lo,$hi] seed=$seed"
    run_one "$id" "$lo" "$hi" "$seed"
    echo "$(date '+%F %H:%M') done  $id"
    i=$((i+1))
  done
done
echo "=== SO-101 arm mass-DR sweep complete $(date) ==="
