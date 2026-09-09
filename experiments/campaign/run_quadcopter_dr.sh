#!/bin/bash
# Mass-DR sweep on Isaac-Quadcopter-DR-Direct-v0 (GPU-native, Crazyflie-class
# quadcopter). SSIP-relevant: informs Darshan's F450 drone build (does mass
# uncertainty -- payload, battery, prop wear -- degrade hover/position-
# tracking, and at what range does it start). See quadcopter_dr_register.py
# for the calibration caveat (thrust reference taken from env 0's mass).
set -u
C="$HOME/code/rl-sim/experiments/campaign"
IL="$HOME/code/rl-sim/references/IsaacLab"
PY="$HOME/code/rl-sim/venv-isaac/bin/python"
RESULTS="$C/results_quadcopter_dr.tsv"
LOGDIR="$C/logs_quadcopter_dr"
mkdir -p "$LOGDIR"
[ -f "$RESULTS" ] || printf 'id\tlevel\tseed\trc\twall_s\tpeak_vram_mib\treward\n' > "$RESULTS"

run_one() {
  local id="$1" lo="$2" hi="$3" seed="$4"
  local LOG="$LOGDIR/$id.log"
  ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done ) > "$LOGDIR/$id.vram" 2>/dev/null &
  local POLL=$!
  local START=$(date +%s)
  cd "$IL" || exit 1
  timeout 300 "$PY" -u "$C/train_quadcopter_dr.py" \
    --task Isaac-Quadcopter-DR-Direct-v0 --headless --num_envs 1024 --seed "$seed" --max_iterations 200 \
    env.events.robot_scale_mass.params.mass_distribution_params="[$lo,$hi]" > "$LOG" 2>&1
  local RC=$?
  local END=$(date +%s)
  kill $POLL 2>/dev/null
  local peak_vram=$(awk -F, '{print $1}' "$LOGDIR/$id.vram" 2>/dev/null | sort -n | tail -1)
  local reward=$(grep -oE "rew_-?[0-9.]+\." "$LOG" | tail -1 | grep -oE '\-?[0-9.]+' | head -1)
  if [ "$RC" = "0" ] && grep -q '^Traceback (most recent call last):' "$LOG"; then RC=1; fi
  printf '%s\t[%s,%s]\t%s\t%s\t%s\t%s\t%s\n' "$id" "$lo" "$hi" "$seed" "$RC" "$((END-START))" "${peak_vram:-NA}" "${reward:-NA}" >> "$RESULTS"
  [ "$RC" = "0" ] && rm -f "$LOGDIR/$id.vram" && gzip -f "$LOG"
}

i=0
for range in "1.0 1.0" "0.9 1.1" "0.7 1.3" "0.5 1.5" "0.3 3.0"; do
  for seed in 0 1 2; do
    id=$(printf "Q%03d" "$i")
    read -r lo hi <<< "$range"
    echo "$(date '+%F %H:%M') start $id level=[$lo,$hi] seed=$seed"
    run_one "$id" "$lo" "$hi" "$seed"
    echo "$(date '+%F %H:%M') done  $id"
    i=$((i+1))
  done
done
echo "=== sweep complete ==="
