#!/bin/bash
# Run ONE curriculum experiment. Analogous to run_one.sh, but for the
# custom SSIP-hardware tasks (which need REGISTER_MODULE injection via
# train_custom.py, not the stock run_one.sh path).
set -u
C="$HOME/code/rl-sim/experiments/campaign"
PY="$HOME/code/rl-sim/venv-isaac/bin/python"
LOGDIR="$C/logs_curriculum"
mkdir -p "$LOGDIR"

ID="$1" REGISTER="$2" TASK="$3" ENVS="$4" SEED="$5" ITERS="$6" MASS_LO="$7" MASS_HI="$8" EXTRA="${9:-}"

export LD_LIBRARY_PATH="$HOME/code/rl-sim/compat-libs:${LD_LIBRARY_PATH:-}"
export ISAACLAB_DIR="$HOME/code/rl-sim/references/IsaacLab"
export RL_LIB=rsl_rl
export REGISTER_MODULE="$REGISTER"

LOG="$LOGDIR/$ID.log"
START=$(date +%s)
# shellcheck disable=SC2086
timeout 5400 "$PY" -u "$C/train_custom.py" \
  --task "$TASK" --headless --num_envs "$ENVS" --seed "$SEED" --max_iterations "$ITERS" \
  env.events.add_base_mass.params.mass_distribution_params="[$MASS_LO,$MASS_HI]" $EXTRA \
  > "$LOG" 2>&1
RC=$?
END=$(date +%s)

reward=$(grep -oE "Mean reward: *-?[0-9.]+" "$LOG" | tail -1 | grep -oE '\-?[0-9.]+$')
fall_rate=$(grep -oE "base_contact: [0-9.]+" "$LOG" | tail -1 | grep -oE '[0-9.]+')
action_rate=$(grep -oE "action_rate_l2: -?[0-9.]+" "$LOG" | tail -1 | grep -oE '\-?[0-9.]+$')
if [ "$RC" = "0" ] && grep -q '^Traceback (most recent call last):' "$LOG"; then RC=1; fi

RESULTS="$C/results_curriculum.tsv"
[ -f "$RESULTS" ] || printf 'id\tregister\ttask\tenvs\tseed\titers\tmass_range\trc\twall_s\treward\tfall_rate\taction_rate_l2\n' > "$RESULTS"
printf '%s\t%s\t%s\t%s\t%s\t%s\t[%s,%s]\t%s\t%s\t%s\t%s\t%s\n' \
  "$ID" "$REGISTER" "$TASK" "$ENVS" "$SEED" "$ITERS" "$MASS_LO" "$MASS_HI" \
  "$RC" "$((END-START))" "${reward:-NA}" "${fall_rate:-NA}" "${action_rate:-NA}" >> "$RESULTS"

[ "$RC" = "0" ] && gzip -f "$LOG"
exit 0
