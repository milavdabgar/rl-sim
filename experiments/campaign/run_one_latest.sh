#!/bin/bash
# One-off Block-A-on-latest re-run: same two arms as run_one.sh's Block A,
# but on Isaac Sim 6.0.1 (venv-isaac-latest + IsaacLab-latest) instead of
# stable, since the stable RTX renderer segfaults 100% of the time on the
# camera task on this Blackwell+driver-595.x combo (confirmed 2026-09-08).
# Both arms use rl_games (not rsl_rl) for consistency with each other.
# Separate results file/log dir: mixing Isaac Sim versions into the main
# campaign's results.tsv would confound the throughput/VRAM numbers.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
IL="$HOME/code/rl-sim/references/IsaacLab-latest"
PY="$HOME/code/rl-sim/venv-isaac-latest/bin/python"
RESULTS="$C/results_A_latest.tsv"
LOGDIR="$C/logs_latest"
mkdir -p "$LOGDIR"

ID="$1"; BLOCK="$2"; TASK="$3"; ENVS="$4"; SEED="$5"; ITERS="$6"

LOG="$LOGDIR/$ID.log"
CAM_FLAG=""
case "$TASK" in
  *Camera*) CAM_FLAG="--enable_cameras" ;;
esac

( while true; do nvidia-smi --query-gpu=memory.used,temperature.gpu,power.draw \
    --format=csv,noheader,nounits; sleep 2; done ) > "$LOGDIR/$ID.vram" 2>/dev/null &
POLL=$!

START=$(date +%s)
cd "$IL" || exit 1
# shellcheck disable=SC2086
timeout 900 "$PY" -u scripts/reinforcement_learning/rl_games/train.py \
    --task "$TASK" --headless $CAM_FLAG --num_envs "$ENVS" --seed "$SEED" \
    --max_iterations "$ITERS" > "$LOG" 2>&1
RC=$?
END=$(date +%s)
kill $POLL 2>/dev/null

peak_vram=$(awk -F, '{print $1}' "$LOGDIR/$ID.vram" 2>/dev/null | sort -n | tail -1)
peak_temp=$(awk -F, '{print $2}' "$LOGDIR/$ID.vram" 2>/dev/null | sort -n | tail -1)
peak_pw=$(awk -F, '{print $3}'   "$LOGDIR/$ID.vram" 2>/dev/null | sort -n | tail -1)
sps=$(grep -oE 'fps step: [0-9]+' "$LOG" | tail -1 | grep -oE '[0-9]+')
oom=$(grep -ciE 'out of memory|CUDA error' "$LOG")
if [ "$RC" = "0" ] && grep -q '^Traceback (most recent call last):' "$LOG"; then
  RC=1
fi

[ -f "$RESULTS" ] || printf 'id\tblock\ttask\tenvs\tseed\titers\trc\twall_s\tpeak_vram_mib\tpeak_temp_c\tpeak_power_w\tsteps_s\n' > "$RESULTS"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$ID" "$BLOCK" "$TASK" "$ENVS" "$SEED" "$ITERS" \
  "$RC" "$((END-START))" "${peak_vram:-NA}" "${peak_temp:-NA}" "${peak_pw:-NA}" "${sps:-NA}" >> "$RESULTS"

[ "$RC" = "0" ] && [ "$oom" = "0" ] && rm -f "$LOGDIR/$ID.vram"
[ "$RC" = "0" ] && [ "$oom" = "0" ] && gzip -f "$LOG"
exit 0
