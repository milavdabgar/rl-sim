#!/bin/bash
# Run ONE experiment and record structured results.
#
# Peak VRAM is sampled by a background poller, not read at the end: by the time
# the process exits it has already released everything and nvidia-smi reports
# near zero. That is the whole point of Block A, so getting it wrong would make
# the gate meaningless.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
IL="$HOME/code/rl-sim/references/IsaacLab"
PY="$HOME/code/rl-sim/venv-isaac/bin/python"

ID="$1"; BLOCK="$2"; TASK="$3"; ENVS="$4"; SEED="$5"; ITERS="$6"; EXTRA="${7:-}"

LOG="$C/logs/$ID.log"

# Camera tasks have no rsl_rl_cfg_entry_point (only rl_games/skrl) and need
# --enable_cameras or the sim raises "camera spawned without --enable_cameras".
SCRIPT="scripts/reinforcement_learning/rsl_rl/train.py"
CAM_FLAG=""
case "$TASK" in
  *Camera*) SCRIPT="scripts/reinforcement_learning/rl_games/train.py"; CAM_FLAG="--enable_cameras" ;;
esac

( while true; do nvidia-smi --query-gpu=memory.used,temperature.gpu,power.draw \
    --format=csv,noheader,nounits; sleep 2; done ) > "$C/logs/$ID.vram" 2>/dev/null &
POLL=$!

START=$(date +%s)
cd "$IL" || exit 1
# shellcheck disable=SC2086
timeout 5400 "$PY" -u "$SCRIPT" \
    --task "$TASK" --headless $CAM_FLAG --num_envs "$ENVS" --seed "$SEED" \
    --max_iterations "$ITERS" $EXTRA > "$LOG" 2>&1
RC=$?
END=$(date +%s)
kill $POLL 2>/dev/null

peak_vram=$(awk -F, '{print $1}' "$C/logs/$ID.vram" 2>/dev/null | sort -n | tail -1)
peak_temp=$(awk -F, '{print $2}' "$C/logs/$ID.vram" 2>/dev/null | sort -n | tail -1)
peak_pw=$(awk -F, '{print $3}'   "$C/logs/$ID.vram" 2>/dev/null | sort -n | tail -1)
# rsl-rl 3.1.2 prints "Computation: N steps/s"; take the last (converged) one
sps=$(grep -oE 'Computation: [0-9]+ steps/s' "$LOG" | tail -1 | grep -oE '[0-9]+')
reward=$(grep -oE 'Mean reward: *-?[0-9.]+' "$LOG" | tail -1 | grep -oE '\-?[0-9.]+$')
eplen=$(grep -oE 'Mean episode length: *[0-9.]+' "$LOG" | tail -1 | grep -oE '[0-9.]+$')
oom=$(grep -ciE 'out of memory|CUDA error' "$LOG")
# Isaac Sim's app framework can swallow an uncaught exception and still exit 0
# (confirmed: a hydra ValueError logged a full traceback but $? was 0). Don't
# trust RC alone -- a traceback in the log means the run did not succeed.
if [ "$RC" = "0" ] && grep -q '^Traceback (most recent call last):' "$LOG"; then
  RC=1
fi

printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$ID" "$BLOCK" "$TASK" "$ENVS" "$SEED" "$ITERS" \
  "$RC" "$((END-START))" "${peak_vram:-NA}" "${peak_temp:-NA}" "${peak_pw:-NA}" \
  "${sps:-NA}" "${reward:-NA}" >> "$C/results.tsv"
printf '%s\t%s\n' "$ID" "${eplen:-NA}" >> "$C/eplen.tsv"

# keep the vram trace only if something went wrong -- 79 traces is noise
[ "$RC" = "0" ] && [ "$oom" = "0" ] && rm -f "$C/logs/$ID.vram"
[ "$RC" = "0" ] && [ "$oom" = "0" ] && gzip -f "$LOG"
exit 0
