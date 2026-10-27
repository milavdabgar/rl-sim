#!/bin/bash
# Kills a hung train_custom.py process so curriculum.sh's own loop (which is blocked
# synchronously waiting on it, holding its flock the whole time) can notice the child
# died and move on to the next queued experiment -- without this, a hung process (e.g.
# after a "CUDA error: the launch timed out" crash that doesn't cleanly exit the Python
# process) blocks the entire queue for up to its full timeout (41800s = ~11.6hr for a
# 20000-iteration run), since curriculum.sh's own single-flight lock can't be released
# or inspected by a fresh cron tick while the original instance is still alive and
# blocked on its child.
#
# Runs independently of curriculum.sh's own flock (does not try to acquire it) -- it only
# needs to know if a train_custom.py process exists and whether its log is stale.
#
# Added 2026-09-18 after manually catching exactly this failure mode once (C169: hung
# ~12 minutes after a CUDA launch-timeout crash, with 0% GPU utilization, before being
# manually killed) -- this automates that same detection+kill so it doesn't need a human
# watching every hour.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
STALE_MINUTES=5   # 2026-10-27: was 15; startup to the first iteration takes ~20 s and iterations log every ~1.5 s, so 5 min of silence is a hang (Xid 8), and each minute here is GPU time lost per hang

PID=$(pgrep -f "venv-isaac(-6)?/bin/python.*train_(custom|latest)\.py" | tail -1)
[ -z "$PID" ] && exit 0  # nothing running, nothing to do

# Find the most recently-modified curriculum log -- that's the active experiment's log.
LATEST_LOG=$(find "$C/logs_curriculum" -maxdepth 1 -name "*.log" -printf '%T@ %p\n' 2>/dev/null \
  | sort -rn | head -1 | cut -d' ' -f2-)
[ -z "$LATEST_LOG" ] && exit 0  # no log to check against, don't guess

LOG_AGE_MIN=$(( ( $(date +%s) - $(stat -c %Y "$LATEST_LOG") ) / 60 ))
if [ "$LOG_AGE_MIN" -ge "$STALE_MINUTES" ]; then
  echo "$(date '+%F %H:%M') watchdog: $LATEST_LOG stale for ${LOG_AGE_MIN}min while PID $PID still running -- killing" >> "$C/curriculum.log"
  # Kill the whole process group so the bash wrapper (curriculum_run_one.sh) and the
  # timeout(1) wrapper around python die too, letting curriculum_run_one.sh's own
  # `timeout ... > log` invocation return control to curriculum.sh's waiting loop.
  pkill -9 -f "venv-isaac(-6)?/bin/python.*train_(custom|latest)\.py"
fi
