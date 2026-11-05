#!/bin/bash
# Cron (*/15): runs the next row of testbed_queue.tsv (name, command, note), one at a time, alongside the Isaac queue:
# cart-pole, pendulum, SO-101. Output: results/testbed_<name>.txt, one line per run in testbed_fill.log. Stops taking rows
# below 15 GB free so a long unattended stretch cannot fill the disk.
C="$HOME/code/rl-sim/experiments/campaign"; REPO="$HOME/code/rl-sim"; Q="$C/testbed_queue.tsv"; LOG="$C/testbed_fill.log"
exec 7>"$C/.testbed_fill.lock"; flock -n 7 || exit 0
log() { echo "$(date '+%F %H:%M') $*" >> "$LOG"; }
FREE=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc 0-9)
[ "$FREE" -lt 15 ] && { log "disk low (${FREE} GB free), not starting"; exit 0; }
ROW=$(sed -n '2p' "$Q"); [ -z "$ROW" ] && exit 0
NAME=$(cut -f1 <<< "$ROW"); CMD=$(cut -f2 <<< "$ROW")
{ head -1 "$Q"; tail -n +3 "$Q"; } > "$Q.new" && mv "$Q.new" "$Q"
log "start $NAME"
cd "$REPO" || exit 1
MUJOCO_GL=egl timeout 86400 bash -c "$CMD" > "results/testbed_$NAME.txt" 2>&1
log "done $NAME rc=$? $(grep -E '^success|saved|randomized' "results/testbed_$NAME.txt" | tail -2 | tr '\n' ' ' | cut -c1-200)"
