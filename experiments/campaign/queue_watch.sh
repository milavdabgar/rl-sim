#!/bin/bash
# Hourly (cron): if queue + backlog hold < 48 GPU-hours of work, tell the live Claude session (at most every 12 h)
# so the rolling week in SCHEDULE.md gets extended long before the GPU could idle.
C="$HOME/code/rl-sim/experiments/campaign"; ST="$C/state/queue_watch_last"
read -r TOTAL Q B <<< "$(python3 "$C/refill_queue.py" --hours)"
echo "$(date '+%F %H:%M') queue_watch: ${TOTAL}h left (queue ${Q}h, backlog ${B}h)" >> "$C/state/queue_watch.log"
awk -v t="$TOTAL" 'BEGIN{exit !(t < 48)}' || exit 0
[ -f "$ST" ] && [ $(( $(date +%s) - $(cat "$ST") )) -lt 43200 ] && exit 0
date +%s > "$ST"
MSG=$(mktemp)
echo "SCHEDULE: only ${TOTAL}h of GPU work left (queue ${Q}h, backlog ${B}h) -- extend backlog_queue.tsv / SCHEDULE.md now." > "$MSG"
if tmux has-session -t rl-sim 2>/dev/null; then
  tmux load-buffer -b queue_watch "$MSG"; tmux paste-buffer -b queue_watch -t rl-sim:0.0; sleep 1; tmux send-keys -t rl-sim:0.0 Enter
fi
rm -f "$MSG"
