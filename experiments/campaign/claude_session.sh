#!/bin/bash
# Keep THIS rl-sim Claude conversation alive in tmux session "rl-sim" (2026-10-17, user request).
#   claude_session.sh start     @reboot: (re)create the session running `claude --resume <id>`, then send a check-in
#   claude_session.sh checkin   cron every 2 h: restart the session if it is gone, then paste the check-in prompt
# The check-in prompt lives in claude_checkin_prompt.txt (edit it there, not here).
C="$HOME/code/rl-sim/experiments/campaign"
SID=a8471b66-92da-4d1b-b5b5-4feecf71f41f
CLAUDE="$HOME/.local/bin/claude"
LOG="$C/state/claude_session.log"
log(){ echo "$(date '+%F %H:%M') $*" >> "$LOG"; }

ensure_session() {
  if tmux has-session -t rl-sim 2>/dev/null && pgrep -P "$(tmux list-panes -t rl-sim:0.0 -F '#{pane_pid}')" -f claude >/dev/null; then
    return 1   # already running
  fi
  tmux kill-session -t rl-sim 2>/dev/null
  tmux new-session -d -s rl-sim -x 220 -y 50 -c "$HOME/code/rl-sim" \
    "bash -lc '$CLAUDE --dangerously-skip-permissions --resume $SID; exec bash'"
  log "started tmux rl-sim: claude --resume $SID"
  sleep 60   # let the CLI load the conversation before typing into it
  return 0
}

paste() {
  local f; f=$(mktemp); printf '%s' "$1" > "$f"
  tmux load-buffer -b claude_checkin "$f"; tmux paste-buffer -b claude_checkin -t rl-sim:0.0
  sleep 1; tmux send-keys -t rl-sim:0.0 Enter; rm -f "$f"
}

case "${1:-checkin}" in
  start)
    ensure_session && paste "[auto] Machine rebooted (up since $(uptime -s)); this conversation was resumed by claude_session.sh. $(cat "$C/claude_checkin_prompt.txt")"
    ;;
  checkin)
    ensure_session && log "session was missing at check-in; restarted"
    paste "[auto 2-hourly check-in $(date '+%a %d %H:%M')] $(cat "$C/claude_checkin_prompt.txt")"
    log "check-in sent"
    ;;
esac
