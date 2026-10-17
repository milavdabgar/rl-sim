#!/bin/bash
# Type a message into the rl-sim Claude session AND submit it (2026-10-17 fix: tmux paste-buffer + Enter left the
# messages sitting unsent in the input box -- the bracketed paste swallowed the Enter). Now: one line, typed
# literally, then Enter after a pause; re-press Enter (up to 3x) while the text is still visible in the prompt line.
# Usage: notify_session.sh "message"   (or message on stdin)
T=rl-sim:0.0
tmux has-session -t rl-sim 2>/dev/null || exit 0
MSG="${1:-$(cat)}"
MSG=$(tr '\n\t' '  ' <<<"$MSG" | tr -s ' ')
tmux send-keys -t "$T" -l -- "$MSG"
KEY=$(cut -c1-30 <<<"$MSG")
for i in 1 2 3; do
  sleep 2
  tmux send-keys -t "$T" Enter
  sleep 2
  # still in the prompt box? (the last lines of the pane show the input area)
  tmux capture-pane -p -t "$T" | tail -6 | grep -qF -- "$KEY" || exit 0
done
