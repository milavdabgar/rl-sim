#!/bin/bash
MESSAGE_FILE=$1

if [ -z "$MESSAGE_FILE" ] || [ ! -f "$MESSAGE_FILE" ]; then
    echo "Usage: ./notify_claude.sh <message_file.txt>"
    exit 1
fi

tmux load-buffer -b notify "$MESSAGE_FILE"
tmux paste-buffer -b notify -t claude-orchestrator
sleep 1
tmux send-keys -t claude-orchestrator Enter
