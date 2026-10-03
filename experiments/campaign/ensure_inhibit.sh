#!/bin/sh
# Keep a systemd sleep inhibitor alive for the RL training queue (cron: @reboot + every 15 min).
# Pattern uses [r] so pgrep never matches this script's own command line.
pgrep -f "who=[r]l-sim" >/dev/null && exit 0
nohup /usr/bin/systemd-inhibit --what=sleep:idle:handle-lid-switch --who=rl-sim --why="RL training queue" --mode=block sleep infinity >/dev/null 2>&1 &
