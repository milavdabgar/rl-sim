#!/bin/bash
# Block until the humanoid lane is idle (2026-11-18): no train_custom.py running AND no undone row left in
# curriculum_queue.tsv, checked twice 10 minutes apart. Heavy testbed-lane jobs (diffusion) start with this, so they
# never share the GPU with humanoid training (7x slowdown, and two Xid 13 faults on 17 Nov while both ran).
# The 15 Nov gate only checked for a running process and slipped in while a humanoid run was restarting.
C=$(cd "$(dirname "$0")" && pwd)
busy() {
  pgrep -f "[v]env-isaac(-6)?/bin/python.*train_(custom|latest)[.]py" >/dev/null && return 0
  awk -F'\t' 'NR>1{print $1}' "$C/curriculum_queue.tsv" | while read -r id; do
    grep -qxF "$id" "$C/state/curriculum_done.txt" || { echo pending; break; }
  done | grep -q pending
}
while :; do
  if ! busy; then
    sleep 600
    busy || break
  fi
  sleep 300
done
date '+humanoid lane idle at %F %T'
