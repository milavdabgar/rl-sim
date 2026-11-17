#!/bin/bash
# Usage, as the first step of a testbed_queue.tsv row:  experiments/campaign/defer_until_humanoid_idle.sh NAME && <job>
# (2026-11-18) If the humanoid lane is busy (train_custom.py running, or an undone row left in curriculum_queue.tsv),
# put this row back at the end of testbed_queue.tsv (the row is kept in deferred/NAME.tsv) and exit 3, so the job is
# re-tried at a later tick instead of waiting inside testbed_fill.sh's 24 h timeout. Idle: exit 0 and the job starts.
C=$(cd "$(dirname "$0")" && pwd)
NAME=$1
ROW="$C/deferred/$NAME.tsv"
Q="$C/testbed_queue.tsv"
busy() {
  pgrep -f "[v]env-isaac(-6)?/bin/python.*train_(custom|latest)[.]py" >/dev/null && return 0
  awk -F'\t' 'NR>1{print $1}' "$C/curriculum_queue.tsv" | while read -r id; do
    grep -qxF "$id" "$C/state/curriculum_done.txt" || { echo pending; break; }
  done | grep -q pending
}
if busy; then
  [ -f "$ROW" ] || { echo "no saved row $ROW"; exit 2; }
  grep -qP "^$NAME\t" "$Q" || { cat "$Q" "$ROW" > "$Q.new" && mv "$Q.new" "$Q"; }
  echo "humanoid lane busy: $NAME deferred to a later tick"
  exit 3
fi
echo "humanoid lane idle: starting $NAME"
