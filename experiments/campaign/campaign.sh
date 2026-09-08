#!/bin/bash
# Campaign orchestrator. Runs pending experiments one at a time, commits
# results periodically, regenerates the report.
#
# Single-flight via flock, resumable via state/ markers, restarted by cron on a
# watchdog and on @reboot -- the same shape as ~/.cache/overnight/run.sh, which
# survived two reboots and a 7.5-hour power cut without losing work.
#
# One experiment at a time, deliberately: two Isaac Sim processes on a 16GB card
# would contend for VRAM and make every peak_vram number meaningless, and Block A
# exists precisely to measure peak VRAM.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
REPO="$HOME/code/rl-sim"
exec 9>"$C/.lock"; flock -n 9 || exit 0

log(){ echo "$(date '+%F %H:%M') $*" >> "$C/campaign.log"; }

[ -f "$C/results.tsv" ] || printf 'id\tblock\ttask\tenvs\tseed\titers\trc\twall_s\tpeak_vram_mib\tpeak_temp_c\tpeak_power_w\tsteps_s\treward\n' > "$C/results.tsv"

commit(){
  ( cd "$REPO" || exit 0
    # rl-sim is shared with other work; stage ONLY the campaign directory
    if [ -n "$(git diff --cached --name-only)" ]; then
      log "commit($1): index not empty, skipped"; exit 0; fi
    git add -- experiments/campaign 2>/dev/null || true
    n=$(git diff --cached --name-only | wc -l)
    [ "$n" -eq 0 ] && exit 0
    git commit -q -F - <<EOF
data(rl): campaign $1 ($(grep -c . "$C/state/done.txt" 2>/dev/null) of $(( $(wc -l < "$C/queue.tsv") - 1 )) experiments)

Automatic snapshot from the unattended Isaac Lab campaign. Results accumulate
in results.tsv; REPORT.md is regenerated each cycle.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01TAKd2dWeCoccktKAPBmUZW
EOF
    log "commit($1): $n files as $(git rev-parse --short HEAD)" )
}

touch "$C/state/done.txt"
SINCE_COMMIT=0
while :; do
  NEXT=$(awk -F'\t' 'NR>1{print}' "$C/queue.tsv" | while IFS=$'\t' read -r id rest; do
           grep -qxF "$id" "$C/state/done.txt" || { echo "$id	$rest"; break; }; done)
  [ -z "$NEXT" ] && { log "queue empty -- campaign complete"; commit final; "$C/report.sh"; touch "$C/state/COMPLETE"; break; }

  # NOT `IFS=$'\t' read -r ... <<< "$NEXT"`: bash's read treats tab as "IFS
  # whitespace" and collapses consecutive tabs, so an empty `extra` field
  # silently absorbs `note` into it -- confirmed live, it turned "no-camera
  # control at 128 envs" into a bogus Hydra override and broke 5 experiments.
  # cut -f does not collapse empty fields.
  id=$(cut -f1 <<<"$NEXT"); block=$(cut -f2 <<<"$NEXT"); task=$(cut -f3 <<<"$NEXT")
  envs=$(cut -f4 <<<"$NEXT"); seed=$(cut -f5 <<<"$NEXT"); iters=$(cut -f6 <<<"$NEXT")
  extra=$(cut -f7 <<<"$NEXT"); note=$(cut -f8 <<<"$NEXT")
  log "start $id [$block] $note"
  "$C/run_one.sh" "$id" "$block" "$task" "$envs" "$seed" "$iters" "$extra"
  echo "$id" >> "$C/state/done.txt"
  log "done  $id"

  SINCE_COMMIT=$((SINCE_COMMIT+1))
  if [ "$SINCE_COMMIT" -ge 5 ]; then "$C/report.sh"; commit progress; SINCE_COMMIT=0; fi
done
