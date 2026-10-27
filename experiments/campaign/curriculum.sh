#!/bin/bash
# Humanoid curriculum orchestrator (see HUMANOID_CURRICULUM.md). Same shape
# as campaign.sh: single-flight via flock, resumable via state/ markers,
# restarted by cron on a watchdog and on @reboot. Runs whatever is next in
# curriculum_queue.tsv and stops cleanly when it's empty -- append more rows
# to curriculum_queue.tsv at any time (next stage's experiments, more seeds,
# etc.) and the next cron tick picks them up automatically. No need to ask
# for "what next" -- add to the queue instead.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
REPO="$HOME/code/rl-sim"
mkdir -p "$C/state"
exec 9>"$C/.curriculum.lock"; flock -n 9 || exit 0

log(){ echo "$(date '+%F %H:%M') $*" >> "$C/curriculum.log"; }

commit(){
  ( cd "$REPO" || exit 0
    if [ -n "$(git diff --cached --name-only)" ]; then
      log "commit($1): index not empty, skipped"; exit 0; fi
    git add -- experiments/campaign 2>/dev/null || true
    n=$(git diff --cached --name-only | wc -l)
    [ "$n" -eq 0 ] && exit 0
    git commit -q -F - <<EOF
data(rl): curriculum $1 ($(grep -c . "$C/state/curriculum_done.txt" 2>/dev/null) of $(( $(wc -l < "$C/curriculum_queue.tsv") - 1 )) queued)

Automatic snapshot from the unattended humanoid curriculum runner. Results
accumulate in results_curriculum.tsv; see HUMANOID_CURRICULUM.md for the plan.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01TAKd2dWeCoccktKAPBmUZW
EOF
    log "commit($1): $n files as $(git rev-parse --short HEAD)" )
}

touch "$C/state/curriculum_done.txt"

# Don't contend with a manually-launched Isaac Lab run (e.g. stage1b_smoothness_push.sh)
# that isn't under this lock. One Isaac Sim process on a 16GB card at a time, always.
# Pattern must be specific to the actual python invocation -- a bare "train_custom.py"
# substring match caught this script's OWN diagnostic shell commands mentioning that
# string in passing (confirmed live: false-positive skips with nothing real running).
if pgrep -f "venv-isaac(-6)?/bin/python.*train_(custom|latest)\.py" >/dev/null 2>&1; then
  log "another train_custom.py already running -- skipping this tick"
  exit 0
fi

SINCE_COMMIT=0
while :; do
  # IFS= read -r (no splitting at all) rather than IFS=$'\t' read -r id rest --
  # bash treats tab as IFS whitespace, which collapses a run of tabs (an empty
  # field) exactly the way campaign.sh's own comments describe as a confirmed
  # past bug. Extract id with cut, which does not collapse empty fields.
  NEXT=$(awk -F'\t' 'NR>1{print}' "$C/curriculum_queue.tsv" | while IFS= read -r line; do
           id=$(cut -f1 <<<"$line")
           grep -qxF "$id" "$C/state/curriculum_done.txt" || { echo "$line"; break; }; done)
  # Never idle (2026-10-17): an empty queue pulls the next pre-planned row from backlog_queue.tsv, or an AUTO-FILL row.
  if [ -z "$NEXT" ]; then
    R=$(python3 "$C/refill_queue.py" 2>>"$C/curriculum.log")
    if [ -n "$R" ]; then log "$R"; continue; fi
    log "curriculum queue empty -- idle until more rows are added"; commit progress; break
  fi

  id=$(cut -f1 <<<"$NEXT"); register=$(cut -f2 <<<"$NEXT"); task=$(cut -f3 <<<"$NEXT")
  envs=$(cut -f4 <<<"$NEXT"); seed=$(cut -f5 <<<"$NEXT"); iters=$(cut -f6 <<<"$NEXT")
  mlo=$(cut -f7 <<<"$NEXT"); mhi=$(cut -f8 <<<"$NEXT"); extra=$(cut -f9 <<<"$NEXT"); note=$(cut -f10 <<<"$NEXT")
  log "start $id [$register] $note"
  "$C/curriculum_run_one.sh" "$id" "$register" "$task" "$envs" "$seed" "$iters" "$mlo" "$mhi" "$extra"
  # 2026-10-27: GPU hangs (Xid 8: C355, C357, C364, C365) leave a run killed by watchdog_stale_training.sh partway
  # through; it used to be marked done and needed a manual re-queue. If the newest checkpoint is short of the budget,
  # leave the row undone so the next loop resumes it (run_one picks up the checkpoint), at most 3 times per ID.
  LAST=$(find "$C"/logs/rsl_rl/*/*"_${id}" -maxdepth 1 -name 'model_*.pt' -size +0c 2>/dev/null \
    | sed -E 's/.*model_([0-9]+)\.pt$/\1/' | grep -E '^[0-9]+$' | sort -n | tail -1)
  TRIES=$(grep -cxF "$id" "$C/state/curriculum_retries.txt" 2>/dev/null || true)
  if [ -n "$LAST" ] && [ "$LAST" -lt $((iters - 1)) ] && [ "${TRIES:-0}" -lt 3 ]; then
    echo "$id" >> "$C/state/curriculum_retries.txt"
    log "incomplete $id (newest checkpoint model_$LAST of $iters) -- resuming, retry $(( ${TRIES:-0} + 1 ))/3"
    continue
  fi
  echo "$id" >> "$C/state/curriculum_done.txt"
  log "done  $id"

  SINCE_COMMIT=$((SINCE_COMMIT+1))
  if [ "$SINCE_COMMIT" -ge 2 ]; then commit progress; SINCE_COMMIT=0; fi
done
