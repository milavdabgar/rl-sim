#!/bin/bash
# Cron (*/15): when the humanoid curriculum has nothing left (queue done, backlog empty, no train_custom running),
# train + evaluate the next row of drone_queue.tsv (rlsim.quad5). refill_queue.py skips its humanoid AUTO-FILL while
# drone rows are pending or one is running, so the drone runs get the GPU first. Results: results/quad5_<name>_eval.txt
C="$HOME/code/rl-sim/experiments/campaign"; REPO="$HOME/code/rl-sim"; DQ="$C/drone_queue.tsv"; LOG="$C/drone_fill.log"
exec 8>"$C/.drone_fill.lock"; flock -n 8 || exit 0
log() { echo "$(date '+%F %H:%M') $*" >> "$LOG"; }
pgrep -f "experiments/campaign/train_custom.py" >/dev/null && exit 0
python3 - "$C" <<'PY' || exit 0
import sys, pathlib
c = pathlib.Path(sys.argv[1]); done = set((c / "state/curriculum_done.txt").read_text().split()) if (c / "state/curriculum_done.txt").exists() else set()
rows = lambda p: [l.split("\t") for l in p.read_text().splitlines()[1:] if l.strip()] if p.exists() else []
sys.exit(1 if any(r[0] not in done for r in rows(c / "curriculum_queue.tsv")) or rows(c / "backlog_queue.tsv") else 0)
PY
ROW=$(sed -n '2p' "$DQ"); [ -z "$ROW" ] && exit 0
NAME=$(cut -f1 <<< "$ROW"); ARGS=$(cut -f2 <<< "$ROW")
{ head -1 "$DQ"; tail -n +3 "$DQ"; } > "$DQ.new" && mv "$DQ.new" "$DQ"
touch "$C/.drone_running"
log "start $NAME $ARGS"
cd "$REPO" || exit 1
timeout 7200 venv-isaac/bin/python -u -m rlsim.quad5.train --name "$NAME" $ARGS > "runs/quad5/$NAME.log" 2>&1
RC=$?
CK=$(ls runs/quad5/"$NAME"/model_*.pt 2>/dev/null | sort -V | tail -1)
if [ -n "$CK" ]; then
  venv-isaac/bin/python -u -m rlsim.quad5.eval "$CK" --scenarios nominal,dr,worst,lat75,lat100,mocap2,fig8_6,fig8ff_6,fig8ff_4 > "results/quad5_${NAME}_eval.txt" 2>&1
  log "done $NAME rc=$RC eval=$? $(grep -E '^(dr|worst|lat100) ' "results/quad5_${NAME}_eval.txt" | tr '\n' ' ' | cut -c1-300)"
else
  log "done $NAME rc=$RC, no checkpoint"
fi
rm -f "$C/.drone_running"
echo "Drone filler run $NAME finished: rc=$RC, eval in results/quad5_${NAME}_eval.txt ($(sed -n '2p' "$DQ" | cut -f1) next)" | "$C/notify_session.sh"
