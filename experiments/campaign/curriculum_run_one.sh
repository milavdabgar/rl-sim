#!/bin/bash
# Run ONE curriculum experiment. Analogous to run_one.sh, but for the
# custom SSIP-hardware tasks (which need REGISTER_MODULE injection via
# train_custom.py, not the stock run_one.sh path).
set -u
C="$HOME/code/rl-sim/experiments/campaign"
PY="$HOME/code/rl-sim/venv-isaac/bin/python"
LOGDIR="$C/logs_curriculum"
mkdir -p "$LOGDIR"

# Fix (2026-09-14): IsaacLab's rsl_rl train.py resolves its checkpoint log directory as a
# path RELATIVE TO THE PROCESS'S CWD ("logs/rsl_rl/<experiment_name>"), not relative to
# this script. This script never used to cd anywhere, so the actual resolved location
# depended entirely on whatever cwd the invoking shell happened to have -- cron's default
# (typically $HOME, giving ~/logs/rsl_rl/...) vs a manual `bash curriculum.sh` run from a
# shell already cd'd into $C (giving $C/logs/rsl_rl/...). This silently split checkpoints
# across two locations for the whole campaign's history, discovered tonight while trying to
# resume training from a specific past checkpoint by path (see HUMANOID_CURRICULUM.md).
# Standardizing on $C from here on so future checkpoint lookups are predictable.
cd "$C" || exit 1

ID="$1" REGISTER="$2" TASK="$3" ENVS="$4" SEED="$5" ITERS="$6" MASS_LO="$7" MASS_HI="$8" EXTRA="${9:-}"

export LD_LIBRARY_PATH="$HOME/code/rl-sim/compat-libs:${LD_LIBRARY_PATH:-}"
export ISAACLAB_DIR="$HOME/code/rl-sim/references/IsaacLab"
export RL_LIB=rsl_rl
export REGISTER_MODULE="$REGISTER"

LOG="$LOGDIR/$ID.log"
START=$(date +%s)
# 2s/iter (observed recurrent-policy runs: ~0.66s/iter at 4096 envs) plus a
# 1800s floor/margin, so longer-budget experiments (e.g. C041's 9000 iters)
# aren't killed mid-run by a fixed timeout sized for the earlier 3000-iter batches.
TIMEOUT_S=$(( ITERS * 2 + 1800 ))

# Power-cut resilience (2026-09-18): this machine loses power unpredictably (confirmed
# recurring, not a one-off), which kills long unattended runs mid-training -- cron's own
# @reboot trigger restarts curriculum.sh fine, but curriculum_run_one.sh itself always
# launched a FRESH train_custom.py with no memory of prior progress, discarding however
# many iterations had already completed on a long (e.g. 20000-iteration) polish-phase run.
# Tagging each run with a predictable run_name (agent.run_name=$ID, appended to rsl_rl's
# own "{timestamp}_{run_name}" folder convention) makes it possible to find and resume
# this exact experiment's own last checkpoint on a retry, rather than always restarting
# from iteration 0.
#
# Fix (2026-09-20): a power cut can land mid-write of a checkpoint file itself, leaving
# a 0-byte model_*.pt on disk (confirmed on C183: model_1900.pt was 0 bytes, torch.load
# died with "EOFError: Ran out of input" on the resume attempt, permanently killing the
# run at ~10% progress since curriculum.sh marks it done regardless of exit code). Filter
# these out with `-size +0c` so resume falls back to the last checkpoint that actually
# finished writing (e.g. model_1850.pt) instead of the newest-by-name one, which may be
# garbage. Doesn't catch a non-zero but truncated file (rarer -- torch.save's default
# pickle writer buffers most of the tensor data before flushing) -- not worth the added
# complexity of an actual load-and-verify pass for a case that hasn't been observed yet.
# Stack selection (2026-09-28): a queue row whose extra overrides contain STACK=isaac6 runs on the
# Isaac Sim 6.1 / Isaac Lab 3.0.0-EA evaluation stack (venv-isaac-6 + train_latest.py, which installs
# the same NaN-abort and physics-guard safety nets). Everything else stays on the stable 5.1 stack.
LAUNCHER="$C/train_custom.py"; HEADLESS="--headless"; STACK=isaac5
if [[ " $EXTRA " == *" STACK=isaac6 "* ]]; then
  STACK=isaac6
  EXTRA="${EXTRA//STACK=isaac6/}"
  PY="$HOME/code/rl-sim/venv-isaac-6/bin/python"
  LAUNCHER="$C/train_latest.py"
  HEADLESS=""   # Isaac Lab 3 is headless by default and rejects --headless
  export OMNI_KIT_ACCEPT_EULA=YES VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
echo "[STACK] $STACK ($PY)" >> "$LOG"
# Lazy warm start (2026-10-17): a row whose overrides contain WARM=<SRC_ID> starts from SRC's final policy, copied
# when the row STARTS (so rows can be queued before their source run has finished). Skipped if this ID already
# has a checkpoint (power-cut resume); if SRC has no checkpoint the run trains from scratch and the log says so.
# WARM=C320|C321 picks, among the listed runs, the one with the lowest final fall rate in results_curriculum.tsv.
WARM_SRC=$(grep -oE '(^| )WARM=C[0-9]+(\|C[0-9]+)*' <<<" $EXTRA" | sed 's/.*WARM=//')
if [[ "$WARM_SRC" == *"|"* ]]; then
  CANDS="$WARM_SRC"
  # 2026-10-19: prefer auto_eval's deterministic fall rate (training falls include PPO action noise and misranked
  # C320/C321); use training falls only if some candidate has no det_fall_rate yet.
  # 2026-10-23: C347 started minutes after C346 finished, before cron's auto_eval had scored C346; the fallback to
  # training falls picked C346, which had stopped touching. Run auto_eval now (flock'd, so it no-ops while cron's copy
  # runs) until every finished candidate has a row, for up to an hour.
  DONE_CANDS=$(tr '|' '\n' <<<"$CANDS" | while read -r c; do grep -qxF "$c" "$C/state/curriculum_done.txt" && echo "$c"; done)
  for _ in $(seq 120); do
    MISSING=$(for c in $DONE_CANDS; do grep -qP "^$c\t" "$C/results_desi/auto_eval.tsv" || echo "$c"; done)
    [ -z "$MISSING" ] && break
    [ -z "${WAITED:-}" ] && echo "[WARM] waiting for auto_eval of" $MISSING >> "$LOG" && WAITED=1
    "$C/results_desi/auto_eval.sh" >/dev/null 2>&1; sleep 30
  done
  DET=$(tr '|' '\n' <<<"$CANDS" | while read -r c; do
          grep -P "^$c\t" "$C/results_desi/auto_eval.tsv" 2>/dev/null | tail -1 | python3 -c "
import re,sys
l=sys.stdin.read(); f=re.findall(r'det_fall_rate=([0-9.]+)',l); c=re.findall(r'contact_frac=([0-9.]+)',l)
# 2026-10-21: C340 stopped touching (contact 0) and won on falls alone; a touch run below 30% contact scores 1.0
# 2026-10-22: C330-C342 stopped walking (0 m/s at a 0.4 command) and won on falls alone; walk_speed < 0.2 scores 1.0
# 2026-10-23: the push chain slowed the same way (C329 0.36, C344 0.34, C348 0.24 m/s at a 0.4 command): a run filmed
# at vx=0.4 below 0.25 m/s scores 1.0
# 2026-10-25: the touch chain won on falls while pressing ever harder (C350 48 N, C354 367 N, C356 429 N, box tipped):
# a touch run peaking above 300 N scores 1.0
# 2026-10-26: C358 (0.345 m/s, 5.4%) would beat C355 (0.41 m/s, 5.7%) on a noise-level fall gap; walkers now score
# det_fall_rate + 0.5 x (0.4 - speed), so each 0.02 m/s short of the 0.4 command costs one point of falls
w=re.findall(r'walk_speed=([0-9.-]+)',l); s=re.findall(r'vx=0.4\tspeed=([0-9.-]+)',l); F=re.findall(r'max_force_N=([0-9.]+)',l)
# 2026-11-05: heading counts: each degree of drift beyond 20 costs 0.2 points of falls, so a run that circles cannot win
d=re.findall(r'(?<![a-z]_)yaw_drift_deg=([-0-9.]+)',l); yawp=0.002*max(0.0,abs(float(d[-1]))-20) if d else 0.0
if f: print(1.0 if ('targets_touched' in l and c and float(c[-1])<0.3) or (F and float(F[-1])>300) or (w and float(w[-1])<0.2) or (s and float(s[0])<0.25) else round(float(f[-1])+yawp+0.5*max(0.0,0.4-float((w or s or [0.4])[-1 if w else 0])),4), '$c')"; done)
  # candidates that never ran (pruned rows) no longer force the training-falls fallback
  if [ -n "$DET" ] && [ "$(wc -l <<<"$DET")" -ge "$(grep -c . <<<"$DONE_CANDS")" ]; then
    WARM_SRC=$(sort -g <<<"$DET" | head -1 | cut -d' ' -f2); HOW="deterministic eval"
  else
    WARM_SRC=$(tr '|' '\n' <<<"$CANDS" | while read -r c; do
                 awk -F'\t' -v c="$c" '$1==c && $11!="NA" {f=$11} END {if (f!="") print f, c}' "$C/results_curriculum.tsv"; done \
               | sort -g | head -1 | cut -d' ' -f2); HOW="training"
  fi
  [ -z "$WARM_SRC" ] && WARM_SRC=${CANDS%%|*}
  echo "[WARM] candidates $CANDS -> $WARM_SRC (lowest $HOW fall rate)" >> "$LOG"
fi
WARM_MAX_STD=$(grep -oE '(^| )WARM_MAX_STD=[0-9.]+' <<<" $EXTRA" | sed 's/.*=//')   # see warm_start_ckpt.py
EXTRA=$(sed -E 's/(^| )WARM_MAX_STD=[0-9.]+//' <<<"$EXTRA")
export WARM_MAX_STD
if [ -n "$WARM_SRC" ]; then
  EXTRA=$(sed -E 's/(^| )WARM=C[0-9]+(\|C[0-9]+)*//' <<<"$EXTRA")
  if ! find "$C"/logs/rsl_rl/*/*"_${ID}" -maxdepth 1 -name "model_*.pt" -size +0c 2>/dev/null | grep -q .; then
    if "$HOME/code/rl-sim/venv-isaac/bin/python" "$C/warm_start_ckpt.py" "$WARM_SRC" "$ID" 0 0 >> "$LOG" 2>&1; then
      echo "[WARM] $ID starts from $WARM_SRC's final checkpoint" >> "$LOG"
    else
      echo "[WARM] FAILED to warm start $ID from $WARM_SRC -- training from scratch" >> "$LOG"
    fi
  fi
fi
RESUME_ARGS=""
ITERS_TOTAL="$ITERS"   # results row records the full budget even when resumed
# Fix (2026-09-28, C214): a resumed run gets a NEW "{timestamp}_{ID}" folder, so several folders can
# match *_$ID. Pick the newest non-empty checkpoint across ALL of them and take its own folder
# (previously the folder came from the first match, which could lack the chosen checkpoint).
NEWEST=$(find "$C"/logs/rsl_rl/*/*"_${ID}" -maxdepth 1 -name "model_*.pt" -size +0c 2>/dev/null \
  | awk -F/ '{f=$NF; sub(/^model_/,"",f); sub(/\.pt$/,"",f); if (f ~ /^[0-9]+$/) print f, $0}' | sort -n | tail -1 | cut -d' ' -f2-)
LATEST_CKPT=""; LATEST_RUN_DIR=""
if [ -n "$NEWEST" ]; then
  LATEST_CKPT=$(basename "$NEWEST"); LATEST_RUN_DIR=$(dirname "$NEWEST")
fi
if [ -n "$LATEST_CKPT" ]; then
  LATEST_RUN_NAME=$(basename "$LATEST_RUN_DIR")
  RESUME_ARGS="--resume --load_run $LATEST_RUN_NAME --checkpoint $LATEST_CKPT"
  # Isaac Lab 3 has no --resume/--load_run: --checkpoint takes the checkpoint path directly.
  [ "$STACK" = isaac6 ] && RESUME_ARGS="--checkpoint $LATEST_RUN_DIR/$LATEST_CKPT"
  # Fix (2026-09-28, C214): rsl_rl treats --max_iterations as iterations to run FROM the loaded
  # checkpoint, so resuming model_6100.pt with the full budget trained to 26100, not 20000.
  # Pass only the remaining iterations so a resumed run ends at the same total as an unbroken one.
  CKPT_ITER=$(echo "$LATEST_CKPT" | grep -oE '[0-9]+')
  ITERS=$(( ITERS - CKPT_ITER )); [ "$ITERS" -lt 1 ] && ITERS=1
  echo "[RESUME] Found existing checkpoint for $ID: $LATEST_RUN_NAME/$LATEST_CKPT -- resuming for the remaining $ITERS iterations" >> "$LOG"
fi

# shellcheck disable=SC2086
timeout "$TIMEOUT_S" "$PY" -u "$LAUNCHER" \
  --task "$TASK" $HEADLESS --num_envs "$ENVS" --seed "$SEED" --max_iterations "$ITERS" \
  env.events.add_base_mass.params.mass_distribution_params="[$MASS_LO,$MASS_HI]" \
  "agent.run_name=$ID" $EXTRA $RESUME_ARGS \
  >> "$LOG" 2>&1
RC=$?
END=$(date +%s)

reward=$(grep -oE "Mean reward: *-?[0-9.]+" "$LOG" | tail -1 | grep -oE '\-?[0-9.]+$')
# Sums base_contact + root_height (2026-09-13 bug fix): LeRobot's base_contact termination
# was found to be permanently broken (torso has no functional collision, confirmed via
# direct runtime measurement -- see HUMANOID_CURRICULUM.md 2026-09-13 10:35 entry) and a
# working root_height_below_minimum term was added alongside it. Since exactly one
# termination reason fires per episode, summing both gives the true total fall fraction;
# root_height is absent from AiNex's log (grep returns empty, treated as 0), so this stays
# backward-compatible.
# Fix (2026-09-28, C221): sum EVERY non-time_out termination in the last logged iteration instead of
# a fixed pair of term names. Berkeley Humanoid Lite ends falls with "base_orientation", which the old
# base_contact+root_height sum missed (C221 was recorded as 0% falls; the real figure was 4.44%).
# For LeRobot/AiNex this gives the same value as before (their non-timeout terms are those two).
LAST_IT_LINE=$(grep -n "Learning iteration" "$LOG" | tail -1 | cut -d: -f1)
fall_rate=$(tail -n +"${LAST_IT_LINE:-1}" "$LOG" | grep -oE "Episode_Termination/[A-Za-z0-9_]+: [0-9.]+" \
  | awk -F'[/: ]+' '$2 != "time_out" {s += $3} END {printf "%.4f", s}')
action_rate=$(grep -oE "action_rate_l2: -?[0-9.]+" "$LOG" | tail -1 | grep -oE '\-?[0-9.]+$')
if [ "$RC" = "0" ] && grep -q '^Traceback (most recent call last):' "$LOG"; then RC=1; fi
# Fix (2026-10-05, C256/C269/C280): after a power-cut resume the console log can miss the resumed segment,
# so the scrape above recorded 0% falls. Prefer the trainer's own TensorBoard scalars (highest step across all
# "{timestamp}_{ID}" folders); fall back to the log scrape if they can't be read.
TB=$("$HOME/code/rl-sim/venv-isaac/bin/python" "$C/tb_final_metrics.py" "$ID" 2>/dev/null)
if [ -n "$TB" ]; then read -r reward fall_rate action_rate _ <<< "$TB"; fi

RESULTS="$C/results_curriculum.tsv"
[ -f "$RESULTS" ] || printf 'id\tregister\ttask\tenvs\tseed\titers\tmass_range\trc\twall_s\treward\tfall_rate\taction_rate_l2\n' > "$RESULTS"
printf '%s\t%s\t%s\t%s\t%s\t%s\t[%s,%s]\t%s\t%s\t%s\t%s\t%s\n' \
  "$ID" "$REGISTER" "$TASK" "$ENVS" "$SEED" "${ITERS_TOTAL:-$ITERS}" "$MASS_LO" "$MASS_HI" \
  "$RC" "$((END-START))" "${reward:-NA}" "${fall_rate:-NA}" "${action_rate:-NA}" >> "$RESULTS"

[ "$RC" = "0" ] && gzip -f "$LOG"

# Notify the live session directly (same paste-buffer+Enter pattern as
# notify_claude.sh, but targeting this project's actual tmux session name
# "rl-sim" -- notify_claude.sh's hardcoded "claude-orchestrator" target
# doesn't exist here, left that script alone rather than guess what else
# might depend on its current target).
MSG_FILE=$(mktemp)
printf 'Curriculum experiment %s finished: rc=%s reward=%s fall_rate=%s action_rate_l2=%s (%s)\n' \
  "$ID" "$RC" "${reward:-NA}" "${fall_rate:-NA}" "${action_rate:-NA}" "$TASK" > "$MSG_FILE"
# 2026-11-05: long unattended queues: only a real failure wakes the session (rc 1 is Isaac's normal exit, 137 the watchdog,
# which resumes); the daily check-in reviews the finished runs.
case "$RC" in 0|1|137) ;; *) "$C/notify_session.sh" < "$MSG_FILE" ;; esac
rm -f "$MSG_FILE"

exit 0
