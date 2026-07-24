#!/usr/bin/env bash
# Launches pytorch-maml-rl's train.py and kills it if metrics.jsonl stops
# growing for too long. Added after a real stall: one of 11 spawned worker
# processes hung indefinitely (~95% CPU, zero progress) while training on
# GPU, blocking the whole run silently for 50+ minutes before anyone noticed.
# Usage: ./scripts/train_maml_watchdog.sh <output_folder> -- <train.py args...>
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUTPUT_FOLDER="$(realpath -m "$1")"
shift
if [ "$1" != "--" ]; then
    echo "Usage: $0 <output_folder> -- <train.py args...>" >&2
    exit 1
fi
shift

STALL_LIMIT_SECONDS=180
METRICS_FILE="$OUTPUT_FOLDER/metrics.jsonl"
LOG_FILE="$OUTPUT_FOLDER.log"

source venv/bin/activate
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1${LD_PRELOAD:+:$LD_PRELOAD}"

(cd third_party/pytorch-maml-rl && PYTHONPATH=. python -u train.py --output-folder "$OUTPUT_FOLDER" "$@") > "$LOG_FILE" 2>&1 &
TRAIN_PID=$!

echo "train.py started, pid=$TRAIN_PID, watching $METRICS_FILE (stall limit ${STALL_LIMIT_SECONDS}s)"

while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 15
    if [ -f "$METRICS_FILE" ]; then
        last_mtime=$(stat -c %Y "$METRICS_FILE")
        now=$(date +%s)
        idle=$((now - last_mtime))
        if [ "$idle" -gt "$STALL_LIMIT_SECONDS" ]; then
            echo "STALL DETECTED: $METRICS_FILE has not grown in ${idle}s (limit ${STALL_LIMIT_SECONDS}s). Killing pid $TRAIN_PID and its children."
            pkill -9 -P "$TRAIN_PID" 2>/dev/null
            kill -9 "$TRAIN_PID" 2>/dev/null
            pkill -9 -f "spawn_main.*multiprocessing-fork" 2>/dev/null
            echo "STALL_KILLED"
            exit 2
        fi
    fi
done

wait "$TRAIN_PID"
EXIT_CODE=$?
echo "train.py exited with code $EXIT_CODE"
exit "$EXIT_CODE"
