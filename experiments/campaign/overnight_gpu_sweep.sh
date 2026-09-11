#!/bin/bash
cd "$HOME/code/rl-sim/experiments/campaign" || exit 1
echo "=== overnight GPU sweep starting $(date) ==="
./run_lerobot_dr.sh
./run_so101_dr.sh
echo "=== overnight GPU sweep ALL DONE $(date) ==="
