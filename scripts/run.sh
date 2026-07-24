#!/usr/bin/env bash
# Convenience launcher: activates the venv and runs a command with the
# AMD GPU LD_PRELOAD fix baked in (see rlsim/gpu_bootstrap.py for why).
# Usage: ./scripts/run.sh python rlsim/train_pendulum.py
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source venv/bin/activate
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$@"
