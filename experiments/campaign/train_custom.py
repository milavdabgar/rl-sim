"""Generic launcher for custom-registered Isaac Lab tasks (f450_register,
quadcopter_dr_register, etc). Set REGISTER_MODULE env var to the module name;
defaults to quadcopter_dr_register for backward compat with existing scripts.

See quadcopter_dr_register.py's docstring for why registration must happen
after AppLauncher starts (omni.* imports) but before Hydra resolves --task
(a registry lookup earlier than gym.make) -- this patches train.py's source
in memory to inject the registration call at the right point, without
touching the file on disk.
"""
import os
import sys

REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "quadcopter_dr_register")
RL_LIB = os.environ.get("RL_LIB", "rl_games")
# IL_SCRIPT=play runs the same library's play.py instead (e.g. `--video` recording of a trained
# checkpoint), with the same register injection so custom tasks resolve.
IL_SCRIPT = os.environ.get("IL_SCRIPT", "train")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IL = os.path.expanduser(os.environ.get("ISAACLAB_DIR", "~/code/rl-sim/references/IsaacLab-latest"))
TRAIN_PY = os.path.join(IL, f"scripts/reinforcement_learning/{RL_LIB}/{IL_SCRIPT}.py")

with open(TRAIN_PY) as f:
    src = f.read()

MARKER = "app_launcher = AppLauncher(args_cli)"
assert MARKER in src, f"expected line not found in {TRAIN_PY} -- train.py's structure changed, update this launcher"
INJECT = (
    MARKER + "\n"
    "import sys as _sys; _sys.path.insert(0, " + repr(os.path.dirname(os.path.abspath(__file__))) + ")\n"
    f"import {REGISTER_MODULE} as _reg; _reg.register()\n"
)
# Fail fast on NaN divergence (2026-09-25, after C209): the rsl_rl NaN-guard patch clamps a
# corrupted std to 1.0 instead of crashing, so a diverged run kept "training" on all-NaN
# losses for ~1500 iterations and curriculum_run_one.sh then scraped the last finite reward
# and a 0% fall rate from the log, recording a misleadingly clean result. Abort once PPO
# losses are NaN for 3 consecutive updates (a lone inf spike can recover, as C209 did once),
# with a non-zero exit code so the results row shows the crash.
if RL_LIB == "rsl_rl" and IL_SCRIPT == "train":
    INJECT += (
        "import math as _m, os as _os\n"
        "from rsl_rl.algorithms import ppo as _ppo\n"
        "_orig_update = _ppo.PPO.update\n"
        "_nan_streak = [0]\n"
        "def _guarded_update(self, *a, **k):\n"
        "    out = _orig_update(self, *a, **k)\n"
        "    vals = out.values() if isinstance(out, dict) else (out if isinstance(out, tuple) else ())\n"
        "    _nan_streak[0] = _nan_streak[0] + 1 if any(isinstance(v, float) and _m.isnan(v) for v in vals) else 0\n"
        "    if _nan_streak[0] >= 3:\n"
        "        print('[NAN-ABORT] PPO losses NaN for 3 consecutive updates -- aborting run (exit 3)', flush=True)\n"
        "        _os._exit(3)\n"
        "    return out\n"
        "_ppo.PPO.update = _guarded_update\n"
        # Per-env PhysX blow-up quarantine (the actual C209/C175 root cause) -- see physics_guard.py.
        "import physics_guard as _pg; _pg.install()\n"
    )
src = src.replace(MARKER, INJECT, 1)

sys.argv[0] = TRAIN_PY
sys.path.insert(0, os.path.dirname(TRAIN_PY))  # sibling modules (e.g. rsl_rl's cli_args.py) expect this
code = compile(src, TRAIN_PY, "exec")
exec(code, {"__name__": "__main__", "__file__": TRAIN_PY})
