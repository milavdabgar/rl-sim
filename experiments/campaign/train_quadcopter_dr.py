"""Launcher: makes Isaac-Quadcopter-DR-Direct-v0 available, then runs the
stock rl_games train.py entry point as if invoked directly.

Registration must happen AFTER AppLauncher starts the Kit app (see
quadcopter_dr_register.py's docstring for why) but BEFORE Hydra resolves
--task's config entry point (a direct gym registry lookup that happens
earlier than gym.make, so patching gym.make alone is too late).

Rather than modify the vendored train.py on disk, this reads its source,
inserts one line calling our registration function immediately after
`app_launcher = AppLauncher(args_cli)` (the point at which AppLauncher has
launched and omni.* becomes importable, but before any isaaclab.* imports
further down the file), and execs the patched source as __main__. The file
on disk is untouched.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IL = os.path.expanduser("~/code/rl-sim/references/IsaacLab")
TRAIN_PY = os.path.join(IL, "scripts/reinforcement_learning/rl_games/train.py")

with open(TRAIN_PY) as f:
    src = f.read()

MARKER = "app_launcher = AppLauncher(args_cli)"
assert MARKER in src, f"expected line not found in {TRAIN_PY} -- train.py's structure changed, update this launcher"
INJECT = (
    MARKER + "\n"
    "import sys as _sys; _sys.path.insert(0, " + repr(os.path.dirname(os.path.abspath(__file__))) + ")\n"
    "import quadcopter_dr_register as _qdr; _qdr.register()\n"
)
src = src.replace(MARKER, INJECT, 1)

sys.argv[0] = TRAIN_PY
code = compile(src, TRAIN_PY, "exec")
exec(code, {"__name__": "__main__", "__file__": TRAIN_PY})
