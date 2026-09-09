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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IL = os.path.expanduser(os.environ.get("ISAACLAB_DIR", "~/code/rl-sim/references/IsaacLab-latest"))
TRAIN_PY = os.path.join(IL, f"scripts/reinforcement_learning/{RL_LIB}/train.py")

with open(TRAIN_PY) as f:
    src = f.read()

MARKER = "app_launcher = AppLauncher(args_cli)"
assert MARKER in src, f"expected line not found in {TRAIN_PY} -- train.py's structure changed, update this launcher"
INJECT = (
    MARKER + "\n"
    "import sys as _sys; _sys.path.insert(0, " + repr(os.path.dirname(os.path.abspath(__file__))) + ")\n"
    f"import {REGISTER_MODULE} as _reg; _reg.register()\n"
)
src = src.replace(MARKER, INJECT, 1)

sys.argv[0] = TRAIN_PY
sys.path.insert(0, os.path.dirname(TRAIN_PY))  # sibling modules (e.g. rsl_rl's cli_args.py) expect this
code = compile(src, TRAIN_PY, "exec")
exec(code, {"__name__": "__main__", "__file__": TRAIN_PY})
