"""Train on the Isaac Sim 6.1 / Isaac Lab 3.0.0-EA stack (venv-isaac-6), with our safety nets.

Isaac Lab 3 counterpart of train_custom.py (which patches Isaac Lab 2.x train.py source in memory):
  - custom tasks: REGISTER_MODULE.register() runs before the unified entrypoint parses --task
    (Isaac Lab 3 imports don't need a running app; see play_latest.py);
  - safety nets: the NaN fail-fast abort and physics_guard.py are installed right after the app is
    up, by wrapping gym.make (importing isaaclab_rl / rsl_rl before SimulationApp aborts the process);
  - everything else goes to scripts/reinforcement_learning/train.py --rl_library rsl_rl unchanged.
Physics backend: pass physics=isaacsim_physx (same engine family as Isaac Sim 5.1, for A/B) or
physics=newton_mjwarp (Isaac Lab 3's new default engine).

Usage: REGISTER_MODULE=lerobot_humanoid_register venv-isaac-6/bin/python train_latest.py \
         --task ... --headless --num_envs 8192 --max_iterations 20000 physics=isaacsim_physx ...
"""
import math
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
IL = os.path.expanduser(os.environ.get("ISAACLAB_3_DIR", "~/code/rl-sim/references/IsaacLab-3ea"))
TRAIN_PY = os.path.join(IL, "scripts/reinforcement_learning/train.py")

import importlib  # noqa: E402
import importlib.abc  # noqa: E402
import importlib.util  # noqa: E402

# Isaac Lab 3 moved isaaclab_tasks.manager_based.locomotion.velocity -> isaaclab_tasks.core.velocity.
# Our register modules are shared with the live 5.1 training stack, so alias the old path here
# instead of editing them.
_ALIASES = {"isaaclab_tasks.manager_based.locomotion.velocity": "isaaclab_tasks.core.velocity"}


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    _PARENTS = {"isaaclab_tasks.manager_based", "isaaclab_tasks.manager_based.locomotion"}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self._PARENTS:
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        for old, new in _ALIASES.items():
            if fullname == old or fullname.startswith(old + "."):
                return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        if spec.name in self._PARENTS:  # empty namespace-like parent package
            import types

            m = types.ModuleType(spec.name)
            m.__path__ = []
            return m
        for old, new in _ALIASES.items():
            if spec.name == old or spec.name.startswith(old + "."):
                return importlib.import_module(new + spec.name[len(old):])

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _AliasFinder())

__import__(os.environ["REGISTER_MODULE"]).register()

import gymnasium as gym  # noqa: E402

_orig_make = gym.make
_installed = [False]


def _install_safety_nets():
    from rsl_rl.algorithms import ppo as _ppo

    orig_update = _ppo.PPO.update
    streak = [0]

    def guarded_update(self, *a, **k):
        out = orig_update(self, *a, **k)
        vals = out.values() if isinstance(out, dict) else (out if isinstance(out, tuple) else ())
        streak[0] = streak[0] + 1 if any(isinstance(v, float) and math.isnan(v) for v in vals) else 0
        if streak[0] >= 3:
            print("[NAN-ABORT] PPO losses NaN for 3 consecutive updates -- aborting run (exit 3)", flush=True)
            os._exit(3)
        return out

    _ppo.PPO.update = guarded_update
    import physics_guard

    physics_guard.install()
    print("[train_latest] safety nets installed (NaN abort + physics guard)", flush=True)


def _make_with_guards(*a, **k):
    if not _installed[0]:
        _install_safety_nets()
        _installed[0] = True
    return _orig_make(*a, **k)


gym.make = _make_with_guards

sys.argv = [TRAIN_PY, "--rl_library", "rsl_rl"] + sys.argv[1:]
sys.path.insert(0, os.path.dirname(TRAIN_PY))
runpy.run_path(TRAIN_PY, run_name="__main__")
