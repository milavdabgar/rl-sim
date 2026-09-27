"""Play/record a trained checkpoint on the Isaac Sim 6 / IsaacLab-latest stack (venv-isaac-latest).

Why a second stack: Isaac Sim 5.1's RTX renderer segfaults on this dual-GPU machine as soon as
cameras are enabled (rc=139 in createHydraEngine), which blocks --video; Isaac Sim 6.0.1 renders
fine. Training stays on 5.1 -- checkpoints are plain torch state dicts and load on either.
Set REGISTER_MODULE; all other args go to IsaacLab-latest's rsl_rl play.py unchanged.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
IL = os.path.expanduser(os.environ.get("ISAACLAB_LATEST_DIR", "~/code/rl-sim/references/IsaacLab-latest"))
PLAY_PY = os.path.join(IL, "scripts/reinforcement_learning/rsl_rl/play.py")

__import__(os.environ["REGISTER_MODULE"]).register()  # Isaac Lab 3 imports don't need a running app

# Checkpoints come from the old rsl_rl (one ActorCritic: model_state_dict with actor.N.* / critic.N.* /
# log_std|std); the new rsl_rl has separate MLPModels (actor_state_dict with mlp.N.* plus a
# distribution std param). Convert on load. Only the actor MLP matters for deterministic play, so
# std is copied when its parameterisation matches and the optimizer state is skipped.
import torch
from rsl_rl.algorithms import ppo as _ppo

_orig_load = _ppo.PPO.load


def _convert(old: dict, prefix: str, target: torch.nn.Module) -> dict:
    tgt = target.state_dict()
    out = {f"mlp.{k[len(prefix) + 1:]}": v for k, v in old.items() if k.startswith(prefix + ".")}
    for src, dst in (("log_std", "distribution.log_std_param"), ("std", "distribution.std_param")):
        if prefix == "actor" and src in old and dst in tgt:
            out[dst] = old[src]
    missing = [k for k in tgt if k.startswith("mlp.") and k not in out]
    assert not missing, f"checkpoint conversion left {prefix} weights unset: {missing}"
    return out


def _compat_load(self, loaded_dict, load_cfg, strict):
    if "model_state_dict" in loaded_dict and "actor_state_dict" not in loaded_dict:
        old = loaded_dict["model_state_dict"]
        loaded_dict = {
            "actor_state_dict": _convert(old, "actor", self.actor),
            "critic_state_dict": _convert(old, "critic", self.critic),
        }
        load_cfg = {"actor": True, "critic": True, "optimizer": False, "iteration": False}
        strict = False
        print("[play_latest] converted old-format rsl_rl checkpoint", flush=True)
    return _orig_load(self, loaded_dict, load_cfg, strict)


_ppo.PPO.load = _compat_load

# Isaac Lab 3 only builds the viewport camera controller with a GUI or an active visualizer, so in
# headless --video runs env.viewer (origin_type=asset_root etc.) is ignored and the camera stays put
# while the robots walk out of frame. Build it ourselves right after gym.make (i.e. after the app has
# started -- importing isaaclab.envs.ui before SimulationApp aborts the process).
import gymnasium as gym

_orig_make = gym.make
_VIDEO = "--video" in sys.argv  # captured now: play.py rewrites sys.argv for Hydra before gym.make


def _make_with_camera(*a, **k):
    env = _orig_make(*a, **k)
    base = env.unwrapped
    if _VIDEO and getattr(base, "viewport_camera_controller", None) is None:
        from isaaclab.envs.ui import ViewportCameraController

        base.viewport_camera_controller = ViewportCameraController(base, base.cfg.viewer)
        print(f"[play_latest] follow camera: {base.cfg.viewer.origin_type}", flush=True)
    return env


gym.make = _make_with_camera

sys.argv[0] = PLAY_PY
sys.path.insert(0, os.path.dirname(PLAY_PY))  # play.py imports its sibling cli_args.py
runpy.run_path(PLAY_PY, run_name="__main__")
