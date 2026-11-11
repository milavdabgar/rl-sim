"""Fine-tune the deployed rotary-pendulum policy (WM8M: world-model belief + SAC) for an unknown tip mass.

The real pendulum's tip mass is whatever disc ends up in the 2p-coin pocket (planning/BUILD_PLAN_DRONE_PENDULUM.md).
WM8M swings up 95-100% with 6-9 g there but was trained only at 7.12 g. This continues its SAC training with the tip
mass drawn per episode from TIP_RANGE_KG, everything else as in its own training (randomized 0-40 ms action delay,
same world model, frozen). Pendulum mass, COM and inertia come from deploy/rotary_pendulum_fw/tip_mass_check.with_tip,
so they move together the way a heavier or lighter disc moves them.

  venv/bin/python -m rlsim.train_rotary_pendulum_tipmass --steps 2000000 --physics-dr
  venv/bin/python -m deploy.rotary_pendulum_fw.tip_mass_check --policy runs/<run>/final_model.zip   # then compare
"""
import argparse
import time

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

import rlsim.rotary_pendulum_env  # noqa: F401  (registers ENV_ID)
from deploy.rotary_pendulum_fw.host import POLICY, WORLD_MODEL
from deploy.rotary_pendulum_fw.tip_mass_check import with_tip
from rlsim.diag_rotary_pendulum_worldmodel import (ACTION_LATENCY_RANGE, DAMPING_RANGE, ENV_ID, GEAR_RANGE, MASS_RANGE,
                                                   NO_OP_RANGE, WorldModelBeliefWrapper, _load_world_model)
from rlsim.domain_randomization import DomainRandomizationWrapper

TIP_RANGE_KG = (0.005, 0.012)
TIP_RANGE = TIP_RANGE_KG          # what make_env uses; main() --tip-min/--tip-max override it


class TipMassWrapper(gym.Wrapper):
    """Per episode: a tip disc of uniform random mass in tip_range_kg, written into the pendulum body."""

    def __init__(self, env, tip_range_kg=TIP_RANGE_KG, seed=None):
        super().__init__(env)
        self.tip_range_kg, self.rng = tip_range_kg, np.random.default_rng(seed)
        m = self.env.unwrapped.model
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pendulum")
        self.tip_kg = None

    def reset(self, **kwargs):
        self.tip_kg = float(self.rng.uniform(*self.tip_range_kg))
        mass, com, i_com = with_tip(self.tip_kg)
        m = self.env.unwrapped.model
        m.body_mass[self.body] = mass
        m.body_ipos[self.body] = (0.0, 0.0, -com)
        m.body_inertia[self.body][:2] = i_com
        return self.env.reset(**kwargs)


def make_env(seed=None, for_eval=False, physics_dr=False):
    """physics_dr: also the project's usual per-episode mass/damping/gear scaling (the robustness-sweep corners).
    Without it the first fine-tune (2026-11-03) widened the tip-mass range at the low end but lost the
    low-gear/low-damping corner (upright 0.49 -> 0.20 with delay on). Its mass scaling is overwritten for the
    pendulum by TipMassWrapper (inner, reset after it); the arm keeps it."""
    def _make():
        wm, ckpt = _load_world_model(WORLD_MODEL)
        env = TipMassWrapper(gym.make(ENV_ID), tip_range_kg=TIP_RANGE, seed=seed)
        dr = physics_dr and not for_eval
        env = DomainRandomizationWrapper(env, mass_range=MASS_RANGE if dr else NO_OP_RANGE,
                                         damping_range=DAMPING_RANGE if dr else NO_OP_RANGE,
                                         friction_range=NO_OP_RANGE, gear_range=GEAR_RANGE if dr else NO_OP_RANGE,
                                         obs_noise_std=0.0,
                                         action_latency_range=ACTION_LATENCY_RANGE, expose_action_history=False,
                                         expose_latency_value=False, seed=seed)
        return WorldModelBeliefWrapper(env, wm, ckpt["hidden_size"], ckpt["obs_dim"], ckpt["action_dim"])
    return _make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--from", dest="init", default=POLICY)
    ap.add_argument("--physics-dr", action="store_true")
    ap.add_argument("--tip-min", type=float, default=TIP_RANGE_KG[0], help="kg")
    ap.add_argument("--tip-max", type=float, default=TIP_RANGE_KG[1], help="kg (2026-11-12: one policy for 5-20 g discs)")
    a = ap.parse_args()
    global TIP_RANGE
    TIP_RANGE = (a.tip_min, a.tip_max)
    run = f"runs/sac_rotarypendulum_tipmass{'_physicsdr' if a.physics_dr else ''}{'_wide' if TIP_RANGE != TIP_RANGE_KG else ''}_{int(time.time())}"
    train_env = make_vec_env(make_env(seed=0, physics_dr=a.physics_dr), n_envs=4, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_env(seed=10_000, for_eval=True), n_envs=1)
    model = SAC.load(a.init, env=train_env, device="cuda")
    model.learning_starts = model.num_timesteps + 10_000          # refill the (empty) buffer before updating
    model.learn(total_timesteps=a.steps, reset_num_timesteps=False, progress_bar=False,
                callback=[EvalCallback(eval_env, best_model_save_path=f"{run}/best_model", log_path=f"{run}/eval",
                                       eval_freq=5000 // 4, n_eval_episodes=10, deterministic=True),
                          CheckpointCallback(500_000 // 4, f"{run}/ckpt", name_prefix="sac")])
    model.save(f"{run}/final_model")
    print("saved", f"{run}/final_model.zip")


if __name__ == "__main__":
    main()
