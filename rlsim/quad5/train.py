"""Train the 5" quad CTBR policy with rsl_rl PPO on the batched GPU simulator.

  venv-isaac/bin/python -m rlsim.quad5.train --name Q001 --iters 1500 [--envs 8192] [--nominal]
Logs and checkpoints: runs/quad5/<name>/
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from .env import Quad5Env
from .params import INT_CLAMP, INT_LEAK, DRRanges

ROOT = Path(__file__).resolve().parents[2]

TRAIN_CFG = {
    "seed": 1, "device": "cuda:0", "num_steps_per_env": 24, "max_iterations": 1500, "empirical_normalization": False,
    "obs_groups": {"policy": ["policy"], "critic": ["policy"]}, "clip_actions": None, "save_interval": 100,
    "experiment_name": "quad5", "run_name": "", "logger": "tensorboard",
    "policy": {"class_name": "ActorCritic", "init_noise_std": 0.5, "noise_std_type": "scalar",
               "state_dependent_std": False, "actor_obs_normalization": True, "critic_obs_normalization": True,
               "actor_hidden_dims": [128, 128], "critic_hidden_dims": [256, 256], "activation": "elu"},
    "algorithm": {"class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-3,
                  "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "entropy_coef": 0.002, "desired_kl": 0.01,
                  "max_grad_norm": 1.0, "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2,
                  "normalize_advantage_per_mini_batch": False, "rnd_cfg": None, "symmetry_cfg": None},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nominal", action="store_true", help="no domain randomization")
    ap.add_argument("--resume", default="", help="checkpoint to start from")
    ap.add_argument("--integral", action="store_true", help="add the position-error integral to the observation")
    ap.add_argument("--pos-fine", type=float, default=0.0, help="weight of the sharp (5 cm) position reward")
    ap.add_argument("--yaw-wide", type=float, default=0.0, help="weight of the cosine yaw reward (gradient at any yaw error)")
    ap.add_argument("--int-leak", type=float, default=INT_LEAK, help="integral input leak per step (1.0 = none)")
    ap.add_argument("--int-clamp", type=float, default=INT_CLAMP, help="integral input clamp, m*s")
    ap.add_argument("--mocap-real", type=float, default=0.0, help="scale of the real-mocap effects (env.mocap_real)")
    ap.add_argument("--traj-frac", type=float, default=0.0, help="share of episodes flying a moving goal (env.traj_frac)")
    ap.add_argument("--lat-max", type=float, default=DRRanges().latency_s[1], help="top of the latency range, s")
    a = ap.parse_args()
    cfg = dict(TRAIN_CFG, seed=a.seed, max_iterations=a.iters, run_name=a.name)
    torch.manual_seed(a.seed)
    dr = DRRanges(latency_s=(DRRanges().latency_s[0], a.lat_max))
    env = Quad5Env(a.envs, cfg["device"], randomize=not a.nominal, dr=dr, seed=a.seed, integral_obs=a.integral)
    env.pos_fine_w, env.yaw_wide_w = a.pos_fine, a.yaw_wide
    env.int_leak, env.int_clamp = a.int_leak, a.int_clamp
    env.mocap_real = a.mocap_real
    env.traj_frac = a.traj_frac
    env.reset()                 # re-draw the first episodes with the mocap effects on
    log_dir = ROOT / "runs/quad5" / a.name
    os.makedirs(log_dir, exist_ok=True)
    # what eval.py and the export need to rebuild the observation exactly
    json.dump({"integral": a.integral, "int_leak": a.int_leak, "int_clamp": a.int_clamp, "lat_max": a.lat_max,
               "pos_fine": a.pos_fine, "yaw_wide": a.yaw_wide, "mocap_real": a.mocap_real, "traj_frac": a.traj_frac}, open(log_dir / "quad5_cfg.json", "w"), indent=1)
    runner = OnPolicyRunner(env, cfg, str(log_dir), device=cfg["device"])
    if a.resume:
        runner.load(a.resume, load_optimizer=False)
    t = time.time()
    runner.learn(a.iters, init_at_random_ep_len=True)
    print(f"done in {time.time() - t:.0f} s -> {log_dir}")


if __name__ == "__main__":
    main()
