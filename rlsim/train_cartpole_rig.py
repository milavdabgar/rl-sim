"""SAC swing-up + balance on the cart-pole rig twin (rlsim/cartpole_rig_env.py), randomized as in CartPoleDR, then a
fixed evaluation from hanging: nominal, randomized, and latency 0-80 ms.

  venv/bin/python -m rlsim.train_cartpole_rig --track bom610 --run-name CP001
  venv/bin/python -m rlsim.train_cartpole_rig --eval-only runs/cartpole_rig/CP001/best_model/best_model.zip
writes runs/cartpole_rig/NAME/{best_model,final_model.zip,eval.json}.
"""
import argparse
import json
import os
from dataclasses import replace

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from rlsim.cartpole_rig_env import NOMINAL, CartPoleDR, CartPoleRigEnv, CONTROL_HZ

OUT = "runs/cartpole_rig"


def scenarios():
    s = {"nominal": NOMINAL, "dr": CartPoleDR()}
    for ms in (0, 20, 40, 60, 80):
        s[f"lat{ms}"] = replace(CartPoleDR(), latency_s=(ms / 1000, ms / 1000))
    return s


def evaluate(model, track, n=50, seed=123, act_hist=0):
    """From hanging, 10 s: success = upright (|theta| < 12 deg) for all of the last 3 s; swing-up time = first time
    it stays upright 1 s; also the cart excursion and switch faults."""
    res = {}
    for name, dr in scenarios().items():
        env = CartPoleRigEnv(track=track, dr=dr, act_hist=act_hist)
        ok, t_up, x_max, faults, ret = [], [], [], 0, []
        for ep in range(n):
            obs, _ = env.reset(seed=seed + ep)
            up, xs, run, first, total = [], [], 0, None, 0.0
            done = False
            while not done:
                a, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(a)
                total += r
                up.append(info["upright"])
                xs.append(abs(info["x"]))
                run = run + 1 if info["upright"] else 0
                if first is None and run >= CONTROL_HZ:
                    first = (len(up) - CONTROL_HZ) / CONTROL_HZ
                faults += info["switch"]
                done = term or trunc
            ok.append(all(up[-int(3 * CONTROL_HZ):]))
            t_up.append(first)
            x_max.append(max(xs))
            ret.append(total)
        times = [t for t in t_up if t is not None]
        res[name] = dict(success_pct=100 * float(np.mean(ok)), swingup_s_med=float(np.median(times)) if times else None,
                         x_max_mm_med=1000 * float(np.median(x_max)), switch_faults=int(faults),
                         return_mean=float(np.mean(ret)))
        print(f"  {name:8s} success {res[name]['success_pct']:5.1f}%  swing-up {res[name]['swingup_s_med']} s  "
              f"|x|max {res[name]['x_max_mm_med']:.0f} mm  faults {faults}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="bom610", choices=["bom610", "rail"])
    ap.add_argument("--timesteps", type=int, default=1_500_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--upright-reset-frac", type=float, default=0.3)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--act-hist", type=int, default=3)
    ap.add_argument("--lat-max", type=float, default=0.06, help="s, top of the randomized latency")
    ap.add_argument("--theta-bias", type=float, default=0.02, help="rad, randomized encoder zero error (+-)")
    ap.add_argument("--eval-only", default="")
    a = ap.parse_args()
    if a.eval_only:
        evaluate(SAC.load(a.eval_only, device="cpu"), a.track, act_hist=a.act_hist)
        return
    name = a.run_name or f"sac_{a.track}_s{a.seed}"
    out = os.path.join(OUT, name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    train_env = make_vec_env(CartPoleRigEnv, n_envs=a.n_envs, seed=a.seed, vec_env_cls=SubprocVecEnv,
                             env_kwargs=dict(track=a.track, upright_reset_frac=a.upright_reset_frac, act_hist=a.act_hist,
                                             dr=CartPoleDR(latency_s=(0.0, a.lat_max), theta_bias=(-a.theta_bias, a.theta_bias))))
    # checkpoints are picked on randomized episodes: picked on nominal ones (CP002), the best model swung up 100% at
    # nominal but 0% with a 10% longer pole and 27% with a -0.02 rad encoder zero error
    eval_env = make_vec_env(CartPoleRigEnv, n_envs=1, seed=a.seed + 1000,
                            env_kwargs=dict(track=a.track, act_hist=a.act_hist, dr=CartPoleDR(latency_s=(0.0, a.lat_max), theta_bias=(-a.theta_bias, a.theta_bias))))
    model = SAC("MlpPolicy", train_env, device="cuda" if torch.cuda.is_available() else "cpu", seed=a.seed,
                verbose=1, buffer_size=1_000_000, learning_starts=10_000, batch_size=256, learning_rate=3e-4,
                gamma=0.99, train_freq=1, gradient_steps=1, ent_coef="auto", policy_kwargs=dict(net_arch=[256, 256]),
                tensorboard_log=out)
    cb = EvalCallback(eval_env, best_model_save_path=os.path.join(out, "best_model"), log_path=os.path.join(out, "eval"),
                      eval_freq=max(20_000 // a.n_envs, 1), n_eval_episodes=30, deterministic=True)
    model.learn(total_timesteps=a.timesteps, callback=cb, progress_bar=False)
    model.save(os.path.join(out, "final_model"))
    train_env.close()
    eval_env.close()
    best_path = os.path.join(out, "best_model", "best_model.zip")
    best = SAC.load(best_path if os.path.exists(best_path) else os.path.join(out, "final_model.zip"), device="cpu")
    print("evaluation (best model):")
    json.dump({"track": a.track, "best": evaluate(best, a.track, act_hist=a.act_hist)}, open(os.path.join(out, "eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
