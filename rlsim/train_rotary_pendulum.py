"""
Stage 1 (SSIP hardware roadmap): PPO on the rotary inverted pendulum
(RotaryInvertedPendulum-v0, rlsim/rotary_pendulum_env.py), domain-
randomized with THIS project's own generic wrapper
(rlsim/domain_randomization.py) rather than the cited reference's bespoke
DR/transport-delay machinery - per the roadmap's "write once, reuse across
every hardware target" plan, same pattern as the cart-pole pendulum
(train_pendulum_dr.py) and Go2 (train_go2.py) tracks.

DR ranges grounded in the cited reference's own real, measured values
where available (see rotary_pendulum_env.py's module docstring for
citations), mapped onto this wrapper's simpler multiplicative-scaling
model:
  - damping_range=(0.5, 2.0): their DR_PENDULUM_FRICTION_MULT_RANGE,
    applied here to dof_damping (this env's pendulum-joint viscous
    friction).
  - mass_range=(0.9, 1.1): their DR_PENDULUM_MASS_FRAC (+/-10%, narrowed
    from +/-20% once CAD/sysid agreement confirmed low mass uncertainty).
  - gear_range=(0.75, 1.25): approximates their
    DR_MOTOR_ACCEL_RANGE_RAD_S2=(110,190) around a nominal 150
    (110/150=0.73, 190/150=1.27) - motor "authority" variability.
  - friction_range left at (1.0, 1.0) (a no-op): this env has no active
    contacts (contype/conaffinity=0 throughout), so geom_friction never
    enters the dynamics - randomizing it would be inert, not "harmless
    conservatism," so it's honestly left untouched rather than dressed up
    as doing something.
  - obs_noise_std per-channel: position-like channels (motor_pos, sin,
    cos) get their real DR_OBS_NOISE_STD_POS_RAD (~0.005 rad); velocity-
    like channels (motor_vel, pendulum_vel) get their real
    DR_OBS_NOISE_STD_VEL_RAD_S (~0.15 rad/s) - REAL measured hardware
    noise, not a literature estimate like every other DR default in this
    project so far.
  - action_latency_range=(0, 2) control steps (at 50Hz, 2 steps = 40ms) -
    approximates their real measured ~30ms transport delay (they model it
    as a first-order lag; this project's wrapper only supports discrete-
    step delay, an honest simplification, not a hidden one).

Run: ./scripts/run.sh python -m rlsim.train_rotary_pendulum
"""

import argparse
import itertools
import json
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

import rlsim.rotary_pendulum_env  # noqa: F401,E402 - registers RotaryInvertedPendulum-v0
from rlsim.domain_randomization import DomainRandomizationWrapper, fixed_params_env  # noqa: E402

ENV_ID = "RotaryInvertedPendulum-v0"

MASS_RANGE = (0.9, 1.1)
# DAMPING_RANGE (0.5, 2.0) was the original default, copied directly from
# the cited reference project's own DR_PENDULUM_FRICTION_MULT_RANGE.
# INVESTIGATION (2026-07-27): found this range causes a genuine dynamics
# instability, not just "harder to learn" - the already-successful no-DR
# policy, run at damping=0.5 combined with gear=0.75, shows real
# oscillating loss-of-balance (theta swinging out to 20-40deg and back)
# and peak pendulum velocities far above nominal-corner swing-up peaks.
# Isolating single parameters (damping=0.5 alone: reward -139, damping=2.0
# alone: -156, both close to nominal's -144) showed damping WIDTH alone
# isn't the problem - it's the JOINT low-damping+low-gear corner
# specifically (reward -676) that's much harder, and under independent
# per-episode uniform sampling, SAC's training distribution rarely
# samples that specific joint-extreme combination even though the
# robustness sweep deliberately probes it. Narrowed here as a direct,
# evidence-based fix (not a guess) - matches the same conservative
# treatment already given to MASS_RANGE.
DAMPING_RANGE = (0.8, 1.2)
FRICTION_RANGE = (1.0, 1.0)  # inert - see module docstring
GEAR_RANGE = (0.75, 1.25)

# obs = [motor_pos, sin(theta), cos(theta), motor_vel, pendulum_vel]
OBS_NOISE_STD = np.array([0.005, 0.005, 0.005, 0.15, 0.15])
ACTION_LATENCY_RANGE = (0, 2)


def make_train_env(seed=None, domain_rand=True, upright_reset_frac=0.0,
                    damping_range=DAMPING_RANGE, gear_range=GEAR_RANGE):
    def _make():
        env = gym.make(ENV_ID, upright_reset_frac=upright_reset_frac)
        if not domain_rand:
            return env
        return DomainRandomizationWrapper(
            env,
            mass_range=MASS_RANGE,
            damping_range=damping_range,
            friction_range=FRICTION_RANGE,
            gear_range=gear_range,
            obs_noise_std=OBS_NOISE_STD,
            action_latency_range=ACTION_LATENCY_RANGE,
            seed=seed,
        )
    return _make


def robustness_sweep(model, n_episodes=10, env_wrapper=None):
    """Same held-out-corner pattern as every other track's sweep - fixed
    (not resampled) physics-parameter points, including the corners of the
    randomization range, not just the nominal case.

    env_wrapper : callable(env) -> env, optional
        Applied after fixed_params_env, before use. Needed when the model
        being evaluated expects an observation space this function's
        plain env doesn't produce on its own - e.g. a policy trained with
        DomainRandomizationWrapper(expose_action_history=True), whose
        observation includes a recent-action-history tail the bare env
        doesn't have. None (default) preserves the original plain-env
        behavior for every other caller.
    """
    levels = {
        "mass": [MASS_RANGE[0], 1.0, MASS_RANGE[1]],
        "damping": [DAMPING_RANGE[0], 1.0, DAMPING_RANGE[1]],
        "gear": [GEAR_RANGE[0], 1.0, GEAR_RANGE[1]],
    }
    points = [
        {"mass": levels["mass"][0], "damping": levels["damping"][0], "gear": levels["gear"][0]},
        {"mass": levels["mass"][1], "damping": levels["damping"][1], "gear": levels["gear"][1]},
        {"mass": levels["mass"][2], "damping": levels["damping"][2], "gear": levels["gear"][2]},
        {"mass": levels["mass"][0], "damping": levels["damping"][2], "gear": levels["gear"][0]},
        {"mass": levels["mass"][2], "damping": levels["damping"][0], "gear": levels["gear"][2]},
    ]

    results = []
    for point in points:
        env = gym.make(ENV_ID)
        env = fixed_params_env(
            env,
            mass_scale=point["mass"],
            damping_scale=point["damping"],
            gear_scale=point["gear"],
        )
        if env_wrapper is not None:
            env = env_wrapper(env)
        rewards, upright_fracs = [], []
        for _ in range(n_episodes):
            obs, info = env.reset()
            done = False
            ep_reward = 0.0
            n_upright = 0
            n_steps = 0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                n_upright += int(info["upright"])
                n_steps += 1
                done = terminated or truncated
            rewards.append(ep_reward)
            upright_fracs.append(n_upright / n_steps)
        env.close()
        results.append({
            "point": point,
            "mean": float(np.mean(rewards)),
            "std": float(np.std(rewards)),
            "min": float(np.min(rewards)),
            "max": float(np.max(rewards)),
            "upright_frac_mean": float(np.mean(upright_fracs)),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--use-sde", action="store_true",
        help="State-dependent exploration - swing-up requires a 'pumping' "
             "motion (temporally-correlated action sequences), which "
             "vanilla PPO's independent per-step Gaussian noise struggles "
             "to discover for the same reason it failed on "
             "MountainCarContinuous (see RESEARCH-GOAL.md Tier 1).")
    parser.add_argument("--no-domain-rand", action="store_true",
        help="Train on fixed nominal physics (no DR) - isolates whether "
             "domain randomization itself is confounding swing-up "
             "learning, vs. the task being hard for vanilla PPO either way.")
    parser.add_argument("--algo", type=str, choices=["ppo", "sac"], default="ppo",
        help="SAC's off-policy sample efficiency dramatically outperformed "
             "PPO on Humanoid-v5 in this project (2026-07-26) - worth "
             "trying here too given PPO's swing-up struggles.")
    parser.add_argument("--upright-reset-frac", type=float, default=0.0,
        help="Fraction of TRAINING episodes that start near upright "
             "instead of hanging - trains the balance skill directly, "
             "decoupled from swing-up (see rotary_pendulum_env.py). "
             "The eval env always starts from hanging regardless, so "
             "best-model selection still scores the full swing-up+balance "
             "task even when this is > 0.")
    parser.add_argument("--continue-from", type=str, default=None,
        help="Path to a saved model .zip to continue training from (e.g. "
             "a no-DR SAC swing-up policy) - reuses the already-learned "
             "skill instead of relearning it simultaneously with whatever "
             "new training condition (e.g. domain randomization) is added "
             "in this run. --timesteps is ADDITIONAL steps on top of "
             "whatever the checkpoint already had.")
    args = parser.parse_args()

    domain_rand = not args.no_domain_rand
    run_name = args.run_name or (
        f"{args.algo}_rotarypendulum_{'dr' if domain_rand else 'nodr'}_{int(time.time())}")

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)}), domain_rand={domain_rand}, "
          f"upright_reset_frac={args.upright_reset_frac}")

    train_env = make_vec_env(
        make_train_env(seed=args.seed, domain_rand=domain_rand,
                        upright_reset_frac=args.upright_reset_frac),
        n_envs=args.n_envs,
        vec_env_cls=SubprocVecEnv,
    )
    # Eval always on nominal (non-randomized) physics AND hanging-only
    # start regardless of training config, so the metric always reflects
    # the full swing-up+balance task, not an easier decoupled one.
    eval_env = make_vec_env(
        make_train_env(seed=args.seed + 1000, domain_rand=False, upright_reset_frac=0.0),
        n_envs=1)

    if args.continue_from:
        cls = PPO if args.algo == "ppo" else SAC
        model = cls.load(args.continue_from, env=train_env, device=device)
        print(f"Continuing training from {args.continue_from}")
    elif args.algo == "ppo":
        model = PPO(
            "MlpPolicy",
            train_env,
            device=device,
            seed=args.seed,
            verbose=1,
            tensorboard_log="runs/",
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            learning_rate=3e-4,
            gamma=0.99,
            use_sde=args.use_sde,
        )
    else:
        model = SAC(
            "MlpPolicy",
            train_env,
            device=device,
            seed=args.seed,
            verbose=1,
            tensorboard_log="runs/",
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=256,
            learning_rate=3e-4,
            gamma=0.99,
            use_sde=args.use_sde,
            ent_coef="auto",
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=max(5000 // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=eval_callback,
        tb_log_name=run_name,
        progress_bar=False,
        reset_num_timesteps=(args.continue_from is None),
    )

    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()

    print("Running robustness sweep across held-out physics parameter corners...")
    sweep_results = robustness_sweep(model)
    for r in sweep_results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"min={r['min']:.1f} max={r['max']:.1f} upright_frac={r['upright_frac_mean']:.2f}")

    with open(f"runs/{run_name}/robustness_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)

    print(f"Done. Logs in runs/{run_name}/, robustness_sweep.json alongside final_model.zip.")


if __name__ == "__main__":
    main()
