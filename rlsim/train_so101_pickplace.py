"""
SO-101 pick-place counterpart to rlsim/train_rotary_pendulum.py - same
generic DomainRandomizationWrapper, same latency_only/physics-DR
conventions, adapted for the new SO101PickPlace-v0 task
(rlsim/so101_pickplace_env.py).

Unlike the reach task (rlsim/so101_env.py), friction is NOT inert here -
grasping and sliding on the table both genuinely depend on it - so this is
the first SO-101 track where the full DR parameter set (mass/damping/
friction/gear) is all load-bearing.

DR ranges: reuses this project's standard literature-grounded defaults
(same as Go2's), not re-derived per-robot - mass (0.8, 1.2), damping
(0.7, 1.3), friction (0.5, 1.25), gear (0.8, 1.2). Action latency (0, 2)
control steps at this env's 100Hz control rate (0-20ms) - deliberately the
SAME convention as the pendulum/reach tracks for a fair recipe comparison,
even though rlsim/eval_so101_noise_latency.py found reach was insensitive
to this exact range; pick-place's dynamic grasp-timing component is the
reason to expect a different result here.

Run: ./scripts/run.sh python -m rlsim.train_so101_pickplace --smoke-test
     ./scripts/run.sh python -m rlsim.train_so101_pickplace --timesteps 300000
"""

import argparse
import json
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

import rlsim.so101_pickplace_env  # noqa: F401,E402 - registers SO101PickPlace-v0
from rlsim.domain_randomization import DomainRandomizationWrapper, fixed_params_env  # noqa: E402

ENV_ID = "SO101PickPlace-v0"

MASS_RANGE = (0.8, 1.2)
DAMPING_RANGE = (0.7, 1.3)
FRICTION_RANGE = (0.5, 1.25)
GEAR_RANGE = (0.8, 1.2)
ACTION_LATENCY_RANGE = (0, 2)
NO_OP_RANGE = (1.0, 1.0)


def make_train_env(seed=None, physics_dr=False, action_latency=True, env_id=ENV_ID):
    """physics_dr and action_latency are independent - unlike an earlier
    version of this function, disabling one no longer silently disables
    the other (a real bug: the old `domain_rand=False` path returned a
    bare, unwrapped env, which also killed latency - meaning a
    "latency_only" condition, physics held at nominal but latency on, the
    exact baseline this project's own action-latency investigation always
    started from on the pendulum, couldn't be produced at all). Always
    wraps with DomainRandomizationWrapper now, using NO_OP_RANGE for
    physics params when physics_dr=False - same pattern
    diag_rotary_pendulum_worldmodel.py's _rollout_wrapper_kwargs uses.

    env_id defaults to the loose SO101PickPlace-v0; pass
    SO101PickPlaceTight-v0 (150-step cap, 0.035m success radius - see
    so101_pickplace_env.py, 2026-07-30) for the tightened-slack variant.
    Observation/action spaces are identical between the two, so a
    checkpoint trained on one can --continue-from into the other."""
    def _make():
        import gymnasium as gym
        env = gym.make(env_id)
        return DomainRandomizationWrapper(
            env,
            mass_range=MASS_RANGE if physics_dr else NO_OP_RANGE,
            damping_range=DAMPING_RANGE if physics_dr else NO_OP_RANGE,
            friction_range=FRICTION_RANGE if physics_dr else NO_OP_RANGE,
            gear_range=GEAR_RANGE if physics_dr else NO_OP_RANGE,
            obs_noise_std=0.0,
            action_latency_range=ACTION_LATENCY_RANGE if action_latency else None,
            seed=seed,
        )
    return _make


def latency_sweep_wrapper(latency_range=None):
    """For robustness_sweep's env_wrapper param - applies ONLY action
    latency (no physics re-randomization, fixed_params_env already handled
    that), matching diag_rotary_pendulum_worldmodel.py's
    _worldmodel_sweep_wrapper convention. latency_range=None (default)
    matches every other track's eval/sweep convention (no latency at eval
    - the easier case); pass ACTION_LATENCY_RANGE for the deployment-
    relevant latency-ON check."""
    def _wrap(env):
        return DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
            obs_noise_std=0.0, action_latency_range=latency_range,
        )
    return _wrap


def robustness_sweep(model, n_episodes=10, env_wrapper=None, env_id=ENV_ID):
    """Same held-out-corner pattern as the pendulum/Go2 tracks - fixed
    physics-parameter points including the corners of the randomization
    range, not just nominal. success_frac is this task's analogue of the
    pendulum's upright_frac (fraction of episodes that end in a physical
    success, not a reward proxy)."""
    import gymnasium as gym

    levels = {
        "mass": [MASS_RANGE[0], 1.0, MASS_RANGE[1]],
        "damping": [DAMPING_RANGE[0], 1.0, DAMPING_RANGE[1]],
        "friction": [FRICTION_RANGE[0], 1.0, FRICTION_RANGE[1]],
        "gear": [GEAR_RANGE[0], 1.0, GEAR_RANGE[1]],
    }
    points = [
        {"mass": levels["mass"][0], "damping": levels["damping"][0], "friction": levels["friction"][0], "gear": levels["gear"][0]},
        {"mass": levels["mass"][1], "damping": levels["damping"][1], "friction": levels["friction"][1], "gear": levels["gear"][1]},
        {"mass": levels["mass"][2], "damping": levels["damping"][2], "friction": levels["friction"][2], "gear": levels["gear"][2]},
        {"mass": levels["mass"][0], "damping": levels["damping"][2], "friction": levels["friction"][0], "gear": levels["gear"][2]},
        {"mass": levels["mass"][2], "damping": levels["damping"][0], "friction": levels["friction"][2], "gear": levels["gear"][0]},
    ]

    results = []
    for point in points:
        env = gym.make(env_id)
        env = fixed_params_env(
            env, mass_scale=point["mass"], damping_scale=point["damping"],
            friction_scale=point["friction"], gear_scale=point["gear"],
        )
        if env_wrapper is not None:
            env = env_wrapper(env)
        rewards, successes, graspeds = [], [], []
        for _ in range(n_episodes):
            obs, info = env.reset()
            done = False
            ep_reward = 0.0
            ep_grasped = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                ep_grasped = ep_grasped or info.get("grasped", False)
                done = terminated or truncated
            rewards.append(ep_reward)
            successes.append(bool(info.get("success", False)))
            graspeds.append(ep_grasped)
        env.close()
        results.append({
            "point": point,
            "mean": float(np.mean(rewards)),
            "std": float(np.std(rewards)),
            "min": float(np.min(rewards)),
            "max": float(np.max(rewards)),
            "success_frac": float(np.mean(successes)),
            "grasped_frac": float(np.mean(graspeds)),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--env-id", type=str, default=ENV_ID,
        help="SO101PickPlace-v0 (loose, 400 steps) or SO101PickPlaceTight-v0 "
             "(150 steps, 0.035m success radius - 2026-07-30 slack-reduction "
             "variant). Obs/action spaces match, so --continue-from a "
             "checkpoint trained on one into the other.")
    parser.add_argument("--physics-dr", action="store_true",
        help="Turn on mass/damping/friction/gear domain randomization "
             "alongside action latency. Off by default - the 'latency_only' "
             "baseline (physics at nominal, latency on) is this project's "
             "own established starting condition (see the pendulum's "
             "action-latency investigation), not physics-DR-from-the-start.")
    parser.add_argument("--no-action-latency", action="store_true")
    parser.add_argument("--continue-from", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true",
        help="Tiny integration run (a couple thousand steps) to catch "
             "code bugs cheaply - not a result, not the mechanical "
             "validation run.")
    args = parser.parse_args()

    action_latency = not args.no_action_latency
    suffix = "physicsdr" if args.physics_dr else "latencyonly" if action_latency else "nominal"
    run_name = args.run_name or f"sac_so101_pickplace_{suffix}_{int(time.time())}"

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)}), physics_dr={args.physics_dr}, "
          f"action_latency={action_latency}")

    target_timesteps = 2_000 if args.smoke_test else args.timesteps

    train_env = make_vec_env(
        make_train_env(seed=args.seed, physics_dr=args.physics_dr, action_latency=action_latency, env_id=args.env_id),
        n_envs=args.n_envs,
        vec_env_cls=SubprocVecEnv,
    )
    # Eval always on nominal (non-randomized) physics, no latency - matches
    # every other track's convention (reflects the easier, full-info case;
    # the robustness_sweep() below is where physics variation is tested,
    # and latency_sweep_wrapper(ACTION_LATENCY_RANGE) is where the
    # deployment-relevant latency-ON condition gets checked separately).
    eval_env = make_vec_env(
        make_train_env(seed=args.seed + 1000, physics_dr=False, action_latency=False, env_id=args.env_id), n_envs=1)

    if args.continue_from:
        model = SAC.load(args.continue_from, env=train_env, device=device)
        print(f"Continuing training from {args.continue_from} (num_timesteps={model.num_timesteps})")
    else:
        model = SAC(
            "MlpPolicy",
            train_env,
            device=device,
            seed=args.seed,
            verbose=1,
            tensorboard_log="runs/",
            buffer_size=1_000_000,
            learning_starts=200 if args.smoke_test else 10_000,
            batch_size=256,
            learning_rate=3e-4,
            gamma=0.99,
            ent_coef="auto",
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=max((500 if args.smoke_test else 5000) // args.n_envs, 1),
        n_eval_episodes=2 if args.smoke_test else 10,
        deterministic=True,
    )

    remaining_timesteps = (
        target_timesteps - model.num_timesteps if args.continue_from else target_timesteps
    )
    model.learn(
        total_timesteps=remaining_timesteps,
        callback=eval_callback,
        tb_log_name=run_name,
        progress_bar=False,
        reset_num_timesteps=(args.continue_from is None),
    )

    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()

    print("Running robustness sweep across held-out physics parameter corners...")
    sweep_results = robustness_sweep(model, n_episodes=2 if args.smoke_test else 10, env_id=args.env_id)
    for r in sweep_results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"success_frac={r['success_frac']:.2f} grasped_frac={r['grasped_frac']:.2f}")

    with open(f"runs/{run_name}/robustness_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)

    print(f"Done. Logs in runs/{run_name}/")


if __name__ == "__main__":
    main()
