"""
Aggregates rlsim/train_ant_stability_margin.py's runs across seeds - same
convention as eval_ant_ablation.py (per-seed eval, then mean+/-std across
seeds, Welch's t-tests done separately from the raw per-seed numbers this
script prints/saves).

Evaluates each trained model on the SAME healthy_z_range it was trained
under (not Ant's true default) - the question is whether jitter-hacking
survives under a given margin, which requires evaluating in that same
margin condition, not transferring to the unconstrained task.

Jitter metric: same auto-detected actuated-DOF joint_vel_jitter_std as
eval_ant_ablation.py (std of qvel across all 8 actuated hip/knee joints
over an episode, averaged over episodes) - directly comparable to the
default-margin (0.20, 1.00) numbers already committed in
results/ant_barrier_ablation_results.json.

Run: ./scripts/run.sh python -m rlsim.eval_ant_stability_margin \
    --margin medium --seeds 0 1 2 3
"""
import argparse
import json

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()

import numpy as np  # noqa: E402
import gymnasium as gym  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from rlsim.train_ant_stability_margin import ENV_ID, VARIANTS, MARGINS  # noqa: E402


def _actuated_dof_adr(model):
    joint_indices = [
        i for i in range(model.jnt_range.shape[0])
        if model.jnt_range[i, 1] > model.jnt_range[i, 0]
    ]
    return model.jnt_dofadr[joint_indices]


def eval_one_run(model_path, healthy_z_range, n_episodes=20, max_steps=1000):
    model = PPO.load(model_path, device="cuda")
    env = gym.make(ENV_ID, healthy_z_range=healthy_z_range)
    dof_adr = _actuated_dof_adr(env.unwrapped.model)

    rewards, ep_lens, joint_vel_stds = [], [], []
    for _ in range(n_episodes):
        obs, info = env.reset()
        done = False
        ep_reward, steps = 0.0, 0
        qvel_samples = []
        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            qvel_samples.append(env.unwrapped.data.qvel[dof_adr].copy())
            done = terminated or truncated
            steps += 1
        rewards.append(ep_reward)
        ep_lens.append(steps)
        joint_vel_stds.append(np.std(np.array(qvel_samples)) if qvel_samples else 0.0)
    env.close()

    rewards = np.array(rewards)
    return {
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "ep_len_mean": float(np.mean(ep_lens)),
        "joint_vel_jitter_std_mean": float(np.mean(joint_vel_stds)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", choices=list(MARGINS.keys()), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--n-episodes", type=int, default=20)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    healthy_z_range = MARGINS[args.margin]
    output = args.output or f"runs/ant_stability_{args.margin}_results.json"

    all_results = {}
    for variant in VARIANTS:
        per_seed = []
        for seed in args.seeds:
            model_path = f"runs/ppo_ant_stability_{args.margin}_{variant}_seed{seed}/final_model.zip"
            try:
                r = eval_one_run(model_path, healthy_z_range, n_episodes=args.n_episodes)
            except FileNotFoundError:
                print(f"  [SKIP] {variant} seed={seed}: model not found yet ({model_path})")
                continue
            r["seed"] = seed
            per_seed.append(r)
            print(f"  {variant} seed={seed}: reward={r['reward_mean']:.1f} "
                  f"ep_len={r['ep_len_mean']:.1f} jitter={r['joint_vel_jitter_std_mean']:.3f}")

        if per_seed:
            reward_means = np.array([r["reward_mean"] for r in per_seed])
            jitter_means = np.array([r["joint_vel_jitter_std_mean"] for r in per_seed])
            eplen_means = np.array([r["ep_len_mean"] for r in per_seed])
            all_results[variant] = {
                "per_seed": per_seed,
                "n_seeds": len(per_seed),
                "reward_across_seeds_mean": float(reward_means.mean()),
                "reward_across_seeds_std": float(reward_means.std()),
                "jitter_across_seeds_mean": float(jitter_means.mean()),
                "jitter_across_seeds_std": float(jitter_means.std()),
                "ep_len_across_seeds_mean": float(eplen_means.mean()),
            }
            print(f"[{variant}] across {len(per_seed)} seeds: "
                  f"reward={reward_means.mean():.1f}+/-{reward_means.std():.1f}  "
                  f"jitter={jitter_means.mean():.3f}+/-{jitter_means.std():.3f}  "
                  f"ep_len={eplen_means.mean():.1f}")
        else:
            all_results[variant] = {"per_seed": [], "n_seeds": 0}

    with open(output, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {output}")


if __name__ == "__main__":
    main()
