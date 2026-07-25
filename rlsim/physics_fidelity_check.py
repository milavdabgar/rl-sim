"""
Physics-fidelity sensitivity check (task from the "more realistic
simulation" pass, 2026-07-25): does a finer MuJoCo integration timestep
(more sub-steps per control tick, same control rate) change a trained
policy's task reward? Contact-rich locomotion is exactly where a coarse
timestep's numerical shortcuts (soft/tunneling contacts, under-resolved
impact dynamics) are most likely to matter for real transfer, and least
likely to be exposed by reward alone during training.

Chosen target: the already-verified Ant-v5 barrier_shaping baseline/bf
policies (runs/ppo_ant_baseline_run1, runs/ppo_ant_bf_run1). Ant-v5's
default timestep (0.01s, frame_skip=5) is 5x coarser than Hopper/Walker2d's
(0.002s) - the more likely candidate to be sensitive - AND the bf variant
has an already-documented reward-hacking finding (exploiting the barrier
function's Bdot term via high-frequency joint jitter instead of real
locomotion, see RESEARCH-GOAL.md Milestone 6). A coarse 10ms integration
step is a plausible enabler of a jitter-based numerical exploit; checking
whether that exploit's reward survives a finer, more accurately-integrated
timestep is a direct, real test of whether the finding is a physics-fidelity
artifact - not assumed either way, checked with real data below.

Frame_skip is scaled inversely with timestep so the env's outer control
rate (dt = timestep * frame_skip, what the policy actually observes/acts
at) stays IDENTICAL across fidelity settings - only the sub-stepping
resolution inside each control tick changes. Mutates the already-loaded
mujoco.MjModel directly (same pattern as domain_randomization.py), no env
re-registration needed.

Run: ./scripts/run.sh python -m rlsim.physics_fidelity_check
"""

import argparse
import json

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from rlsim.barrier_shaping import BarrierShapingWrapper

ENV_ID = "Ant-v5"

# (timestep, iterations) pairs to compare, at increasing fidelity.
# frame_skip is derived so timestep * frame_skip stays == the nominal dt
# (0.01 * 5 = 0.05s) for every point - only sub-step resolution changes.
NOMINAL_TIMESTEP = 0.01
NOMINAL_FRAME_SKIP = 5
FIDELITY_POINTS = [
    {"name": "nominal", "timestep": 0.01, "iterations": 100},
    {"name": "2x_finer", "timestep": 0.005, "iterations": 100},
    {"name": "5x_finer", "timestep": 0.002, "iterations": 100},
    {"name": "5x_finer_more_iters", "timestep": 0.002, "iterations": 200},
]


def set_fidelity(env, timestep, iterations):
    model = env.unwrapped.model
    dt_total = NOMINAL_TIMESTEP * NOMINAL_FRAME_SKIP
    frame_skip = round(dt_total / timestep)
    assert abs(frame_skip * timestep - dt_total) < 1e-9, (
        f"timestep {timestep} doesn't evenly divide control dt {dt_total}"
    )
    model.opt.timestep = timestep
    model.opt.iterations = iterations
    env.unwrapped.frame_skip = frame_skip
    return frame_skip


def eval_policy_at_fidelity(model, variant, timestep, iterations, n_episodes=20, max_steps=1000):
    env = gym.make(ENV_ID)
    if variant == "bf":
        env = BarrierShapingWrapper(env)
    frame_skip = set_fidelity(env, timestep, iterations)

    rewards, lengths, joint_vel_stds = [], [], []
    for _ in range(n_episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0
        qvel_samples = []
        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            # info["reward_task"] under the bf wrapper is the unshaped task
            # reward - same metric baseline is scored on, per
            # train_ant_barrier_shaping.py's own eval convention.
            ep_reward += info.get("reward_task", reward)
            qvel_samples.append(env.unwrapped.data.qvel[6:].copy())  # joint (non-root) velocities
            done = terminated or truncated
            steps += 1
        rewards.append(ep_reward)
        lengths.append(steps)
        joint_vel_stds.append(np.std(np.array(qvel_samples)) if qvel_samples else 0.0)
    env.close()

    return {
        "variant": variant,
        "fidelity": {"timestep": timestep, "iterations": iterations, "frame_skip": frame_skip},
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "reward_min": float(np.min(rewards)),
        "reward_max": float(np.max(rewards)),
        "ep_length_mean": float(np.mean(lengths)),
        "joint_vel_jitter_std_mean": float(np.mean(joint_vel_stds)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=20)
    parser.add_argument("--output", type=str,
                        default="runs/physics_fidelity_check_ant.json")
    args = parser.parse_args()

    models = {
        "baseline": PPO.load("runs/ppo_ant_baseline_run1/final_model.zip", device="cuda"),
        "bf": PPO.load("runs/ppo_ant_bf_run1/final_model.zip", device="cuda"),
    }

    results = []
    for variant, model in models.items():
        for point in FIDELITY_POINTS:
            r = eval_policy_at_fidelity(
                model, variant, point["timestep"], point["iterations"],
                n_episodes=args.n_episodes,
            )
            r["fidelity_name"] = point["name"]
            results.append(r)
            print(f"  [{variant}] {point['name']}: reward_mean={r['reward_mean']:.1f} "
                  f"std={r['reward_std']:.1f} min={r['reward_min']:.1f} "
                  f"joint_vel_jitter_std={r['joint_vel_jitter_std_mean']:.3f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
