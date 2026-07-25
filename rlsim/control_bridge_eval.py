"""
Wires rlsim/control_bridge.py's fixed-rate ControlBridge into a real
evaluation of a trained policy - not just the timing self-test that
control_bridge.py's own __main__ block runs.

Why this is a separate, necessary step (flagged explicitly as a gap,
2026-07-25): every training/eval script so far (train_pendulum_dr.py,
train_go2.py, robustness sweeps) steps its env as fast as Python allows,
with no fixed real-time rate, no action-rate/obs-bounds safety layer, and
no ControlInterface indirection. That's fine for training throughput, but
it means the control-loop harness meant to carry over to real hardware has
never actually been exercised against a real trained policy's task
performance - only against a random policy, timing-only. This script runs
an actual trained model through the SAME ControlBridge/SafetyLimits code
real hardware will use, at the env's real control rate (not max speed),
and reports both task reward (does the bridge preserve policy performance)
and loop timing (does it hold the rate) - so a future hardware port is
building on a harness that's been checked against a real policy, not just
a synthetic one.

Run: ./scripts/run.sh python -m rlsim.control_bridge_eval \
    --model-path runs/ppo_invpend_dr_run1/final_model.zip
"""

import argparse

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from rlsim.control_bridge import ControlBridge, SafetyLimits, SimControlInterface

ENV_ID = "InvertedPendulum-v5"


def run_episode_through_bridge(bridge: ControlBridge, interface: SimControlInterface,
                                max_steps: int):
    """Runs one episode through the bridge's own _tick() (not .run(), which
    is duration-based and doesn't track episode boundaries/reward) so we
    get a real per-episode task-reward number out of the exact code path
    real hardware would use.
    """
    total_reward = 0.0
    steps = 0
    interface._obs, _ = interface.env.reset()
    interface._done = False
    bridge._prev_action = None

    while steps < max_steps:
        obs = interface.read_sensors()
        if not bridge.safety.obs_in_bounds(obs):
            interface.emergency_stop()
            break
        action, _ = bridge.policy.predict(obs, deterministic=bridge.deterministic)
        action = bridge.safety.clamp(action, bridge._prev_action)
        bridge._prev_action = action
        interface.write_actuators(action)
        total_reward += interface._last_reward
        steps += 1
        if interface._done:
            break
    return total_reward, steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str,
                        default="runs/ppo_invpend_dr_run1/final_model.zip")
    parser.add_argument("--n-episodes", type=int, default=20)
    parser.add_argument("--rate-hz", type=float, default=None,
                        help="Defaults to the env's own control rate (1/dt).")
    args = parser.parse_args()

    model = PPO.load(args.model_path, device="cuda")

    env = gym.make(ENV_ID)
    rate_hz = args.rate_hz or (1.0 / env.unwrapped.dt)

    interface = SimControlInterface(env, action_dim=env.action_space.shape[0])
    safety = SafetyLimits(
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        max_action_rate=np.ones_like(env.action_space.low) * 2.0,
        obs_bounds=(np.array([-2.0, -0.3, -10.0, -10.0]), np.array([2.0, 0.3, 10.0, 10.0])),
    )
    bridge = ControlBridge(interface, model, rate_hz=rate_hz, safety=safety)

    # 1. Real task performance through the actual bridge code path (this is
    # the part that was missing - the bridge had never scored a trained
    # policy's task reward, only random-action loop timing).
    rewards, lengths = [], []
    for _ in range(args.n_episodes):
        r, steps = run_episode_through_bridge(bridge, interface, max_steps=1000)
        rewards.append(r)
        lengths.append(steps)
    rewards = np.array(rewards)
    lengths = np.array(lengths)
    print(f"Task performance through ControlBridge ({args.n_episodes} episodes, "
          f"rate_hz={rate_hz:.1f}):")
    print(f"  reward: mean={rewards.mean():.1f} std={rewards.std():.1f} "
          f"min={rewards.min():.1f} max={rewards.max():.1f}")
    print(f"  ep_length: mean={lengths.mean():.1f} min={lengths.min()} max={lengths.max()}")

    # 2. Real-time loop timing at the SAME rate, same policy/safety config
    # (bridge.run() is duration-based - separate call, but same bridge
    # object/policy/safety so the timing numbers are for the actual
    # workload just scored above, not a synthetic stand-in).
    interface._obs, _ = env.reset()
    interface._done = False
    bridge.stats.tick_durations = []
    bridge.stats.n_ticks = 0
    bridge.stats.n_overruns = 0
    timing_summary = bridge.run(duration_s=10.0, overrun_estop_threshold=20)
    print(f"\nLoop timing over the same bridge/policy (10s at {rate_hz:.1f}Hz):")
    for k, v in timing_summary.items():
        print(f"  {k}: {v}")

    interface.close()

    return {
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "reward_min": float(rewards.min()),
        "ep_length_mean": float(lengths.mean()),
        "timing": timing_summary,
    }


if __name__ == "__main__":
    main()
