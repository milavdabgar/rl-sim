"""
Causal test (2026-07-31, Milav's design): does action-latency sensitivity
on the rotary pendulum track the dimensionless ratio R = delay * omega,
where omega = sqrt(m*g*l/(I+m*l^2)) is the pendulum's own local
instability growth rate near the upright equilibrium? The pendulum (fast,
unstable, latency devastating) and SO-101 manipulation (quasi-static,
latency irrelevant even redesigned to remove slack - see RESEARCH-GOAL.md)
gave two data points supporting a "fast/unstable dynamics is what makes
latency dangerous" story - but two different embodiments have too many
confounds to trust that story causally. This sweeps the PENDULUM'S OWN
physical parameters (which set omega) while holding the real-time delay
fixed (ACTION_LATENCY_RANGE=(0,2) steps @ 50Hz = 0-40ms, unchanged
throughout - control rate is deliberately NOT swept, since changing Hz
while holding delay-in-seconds fixed would confound control bandwidth/
reactivity with the delay/omega ratio, a different causal question than
the one being asked here), directly testing the crossover on ONE system.

Two independent knobs, both changing omega, used as a cross-validation of
each other - if latency-sensitivity depends only on the resulting R and
not on WHICH physical parameter produced it, that's real evidence for the
causal claim, not an artifact of one specific parameter's side effects:
  - INERTIA sweep (primary - checked numerically to have far stronger
    leverage over R than length: omega ~ 1/sqrt(I) in the regime that
    matters here, vs. length's much weaker ~1/sqrt(l) decay, which would
    need L~5m to reach a clearly-negligible R). Holds pendulum_com_m at
    nominal, varies pendulum_i_com_swing.
  - LENGTH sweep (cross-validation - the more physically-intuitive knob,
    within a genuinely buildable range for this class of hardware, 51mm-
    400mm). Holds pendulum_i_com_swing at nominal, varies pendulum_com_m.

Both hold PENDULUM_MASS_KG, the arm, motor limits, control rate, and
reward function fixed - only the two parameters that directly enter
omega's formula change. The 4 most physically extreme inertia points are
NOT literally buildable hardware variants at this scale (verified: I=1.5e-2
implies a ~1m radius of gyration around a point 51mm from the pivot,
absurd for a compact bob) - they're legitimate points on the underlying
physics-parameter continuum for isolating the causal ratio, not hardware-
roadmap recommendations. Kept explicit here so results aren't
misread as buildable design proposals.

upright_reset_frac=1.0 for every point (not the usual 0.0 default) -
deliberately decouples this experiment from swing-up difficulty, which is
a separate axis from the LOCAL near-equilibrium instability the omega
derivation is about. A much "slower" pendulum variant might also take
longer to swing up from hanging; testing pure balance-holding from
near-upright isolates exactly the mechanism under test.

Each of the 8 physics points gets its OWN flat SAC policy trained under
physics held at NO_OP except the one swept parameter (matching the
original latency_only baseline's own NO_OP-physics convention throughout
the whole prior investigation - see "Physics DR + world-model belief
fix" in RESEARCH-GOAL.md), 2M steps (matching that same established
budget for direct comparability). Deliberately NOT building the world-
model/curriculum-DR pipeline here - this experiment is about locating the
CAUSAL CROSSOVER of the base flat-policy failure mode, not re-validating
the fix at every point; that would be a natural, larger follow-up, not
needed to answer the crossover question.

Statistics: upright_frac is a CONTINUOUS per-episode quantity (fraction of
within-episode steps near upright), not a per-episode binary outcome -
unlike SO-101's success/grasped rates, a two-proportion z-test here would
wrongly treat correlated within-episode steps as independent trials. Uses
Welch's t-test on per-episode upright_frac (mean+/-std across n episodes),
matching this project's own established convention for exactly this kind
of continuous per-seed/per-episode metric (the Ant/HalfCheetah
barrier-shaping ablations).

Run: ./scripts/run.sh python -m rlsim.diag_pendulum_latency_crossover --smoke-test
     ./scripts/run.sh python -m rlsim.diag_pendulum_latency_crossover
"""

import argparse
import json
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

import gymnasium as gym  # noqa: E402
import rlsim.rotary_pendulum_env  # noqa: F401,E402 - registers RotaryInvertedPendulum-v0
from rlsim.domain_randomization import DomainRandomizationWrapper  # noqa: E402
from rlsim.rotary_pendulum_env import GRAVITY, PENDULUM_MASS_KG  # noqa: E402

ENV_ID = "RotaryInvertedPendulum-v0"
NO_OP_RANGE = (1.0, 1.0)
ACTION_LATENCY_RANGE = (0, 2)  # 0-40ms @ 50Hz - fixed in real time across every sweep point

# Nominal grounded hardware values (see rotary_pendulum_env.py's own citations)
NOMINAL_COM_M = 0.051
NOMINAL_I_COM = 8.06e-6

# 8 sweep points: shared nominal + 3 length + 4 inertia (verified 2026-07-31,
# see RESEARCH-GOAL.md for the derivation and full numeric table)
SWEEP_POINTS = [
    {"name": "nominal", "l": NOMINAL_COM_M, "I": NOMINAL_I_COM, "knob": "shared"},
    {"name": "length_100mm", "l": 0.100, "I": NOMINAL_I_COM, "knob": "length"},
    {"name": "length_200mm", "l": 0.200, "I": NOMINAL_I_COM, "knob": "length"},
    {"name": "length_400mm", "l": 0.400, "I": NOMINAL_I_COM, "knob": "length"},
    {"name": "inertia_5e-5", "l": NOMINAL_COM_M, "I": 5e-5, "knob": "inertia"},
    {"name": "inertia_3e-4", "l": NOMINAL_COM_M, "I": 3e-4, "knob": "inertia"},
    {"name": "inertia_2e-3", "l": NOMINAL_COM_M, "I": 2e-3, "knob": "inertia"},
    {"name": "inertia_1.5e-2", "l": NOMINAL_COM_M, "I": 1.5e-2, "knob": "inertia"},
]


def omega_and_R(l, I, delay_s=ACTION_LATENCY_RANGE[1] / 50.0):
    m = PENDULUM_MASS_KG
    w = float(np.sqrt(m * GRAVITY * l / (I + m * l ** 2)))
    return w, delay_s * w


def make_env(l, I, action_latency, seed=None):
    def _make():
        env = gym.make(ENV_ID, upright_reset_frac=1.0, pendulum_com_m=l, pendulum_i_com_swing=I)
        return DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
            obs_noise_std=0.0,
            action_latency_range=ACTION_LATENCY_RANGE if action_latency else None,
            seed=seed,
        )
    return _make


def train_one_point(point, target_timesteps, n_envs, smoke_test, continue_from=None):
    """continue_from : path to an existing checkpoint (.zip) to resume from
    - added after an environment restart killed the sweep mid-point-7 with
    a valid best_model.zip at 1.065M/2M steps (2026-08-01). Reuses this
    project's standard --continue-from warm-start pattern rather than
    wasting already-completed training."""
    run_name = f"sac_pendulum_crossover_{point['name']}_{int(time.time())}"
    print(f"\n=== Training {point['name']} (l={point['l']}, I={point['I']:.3e}) -> {run_name} "
          f"{'(continuing from ' + continue_from + ')' if continue_from else ''} ===", flush=True)

    train_env = make_vec_env(
        make_env(point["l"], point["I"], action_latency=True, seed=0),
        n_envs=n_envs, vec_env_cls=SubprocVecEnv,
    )
    eval_env = make_vec_env(
        make_env(point["l"], point["I"], action_latency=False, seed=1000), n_envs=1,
    )

    if continue_from:
        model = SAC.load(continue_from, env=train_env, device="cuda")
        print(f"Resumed at num_timesteps={model.num_timesteps}", flush=True)
    else:
        model = SAC(
            "MlpPolicy", train_env, device="cuda", seed=0, verbose=0,
            tensorboard_log="runs/",
            buffer_size=1_000_000,
            learning_starts=200 if smoke_test else 10_000,
            batch_size=256, learning_rate=3e-4, gamma=0.99, ent_coef="auto",
        )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=max((500 if smoke_test else 5000) // n_envs, 1),
        n_eval_episodes=2 if smoke_test else 10,
        deterministic=True,
    )
    target = 2_000 if smoke_test else target_timesteps
    remaining = target - model.num_timesteps if continue_from else target
    model.learn(total_timesteps=remaining,
                callback=eval_callback, tb_log_name=run_name, progress_bar=False,
                reset_num_timesteps=(continue_from is None))
    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()
    return run_name, f"runs/{run_name}/final_model.zip"


def eval_latency_off_on(model_path, point, n_episodes):
    model = SAC.load(model_path, device="cpu")
    results = {}
    for label, action_latency in [("off", False), ("on", True)]:
        env = make_env(point["l"], point["I"], action_latency=action_latency, seed=2000)()
        upright_fracs, rewards = [], []
        for ep in range(n_episodes):
            obs, info = env.reset()
            done = False
            n_upright, n_steps, ep_reward = 0, 0, 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                n_upright += int(info["upright"])
                n_steps += 1
                done = terminated or truncated
            upright_fracs.append(n_upright / n_steps)
            rewards.append(ep_reward)
        env.close()
        results[label] = {
            "upright_frac_mean": float(np.mean(upright_fracs)),
            "upright_frac_std": float(np.std(upright_fracs)),
            "upright_fracs": upright_fracs,
            "reward_mean": float(np.mean(rewards)),
        }

    t, p = stats.ttest_ind(results["off"]["upright_fracs"], results["on"]["upright_fracs"], equal_var=False)
    results["welch_t"] = float(t)
    results["welch_p"] = float(p)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-eval-episodes", type=int, default=60)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default="runs/pendulum_latency_crossover_results.json")
    parser.add_argument("--continue-from", type=str, default=None,
        help="Resume the NEXT not-yet-completed point from this checkpoint "
             "(e.g. an interrupted run's best_model.zip) instead of "
             "training it from scratch. Only applies to the first point "
             "actually run this invocation.")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"

    # Resumable by default (2026-08-01, after an environment restart killed
    # the sweep mid-point-7): if --output already has results, skip any
    # point whose name is already present rather than re-running it or
    # requiring the caller to track progress manually.
    all_results = []
    done_names = set()
    try:
        with open(args.output) as f:
            all_results = json.load(f)
            done_names = {r["point"]["name"] for r in all_results}
            if done_names:
                print(f"Resuming: {len(done_names)} point(s) already done: {sorted(done_names)}", flush=True)
    except FileNotFoundError:
        pass

    first_remaining = True
    for point in SWEEP_POINTS:
        if point["name"] in done_names:
            continue
        w, R = omega_and_R(point["l"], point["I"])
        print(f"\n{'='*70}\nPoint: {point['name']}  knob={point['knob']}  "
              f"l={point['l']}  I={point['I']:.3e}  omega={w:.3f} rad/s  R={R:.3f}\n{'='*70}", flush=True)

        continue_from = args.continue_from if first_remaining else None
        first_remaining = False
        run_name, model_path = train_one_point(
            point, args.target_timesteps, args.n_envs, args.smoke_test, continue_from=continue_from)

        n_eval_episodes = 2 if args.smoke_test else args.n_eval_episodes
        print(f"Evaluating latency-OFF vs latency-ON ({n_eval_episodes} episodes each)...", flush=True)
        eval_results = eval_latency_off_on(model_path, point, n_episodes=n_eval_episodes)

        record = {
            "point": point, "omega": w, "R": R,
            "run_name": run_name, "model_path": model_path,
            "upright_frac_off": eval_results["off"]["upright_frac_mean"],
            "upright_frac_off_std": eval_results["off"]["upright_frac_std"],
            "upright_frac_on": eval_results["on"]["upright_frac_mean"],
            "upright_frac_on_std": eval_results["on"]["upright_frac_std"],
            "reward_off": eval_results["off"]["reward_mean"],
            "reward_on": eval_results["on"]["reward_mean"],
            "welch_t": eval_results["welch_t"],
            "welch_p": eval_results["welch_p"],
        }
        all_results.append(record)
        print(f"  R={R:.3f}: upright_frac OFF={record['upright_frac_off']:.3f} "
              f"ON={record['upright_frac_on']:.3f}  Welch t={record['welch_t']:.2f} p={record['welch_p']:.4f}",
              flush=True)

        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)

        if args.smoke_test:
            break

    print(f"\nDone. Full sweep results in {args.output}")


if __name__ == "__main__":
    main()
