"""
Experiment (2026-07-29): the predictor/belief-state family (survey family
3, arXiv:2602.00399), the other literature-identified open approach for
the action-latency POMDP - distinct from the recurrent-policy experiment
(family 2, diag_rotary_pendulum_recurrent.py) already tried. That
experiment found a real but plateaued ceiling (upright_frac 0.08-0.11,
confirmed across 2 seeds x 2 training budgets - see RESEARCH-GOAL.md).
Milav's call: try belief-state estimation before accepting the recurrent
ceiling as final, since it's the other open family, not yet attempted.

Two stages, deliberately decoupled so each answers its own question and
neither hides what the other is doing:

Stage A (--stage data, fast/cheap): does the true per-episode action
latency even leave a recoverable signature in a short window of recent
(obs, action) history? Roll out an already-trained policy
(latency_only_history_fix's best_model.zip - chosen specifically because
it does NOT see the oracle latency value itself, so its behavior isn't
already conditioned on the answer we're trying to recover) under real
latency_only conditions across the nominal physics point + the 4
robustness-sweep corners (more diverse dynamics to predict from, not
just one fixed regime). At every step, build a WINDOW_LEN-step sliding
window of (base observation, action) pairs and label it with the
episode's TRUE sampled delay (read from
DomainRandomizationWrapper's own info["domain_rand_params"]
["action_latency_steps"] - the same ground truth oracle_fix reads, used
here as a supervised TARGET instead of being handed to a policy
directly). Train a small MLP classifier (3-way: delay in {0,1,2}) and
report train/val accuracy and a confusion matrix plainly. If this
doesn't clear a real margin over the 1/3 chance baseline, that is a
genuine, useful negative result about whether delay is recoverable from
this observation history at all - worth stopping on and documenting, not
papering over by proceeding to Stage B anyway.

Stage B (--stage rl, expensive): only meaningful if Stage A's estimator
actually predicts something. Wrap the RAW (unaugmented) latency_only
observation with ONE extra scalar - the estimator's own causal, online
PREDICTION of the current delay (not ground truth, not raw history -
computed fresh at every step from a rolling window exactly matching
Stage A's feature convention). Train plain SAC (not RecurrentPPO) on
this belief-augmented observation - deliberately not stacking recurrence
and belief-state in one experiment, so whichever one helps is
attributable to that mechanism alone, not conflated. Compare the final
robustness-sweep upright_frac against the four existing baselines:
latency_only (0.00-0.03), history_fix (0.02-0.10), oracle_fix
(0.00-0.03), recurrent (0.08-0.11, current best).

Run: ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_belief_predictor --stage data
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_belief_predictor --stage rl --estimator-path runs/<...>/delay_estimator.pt
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_belief_predictor --stage data --smoke-test
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_belief_predictor --stage rl --smoke-test --estimator-path ...
"""

import argparse
import json
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

import rlsim.rotary_pendulum_env  # noqa: F401,E402
from rlsim.domain_randomization import DomainRandomizationWrapper
from rlsim.train_rotary_pendulum import (
    ACTION_LATENCY_RANGE,
    DAMPING_RANGE,
    ENV_ID,
    GEAR_RANGE,
    MASS_RANGE,
    fixed_params_env,
    robustness_sweep,
)

NO_OP_RANGE = (1.0, 1.0)
BASE_OBS_DIM = 5   # RotaryInvertedPendulum-v0's own observation_space.shape
ACTION_DIM = 1     # its action_space.shape
WINDOW_LEN = 10    # steps of (obs, action) history the predictor sees
N_DELAY_CLASSES = ACTION_LATENCY_RANGE[1] - ACTION_LATENCY_RANGE[0] + 1  # 3
FEATURE_DIM = WINDOW_LEN * (BASE_OBS_DIM + ACTION_DIM)

# The rollout policy for Stage A's data collection: history_fix, NOT
# oracle_fix - it never saw the ground-truth delay value itself, so its
# behavior (and the states it visits) aren't already conditioned on the
# answer we're trying to recover.
DEFAULT_ROLLOUT_MODEL = (
    "runs/sac_rotarypendulum_noiseonly_latency_only_history_fix_1785170843/best_model/best_model.zip"
)
ROLLOUT_WRAPPER_KWARGS = dict(
    mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
    friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
    obs_noise_std=0.0, action_latency_range=ACTION_LATENCY_RANGE,
    expose_action_history=True, action_history_len=2, expose_latency_value=False,
)


def _sweep_points():
    """Same 5 held-out corners as train_rotary_pendulum.robustness_sweep -
    duplicated inline rather than refactored out, to avoid touching shared
    code for a self-contained diagnostic."""
    levels = {
        "mass": [MASS_RANGE[0], 1.0, MASS_RANGE[1]],
        "damping": [DAMPING_RANGE[0], 1.0, DAMPING_RANGE[1]],
        "gear": [GEAR_RANGE[0], 1.0, GEAR_RANGE[1]],
    }
    return [
        {"mass": levels["mass"][0], "damping": levels["damping"][0], "gear": levels["gear"][0]},
        {"mass": levels["mass"][1], "damping": levels["damping"][1], "gear": levels["gear"][1]},
        {"mass": levels["mass"][2], "damping": levels["damping"][2], "gear": levels["gear"][2]},
        {"mass": levels["mass"][0], "damping": levels["damping"][2], "gear": levels["gear"][0]},
        {"mass": levels["mass"][2], "damping": levels["damping"][0], "gear": levels["gear"][2]},
    ]


# ---------------------------------------------------------------------
# Stage A: data collection + supervised delay classifier
# ---------------------------------------------------------------------

class DelayEstimator(nn.Module):
    """Small MLP: WINDOW_LEN-step (obs, action) history -> 3-way delay
    class logits. Kept intentionally tiny - this is a diagnostic, not a
    architecture search, and it needs to run cheaply inside every
    SubprocVecEnv worker in Stage B."""

    def __init__(self, input_dim=FEATURE_DIM, n_classes=N_DELAY_CLASSES, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def collect_rollout_data(rollout_model, n_episodes_per_point, stride, seed_base=0):
    """Rolls out `rollout_model` (a loaded SAC model matching
    ROLLOUT_WRAPPER_KWARGS's observation shape) under real latency_only
    conditions across the nominal point + 4 sweep corners, building a
    WINDOW_LEN-step (base_obs, action) feature at every step and labeling
    it with the episode's true sampled delay. Subsamples every `stride`
    steps within each episode to cut down on highly-correlated adjacent
    windows.
    """
    all_features, all_labels = [], []
    episode_idx = 0
    for point in _sweep_points():
        for _ in range(n_episodes_per_point):
            env = gym.make(ENV_ID)
            env = fixed_params_env(
                env, mass_scale=point["mass"], damping_scale=point["damping"],
                gear_scale=point["gear"],
            )
            env = DomainRandomizationWrapper(
                env, seed=seed_base + episode_idx, **ROLLOUT_WRAPPER_KWARGS)
            episode_idx += 1

            obs, info = env.reset()
            true_delay = info["domain_rand_params"]["action_latency_steps"]
            obs_hist = [np.zeros(BASE_OBS_DIM, dtype=np.float32) for _ in range(WINDOW_LEN)]
            act_hist = [np.zeros(ACTION_DIM, dtype=np.float32) for _ in range(WINDOW_LEN)]

            step_feats = []
            done = False
            while not done:
                action, _ = rollout_model.predict(obs, deterministic=True)
                base_obs = np.asarray(obs[:BASE_OBS_DIM], dtype=np.float32)
                obs_hist.append(base_obs)
                obs_hist.pop(0)
                act_hist.append(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM))
                act_hist.pop(0)
                step_feats.append(np.concatenate(obs_hist + act_hist))

                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            for i in range(0, len(step_feats), stride):
                all_features.append(step_feats[i])
                all_labels.append(true_delay)
            env.close()

    return np.array(all_features, dtype=np.float32), np.array(all_labels, dtype=np.int64)


def train_estimator(features, labels, n_epochs, val_frac=0.2, seed=0):
    """Trains DelayEstimator via a plain train/val split + cross-entropy.
    Returns (model, train_acc, val_acc, val_confusion_matrix)."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    x_train = torch.from_numpy(features[train_idx])
    y_train = torch.from_numpy(labels[train_idx])
    x_val = torch.from_numpy(features[val_idx])
    y_val = torch.from_numpy(labels[val_idx])

    model = DelayEstimator()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    batch_size = min(256, len(train_idx))
    for epoch in range(n_epochs):
        perm_e = torch.randperm(len(train_idx))
        for start in range(0, len(train_idx), batch_size):
            idx = perm_e[start:start + batch_size]
            opt.zero_grad()
            logits = model(x_train[idx])
            loss = loss_fn(logits, y_train[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        train_pred = model(x_train).argmax(dim=-1)
        val_pred = model(x_val).argmax(dim=-1)
    train_acc = float((train_pred == y_train).float().mean())
    val_acc = float((val_pred == y_val).float().mean())

    confusion = np.zeros((N_DELAY_CLASSES, N_DELAY_CLASSES), dtype=int)
    for true_c, pred_c in zip(y_val.numpy(), val_pred.numpy()):
        confusion[true_c, pred_c] += 1

    return model, train_acc, val_acc, confusion


def run_stage_data(args):
    assert torch.cuda.is_available(), "GPU not available"
    n_episodes = 2 if args.smoke_test else args.n_episodes_per_point
    n_epochs = 2 if args.smoke_test else args.n_epochs
    stride = args.stride

    print(f"Loading rollout policy from {args.rollout_model}...")
    rollout_model = SAC.load(args.rollout_model, device="cuda")

    print(f"Collecting rollout data: {n_episodes} episodes x 5 points, "
          f"window_len={WINDOW_LEN}, stride={stride}...")
    t0 = time.time()
    features, labels = collect_rollout_data(rollout_model, n_episodes, stride)
    print(f"Collected {len(labels)} (feature, label) rows in {time.time() - t0:.1f}s. "
          f"Label distribution: "
          f"{ {int(c): int((labels == c).sum()) for c in range(N_DELAY_CLASSES)} }")

    print(f"Training delay estimator ({n_epochs} epochs)...")
    model, train_acc, val_acc, confusion = train_estimator(features, labels, n_epochs)
    chance = 1.0 / N_DELAY_CLASSES
    print(f"Train accuracy: {train_acc:.3f}  Val accuracy: {val_acc:.3f}  "
          f"(chance baseline: {chance:.3f})")
    print("Val confusion matrix (rows=true delay, cols=predicted delay):")
    print(confusion)

    run_name = f"belief_predictor_stageA_{int(time.time())}"
    out_dir = f"runs/{run_name}"
    import os
    os.makedirs(out_dir, exist_ok=True)
    estimator_path = f"{out_dir}/delay_estimator.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "input_dim": FEATURE_DIM,
        "n_classes": N_DELAY_CLASSES,
        "window_len": WINDOW_LEN,
        "base_obs_dim": BASE_OBS_DIM,
        "action_dim": ACTION_DIM,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "confusion_matrix": confusion.tolist(),
    }, estimator_path)
    print(f"Saved estimator to {estimator_path}")
    print(f"Done. Logs in {out_dir}/")


# ---------------------------------------------------------------------
# Stage B: belief-augmented SAC
# ---------------------------------------------------------------------

class BeliefLatencyWrapper(gym.Wrapper):
    """Appends ONE extra observation scalar: a pretrained DelayEstimator's
    own causal, online prediction of the current delay class (normalized
    to [0, 1] by dividing by the max modeled delay) - NOT ground truth,
    NOT raw action/obs history. The estimator runs in eval mode, CPU,
    no_grad; loaded fresh inside this wrapper's own process so it's safe
    to use inside SubprocVecEnv workers.

    Feature convention matches collect_rollout_data() in Stage A exactly:
    at step t, the window ends at (obs_t, action_t) - the observation
    used to pick the just-taken action, and that action itself - so the
    prediction returned alongside obs_{t+1} is computed from the same
    basis Stage A trained on. The one acknowledged mismatch: reset()
    has no prior action yet, so the very first returned observation's
    belief scalar comes from an all-zero window, a state never explicitly
    seen in Stage A's training data (Stage A's first labeled row already
    includes one real action). Self-corrects from the first step onward;
    not worth extra engineering to close for a diagnostic.
    """

    def __init__(self, env, estimator, window_len, base_obs_dim, action_dim, max_delay):
        super().__init__(env)
        self.estimator = estimator
        self.estimator.eval()
        self.window_len = window_len
        self.base_obs_dim = base_obs_dim
        self.action_dim = action_dim
        self.max_delay = max_delay
        obs_low = np.concatenate([env.observation_space.low, [0.0]])
        obs_high = np.concatenate([env.observation_space.high, [1.0]])
        self.observation_space = gym.spaces.Box(
            low=obs_low, high=obs_high, dtype=env.observation_space.dtype)
        self._obs_hist = None
        self._act_hist = None
        self._last_obs = None

    def _predict_scalar(self):
        feat = np.concatenate(self._obs_hist + self._act_hist).astype(np.float32)
        with torch.no_grad():
            logits = self.estimator(torch.from_numpy(feat).unsqueeze(0))
            pred_class = int(logits.argmax(dim=-1).item())
        return pred_class / self.max_delay

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._obs_hist = [np.zeros(self.base_obs_dim, dtype=np.float32) for _ in range(self.window_len)]
        self._act_hist = [np.zeros(self.action_dim, dtype=np.float32) for _ in range(self.window_len)]
        self._last_obs = np.asarray(obs, dtype=np.float32)
        pred_scalar = self._predict_scalar()
        return np.concatenate([obs, [pred_scalar]]).astype(obs.dtype), info

    def step(self, action):
        self._obs_hist.append(self._last_obs)
        self._obs_hist.pop(0)
        self._act_hist.append(np.asarray(action, dtype=np.float32).reshape(self.action_dim))
        self._act_hist.pop(0)
        pred_scalar = self._predict_scalar()

        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        aug_obs = np.concatenate([obs, [pred_scalar]]).astype(obs.dtype)
        return aug_obs, reward, terminated, truncated, info


def _load_estimator(estimator_path):
    ckpt = torch.load(estimator_path, map_location="cpu")
    model = DelayEstimator(ckpt["input_dim"], ckpt["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def make_belief_env(estimator_path, seed=None, for_eval=False):
    def _make():
        estimator, ckpt = _load_estimator(estimator_path)
        env = gym.make(ENV_ID)
        env = DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
            obs_noise_std=0.0,
            action_latency_range=None if for_eval else ACTION_LATENCY_RANGE,
            expose_action_history=False, expose_latency_value=False,
            seed=seed,
        )
        return BeliefLatencyWrapper(
            env, estimator, ckpt["window_len"], ckpt["base_obs_dim"],
            ckpt["action_dim"], max_delay=ACTION_LATENCY_RANGE[1])
    return _make


def _belief_sweep_wrapper(estimator_path):
    def _wrap(env):
        estimator, ckpt = _load_estimator(estimator_path)
        wrapped = DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
            obs_noise_std=0.0, action_latency_range=None,
            expose_action_history=False, expose_latency_value=False,
        )
        return BeliefLatencyWrapper(
            wrapped, estimator, ckpt["window_len"], ckpt["base_obs_dim"],
            ckpt["action_dim"], max_delay=ACTION_LATENCY_RANGE[1])
    return _wrap


def run_stage_rl(args):
    assert args.estimator_path, "--estimator-path is required for --stage rl"
    assert torch.cuda.is_available(), "GPU not available"
    device = "cuda"
    target_timesteps = 8_000 if args.smoke_test else args.target_timesteps

    run_name = f"sac_rotarypendulum_noiseonly_latency_only_belief_fix_{int(time.time())}"

    train_env = make_vec_env(
        make_belief_env(args.estimator_path, seed=0, for_eval=False),
        n_envs=4, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(
        make_belief_env(args.estimator_path, for_eval=True), n_envs=1)

    if args.continue_from:
        model = SAC.load(args.continue_from, env=train_env, device=device)
        print(f"Continuing training from {args.continue_from} "
              f"(num_timesteps={model.num_timesteps})")
    else:
        model = SAC(
            "MlpPolicy",
            train_env,
            device=device,
            seed=0,
            verbose=1,
            tensorboard_log="runs/",
            buffer_size=1_000_000,
            learning_starts=500 if args.smoke_test else 10_000,
            batch_size=256,
            learning_rate=3e-4,
            gamma=0.99,
            ent_coef="auto",
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=(1000 // 4) if args.smoke_test else max(5000 // 4, 1),
        n_eval_episodes=2 if args.smoke_test else 10,
        deterministic=True,
    )

    remaining_timesteps = (
        target_timesteps - model.num_timesteps if args.continue_from
        else target_timesteps
    )
    model.learn(total_timesteps=remaining_timesteps, callback=eval_callback,
                tb_log_name=run_name, progress_bar=False,
                reset_num_timesteps=(args.continue_from is None))
    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()

    print("Running robustness sweep (belief-augmented observation)...")
    sweep_results = robustness_sweep(
        model, n_episodes=2 if args.smoke_test else 10,
        env_wrapper=_belief_sweep_wrapper(args.estimator_path))
    for r in sweep_results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"min={r['min']:.1f} max={r['max']:.1f} upright_frac={r['upright_frac_mean']:.2f}")
    with open(f"runs/{run_name}/robustness_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)
    print(f"Done. Logs in runs/{run_name}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["data", "rl"], required=True)
    parser.add_argument("--smoke-test", action="store_true",
        help="Tiny run (few episodes / few epochs / few RL steps) to catch "
             "integration bugs before committing real time - not a result.")
    # Stage A args
    parser.add_argument("--rollout-model", type=str, default=DEFAULT_ROLLOUT_MODEL)
    parser.add_argument("--n-episodes-per-point", type=int, default=100)
    parser.add_argument("--n-epochs", type=int, default=30)
    parser.add_argument("--stride", type=int, default=4)
    # Stage B args
    parser.add_argument("--estimator-path", type=str, default=None)
    parser.add_argument("--target-timesteps", type=int, default=2_000_000)
    parser.add_argument("--continue-from", type=str, default=None)
    args = parser.parse_args()

    if args.stage == "data":
        run_stage_data(args)
    else:
        run_stage_rl(args)


if __name__ == "__main__":
    main()
