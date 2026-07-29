"""
Experiment (2026-07-29/30): a lightweight, self-supervised world-model /
learned latent-dynamics representation, tried before accepting the
recurrent-policy ceiling (upright_frac 0.08-0.11, confirmed across 2
seeds x 2 budgets) as final. Milav's call, deliberately NOT moving to the
SO-100 hardware phase yet - one more, bigger simulation approach first.

Context: `belief_fix` showed a policy fed an 83%-accurate delay
*classifier*'s prediction still floors at upright_frac ~0.00, matching
`oracle_fix`'s 100%-accurate-ground-truth floor - three flat-policy
observation-augmentation variants (history, oracle, belief) now agree on
the same ceiling. `recurrent` (RecurrentPPO's opaque LSTM, trained
end-to-end via RL alone) broke past that floor, but only partially. The
hypothesis here: RecurrentPPO's hidden state gets only a weak, incidental
training signal for tracking delay (it emerges as a side effect of the
policy/value loss, not a direct objective) - a representation trained
with an EXPLICIT prediction objective (predict the next observation, not
classify a delay label) might capture a richer, more useful belief state
than either the classifier scalar or the RL-incidental LSTM state. This
also isn't just about this one task: a component that infers hidden
context from a short interaction window via self-supervised prediction is
exactly the building block the broader cross-embodiment/meta-RL research
direction (see RESEARCH-GOAL.md's "Long-term vision & mission") needs
later - worth the bigger investment here.

Deliberately scoped down from a full Dreamer-style latent-imagination/
planning world model (much bigger than this diagnostic needs) to "train a
filter via next-observation prediction, then use its hidden state as an
observation augmentation" - one clear step up from belief_fix's single
classifier scalar, not a full model-based-RL rewrite.

Three stages:

Stage 1 (--stage data): roll out the `history_fix` checkpoint (SAC,
*stochastic* sampling this time - deterministic=False - for broader state
coverage than a converged deterministic policy alone would visit) under
real `latency_only` conditions across nominal physics + the 4
robustness-sweep corners. Logs full (obs, action, next_obs) sequences per
episode (this env's episodes are always exactly 400 steps - no early
termination, see rotary_pendulum_env.py's MAX_EPISODE_STEPS/truncation)
and saves them to disk for reuse.

Stage 2 (--stage world-model): trains a small GRU-based world model
(encoder: (obs_t, action_t) -> GRU -> hidden state h_t; decoder: h_t ->
predicted obs_{t+1}) via teacher-forced next-observation-prediction MSE,
split by EPISODE (not by timestep - adjacent timesteps within an episode
are highly correlated, so a timestep-level split would leak). Reports
validation MSE against a naive "predict no change" baseline and a
per-observation-dimension R² relative to that baseline, plainly - same
standing discipline as belief_fix's Stage A: a model that doesn't clearly
beat the naive baseline is a real, stopping-worthy negative result about
whether this env's dynamics are predictable from a short window at all,
not a reason to proceed to Stage 3 anyway.

Stage 3 (--stage rl): if Stage 2 predicts well, wrap the env to expose
the world model's own causal, online hidden state (the FULL vector, not
a scalar - deliberately richer than belief_fix's single-scalar
augmentation, since the hypothesis under test is specifically that a
richer, prediction-trained belief state helps where a single classifier
scalar didn't) as an observation augmentation, then train plain SAC (not
RecurrentPPO) on top. SAC, not RecurrentPPO, for the same reason
belief_fix used SAC: the point is testing whether an explicitly-trained
belief representation helps a policy on its own, decoupled from
architecture-level recurrence in the policy itself - stacking both in one
experiment (a recurrent policy ALSO consuming a learned recurrent belief
state) would leave no way to tell which mechanism is doing the work,
exactly the confound Milav flagged for belief_fix and equally applicable
here. Compares final robustness-sweep upright_frac against all five
existing baselines: latency_only (0.00-0.03), history_fix (0.02-0.10),
oracle_fix (0.00-0.03), belief_fix (0.00-0.003), recurrent (0.08-0.11).

Run: ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_worldmodel --stage data
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_worldmodel --stage world-model --data-path runs/<...>/rollout_data.npz
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_worldmodel --stage rl --worldmodel-path runs/<...>/world_model.pt
     (each stage also accepts --smoke-test)
"""

import argparse
import json
import os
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
EPISODE_LEN = 400  # fixed, no early termination (see module docstring)
HIDDEN_SIZE = 16   # GRU hidden state size - the belief-state dimensionality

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
    """Same 5 held-out corners used throughout this investigation."""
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
# Stage 1: sequence data collection
# ---------------------------------------------------------------------

def collect_sequences(rollout_model, n_episodes_per_point, seed_base=0):
    """Rolls out `rollout_model` (matching ROLLOUT_WRAPPER_KWARGS's
    observation shape) *stochastically* under real latency_only
    conditions across nominal + the 4 sweep corners, logging full
    (obs, action, next_obs) sequences (raw BASE_OBS_DIM-dim observations,
    not the rollout policy's own augmented view).
    """
    obs_seqs, action_seqs, next_obs_seqs = [], [], []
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
            obs_ep, action_ep, next_obs_ep = [], [], []
            done = False
            while not done:
                action, _ = rollout_model.predict(obs, deterministic=False)
                base_obs = np.asarray(obs[:BASE_OBS_DIM], dtype=np.float32)
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_base_obs = np.asarray(next_obs[:BASE_OBS_DIM], dtype=np.float32)

                obs_ep.append(base_obs)
                action_ep.append(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM))
                next_obs_ep.append(next_base_obs)

                obs = next_obs
                done = terminated or truncated

            obs_seqs.append(np.stack(obs_ep))
            action_seqs.append(np.stack(action_ep))
            next_obs_seqs.append(np.stack(next_obs_ep))
            env.close()

    return (np.stack(obs_seqs).astype(np.float32),
            np.stack(action_seqs).astype(np.float32),
            np.stack(next_obs_seqs).astype(np.float32))


def run_stage_data(args):
    assert torch.cuda.is_available(), "GPU not available"
    n_episodes = 2 if args.smoke_test else args.n_episodes_per_point

    print(f"Loading rollout policy from {args.rollout_model} (stochastic sampling)...")
    rollout_model = SAC.load(args.rollout_model, device="cuda")

    print(f"Collecting sequences: {n_episodes} episodes x 5 points...")
    t0 = time.time()
    obs_seqs, action_seqs, next_obs_seqs = collect_sequences(rollout_model, n_episodes)
    print(f"Collected {obs_seqs.shape[0]} episodes ({obs_seqs.shape}) in {time.time() - t0:.1f}s")

    run_name = f"belief_worldmodel_stage1_{int(time.time())}"
    out_dir = f"runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    data_path = f"{out_dir}/rollout_data.npz"
    np.savez(data_path, obs=obs_seqs, action=action_seqs, next_obs=next_obs_seqs)
    print(f"Saved to {data_path}")
    print(f"Done. Logs in {out_dir}/")


# ---------------------------------------------------------------------
# Stage 2: self-supervised world model
# ---------------------------------------------------------------------

class WorldModel(nn.Module):
    """encoder: (obs_t, action_t) -> GRU -> h_t; decoder: h_t -> predicted
    DELTA (obs_{t+1} - obs_t), added back to obs_t for the final
    prediction. Teacher-forced (consumes true obs_t at every step, not its
    own past predictions) - deliberately simple, not a full autoregressive
    imagination model.

    Two normalization fixes, both found necessary by inspecting the first
    (broken) training attempt's per-dimension results rather than assumed
    upfront:
    - Per-dimension OBS normalization (registered buffers, so they travel
      with state_dict/.to(device) automatically): this env's 5 obs dims
      span very different scales (pen_vel std ~21 rad/s vs. motor_pos std
      ~1), and an unnormalized MSE loss let the highest-variance dim
      dominate the gradient, leaving low-variance dims essentially
      untrained (first attempt: aggregate val MSE 6.8x WORSE than a naive
      "predict no change" baseline).
    - Predicting the DELTA, not the absolute next_obs, and normalizing
      the delta separately (its own, typically much smaller and near-
      zero-mean, scale): even after obs normalization, motor_pos was
      still catastrophically bad (R^2 -13) because it changes very little
      per step (delta std ~0.057 vs. its own absolute std ~1.04) -
      forcing the network to reproduce nearly all of a slow-changing
      dimension's *absolute* value through a 16-dim bottleneck is a much
      harder target than predicting "how much did it change," which
      naturally defaults toward zero for slow dimensions. Standard
      practice for world models on continuous physical systems, adopted
      here once the failure mode made clear why it mattered for this env
      specifically, not applied blindly upfront.

    Both training (here) and Stage 3's online inference
    (WorldModelBeliefWrapper) go through the same obs normalization for
    the encoder input, so they can't drift out of sync. The delta
    normalization/decoder is only used for training/evaluation - Stage 3
    only consumes the GRU's hidden state, never the decoder output.
    """

    def __init__(self, obs_dim=BASE_OBS_DIM, action_dim=ACTION_DIM, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size=obs_dim + action_dim, hidden_size=hidden_size, batch_first=True)
        self.decoder = nn.Linear(hidden_size, obs_dim)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("delta_mean", torch.zeros(obs_dim))
        self.register_buffer("delta_std", torch.ones(obs_dim))

    def set_normalization(self, obs_mean, obs_std, delta_mean, delta_std):
        self.obs_mean.copy_(torch.as_tensor(obs_mean, dtype=torch.float32))
        self.obs_std.copy_(torch.as_tensor(obs_std, dtype=torch.float32).clamp(min=1e-3))
        self.delta_mean.copy_(torch.as_tensor(delta_mean, dtype=torch.float32))
        self.delta_std.copy_(torch.as_tensor(delta_std, dtype=torch.float32).clamp(min=1e-3))

    def normalize_obs(self, obs):
        return (obs - self.obs_mean) / self.obs_std

    def normalize_delta(self, delta):
        return (delta - self.delta_mean) / self.delta_std

    def unnormalize_delta(self, delta_norm):
        return delta_norm * self.delta_std + self.delta_mean

    def forward(self, obs_seq, action_seq, h0=None):
        """Returns a NORMALIZED delta prediction, the GRU's hidden-state
        sequence, and its final hidden state."""
        obs_norm = self.normalize_obs(obs_seq)
        x = torch.cat([obs_norm, action_seq], dim=-1)
        h_seq, h_n = self.gru(x, h0)
        pred_delta_norm = self.decoder(h_seq)
        return pred_delta_norm, h_seq, h_n

    def predict_next_obs(self, obs_seq, action_seq, h0=None):
        """Raw-scale next-obs prediction: obs_t + unnormalized predicted delta."""
        pred_delta_norm, h_seq, h_n = self.forward(obs_seq, action_seq, h0)
        pred_delta = self.unnormalize_delta(pred_delta_norm)
        return obs_seq + pred_delta, h_seq, h_n


def train_world_model(obs_seqs, action_seqs, next_obs_seqs, n_epochs, val_frac=0.2, seed=0):
    """Episode-level train/val split (not timestep-level - adjacent
    timesteps within an episode are highly correlated). Returns
    (model, val_mse_model, val_mse_naive, per_dim_r2)."""
    rng = np.random.default_rng(seed)
    n_episodes = obs_seqs.shape[0]
    perm = rng.permutation(n_episodes)
    n_val = max(1, int(n_episodes * val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    obs_t = torch.from_numpy(obs_seqs)
    action_t = torch.from_numpy(action_seqs)
    next_obs_t = torch.from_numpy(next_obs_seqs)

    # Normalization stats from TRAIN episodes only (no val leakage).
    train_obs_flat = obs_seqs[train_idx].reshape(-1, obs_seqs.shape[-1])
    obs_mean = train_obs_flat.mean(axis=0)
    obs_std = train_obs_flat.std(axis=0)
    train_delta_flat = (next_obs_seqs[train_idx] - obs_seqs[train_idx]).reshape(-1, obs_seqs.shape[-1])
    delta_mean = train_delta_flat.mean(axis=0)
    delta_std = train_delta_flat.std(axis=0)

    model = WorldModel()
    model.set_normalization(obs_mean, obs_std, delta_mean, delta_std)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    batch_size = min(32, len(train_idx))
    for epoch in range(n_epochs):
        perm_e = np.random.permutation(train_idx)
        epoch_loss, n_batches = 0.0, 0
        for start in range(0, len(perm_e), batch_size):
            idx = perm_e[start:start + batch_size]
            opt.zero_grad()
            pred_delta_norm, _, _ = model(obs_t[idx], action_t[idx])
            target_delta_norm = model.normalize_delta(next_obs_t[idx] - obs_t[idx])
            loss = nn.functional.mse_loss(pred_delta_norm, target_delta_norm)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        if epoch == 0 or epoch == n_epochs - 1 or (epoch + 1) % max(1, n_epochs // 5) == 0:
            print(f"  epoch {epoch + 1}/{n_epochs}: normalized train MSE = {epoch_loss / n_batches:.4f}")

    model.eval()
    with torch.no_grad():
        pred_val, _, _ = model.predict_next_obs(obs_t[val_idx], action_t[val_idx])
        pred_val = pred_val.numpy()
    true_val = next_obs_t[val_idx].numpy()
    naive_val = obs_t[val_idx].numpy()  # "predict no change"

    mse_model_dim = ((pred_val - true_val) ** 2).mean(axis=(0, 1))
    mse_naive_dim = ((naive_val - true_val) ** 2).mean(axis=(0, 1))
    r2_dim = 1.0 - mse_model_dim / mse_naive_dim

    return model, float(mse_model_dim.mean()), float(mse_naive_dim.mean()), r2_dim


def run_stage_world_model(args):
    assert args.data_path, "--data-path is required for --stage world-model"
    n_epochs = 2 if args.smoke_test else args.n_epochs

    print(f"Loading rollout data from {args.data_path}...")
    d = np.load(args.data_path)
    obs_seqs, action_seqs, next_obs_seqs = d["obs"], d["action"], d["next_obs"]
    print(f"Loaded {obs_seqs.shape[0]} episodes, {obs_seqs.shape[1]} steps each")

    print(f"Training world model ({n_epochs} epochs)...")
    model, mse_model, mse_naive, r2_dim = train_world_model(
        obs_seqs, action_seqs, next_obs_seqs, n_epochs)

    print(f"Val MSE (model): {mse_model:.6f}   Val MSE (naive 'no change'): {mse_naive:.6f}")
    print(f"Aggregate reduction vs. naive: {100 * (1 - mse_model / mse_naive):.1f}%")
    print(f"Per-obs-dim R^2 vs. naive baseline: {np.round(r2_dim, 3).tolist()}")

    run_name = f"belief_worldmodel_stage2_{int(time.time())}"
    out_dir = f"runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    model_path = f"{out_dir}/world_model.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "obs_dim": BASE_OBS_DIM,
        "action_dim": ACTION_DIM,
        "hidden_size": HIDDEN_SIZE,
        "val_mse_model": mse_model,
        "val_mse_naive": mse_naive,
        "val_r2_per_dim": r2_dim.tolist(),
    }, model_path)
    print(f"Saved world model to {model_path}")
    print(f"Done. Logs in {out_dir}/")


# ---------------------------------------------------------------------
# Stage 3: world-model-belief-augmented SAC
# ---------------------------------------------------------------------

class WorldModelBeliefWrapper(gym.Wrapper):
    """Appends the world model's own causal, online GRU hidden state (the
    FULL HIDDEN_SIZE-dim vector, not a scalar) to the raw latency_only
    observation. Feature/update convention mirrors belief_fix's
    BeliefLatencyWrapper and Stage 2's training data exactly: at step t,
    the hidden state is updated using (obs_t, action_t) - the observation
    used to pick the just-taken action, and that action itself - BEFORE
    stepping the env, so the state exposed alongside obs_{t+1} was
    computed on the same basis Stage 2 trained on. Same acknowledged
    reset() mismatch as belief_fix: the very first returned observation's
    hidden state is the GRU's zero initial state, never explicitly seen
    as a "hidden state after zero real transitions" case in training (the
    first training step already reflects one real (obs, action) pair) -
    self-corrects immediately, not worth extra engineering here.
    """

    def __init__(self, env, world_model, hidden_size, obs_dim, action_dim):
        super().__init__(env)
        self.world_model = world_model
        self.world_model.eval()
        self.hidden_size = hidden_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        obs_low = np.concatenate([env.observation_space.low, np.full(hidden_size, -np.inf, dtype=np.float32)])
        obs_high = np.concatenate([env.observation_space.high, np.full(hidden_size, np.inf, dtype=np.float32)])
        self.observation_space = gym.spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        self._h = None
        self._last_obs = None

    def _gru_step(self, obs_t, action_t):
        obs_tensor = torch.from_numpy(obs_t.astype(np.float32)).view(1, 1, -1)
        action_tensor = torch.from_numpy(action_t.astype(np.float32)).view(1, 1, -1)
        with torch.no_grad():
            obs_norm = self.world_model.normalize_obs(obs_tensor)
            x = torch.cat([obs_norm, action_tensor], dim=-1)
            _, h_n = self.world_model.gru(x, self._h)
        self._h = h_n
        return h_n.squeeze(0).squeeze(0).numpy()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._h = torch.zeros(1, 1, self.hidden_size)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        h_np = self._h.squeeze(0).squeeze(0).numpy()
        return np.concatenate([obs, h_np]).astype(np.float32), info

    def step(self, action):
        action_arr = np.asarray(action, dtype=np.float32).reshape(self.action_dim)
        h_np = self._gru_step(self._last_obs, action_arr)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        aug_obs = np.concatenate([obs, h_np]).astype(np.float32)
        return aug_obs, reward, terminated, truncated, info


def _load_world_model(worldmodel_path):
    ckpt = torch.load(worldmodel_path, map_location="cpu")
    model = WorldModel(ckpt["obs_dim"], ckpt["action_dim"], ckpt["hidden_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def make_worldmodel_env(worldmodel_path, seed=None, for_eval=False):
    def _make():
        model, ckpt = _load_world_model(worldmodel_path)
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
        return WorldModelBeliefWrapper(env, model, ckpt["hidden_size"], ckpt["obs_dim"], ckpt["action_dim"])
    return _make


def _worldmodel_sweep_wrapper(worldmodel_path, latency_range=None):
    """latency_range=None (default) matches every eval/sweep convention
    used throughout this investigation: no ACTUAL latency at eval,
    measuring whether training under randomized delay produces a policy
    that generalizes to the no-delay case. Passing latency_range=
    ACTION_LATENCY_RANGE instead measures the more decision-relevant
    number directly - performance WITH real randomized delay actually
    present at test time, same as training - everything else (physics
    corners, episode count, world-model belief augmentation) identical.
    """
    def _wrap(env):
        model, ckpt = _load_world_model(worldmodel_path)
        wrapped = DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
            obs_noise_std=0.0, action_latency_range=latency_range,
            expose_action_history=False, expose_latency_value=False,
        )
        return WorldModelBeliefWrapper(wrapped, model, ckpt["hidden_size"], ckpt["obs_dim"], ckpt["action_dim"])
    return _wrap


def run_stage_rl(args):
    assert args.worldmodel_path, "--worldmodel-path is required for --stage rl"
    assert torch.cuda.is_available(), "GPU not available"
    device = "cuda"
    target_timesteps = 8_000 if args.smoke_test else args.target_timesteps

    run_name = f"sac_rotarypendulum_noiseonly_latency_only_worldmodel_fix_{int(time.time())}"

    train_env = make_vec_env(
        make_worldmodel_env(args.worldmodel_path, seed=0, for_eval=False),
        n_envs=4, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(
        make_worldmodel_env(args.worldmodel_path, for_eval=True), n_envs=1)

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

    print("Running robustness sweep (world-model-belief-augmented observation)...")
    sweep_results = robustness_sweep(
        model, n_episodes=2 if args.smoke_test else 10,
        env_wrapper=_worldmodel_sweep_wrapper(args.worldmodel_path))
    for r in sweep_results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"min={r['min']:.1f} max={r['max']:.1f} upright_frac={r['upright_frac_mean']:.2f}")
    with open(f"runs/{run_name}/robustness_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)
    print(f"Done. Logs in runs/{run_name}/")


def run_stage_eval(args):
    """Eval-only: no training. Re-runs the robustness sweep against an
    already-trained checkpoint, optionally WITH real action latency
    present at test time (--eval-latency) instead of the usual
    latency-off convention - see _worldmodel_sweep_wrapper's docstring
    for why this is a different, more decision-relevant question. CPU is
    enough for pure inference over a handful of eval episodes.
    """
    assert args.model_path, "--model-path is required for --stage eval"
    assert args.worldmodel_path, "--worldmodel-path is required for --stage eval"

    model = SAC.load(args.model_path, device="cpu")
    latency_range = ACTION_LATENCY_RANGE if args.eval_latency else None
    label = "latency-ON (real randomized delay at test time)" if args.eval_latency else "latency-OFF (usual convention)"
    print(f"Running robustness sweep, {label}...")

    sweep_results = robustness_sweep(
        model, n_episodes=args.n_eval_episodes,
        env_wrapper=_worldmodel_sweep_wrapper(args.worldmodel_path, latency_range=latency_range))
    for r in sweep_results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"min={r['min']:.1f} max={r['max']:.1f} upright_frac={r['upright_frac_mean']:.2f}")

    run_name = f"belief_worldmodel_eval_{'latencyon' if args.eval_latency else 'latencyoff'}_{int(time.time())}"
    out_dir = f"runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/robustness_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)
    print(f"Done. Logs in {out_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["data", "world-model", "rl", "eval"], required=True)
    parser.add_argument("--smoke-test", action="store_true",
        help="Tiny run (few episodes / few epochs / few RL steps) to catch "
             "integration bugs before committing real time - not a result.")
    # Stage 1 args
    parser.add_argument("--rollout-model", type=str, default=DEFAULT_ROLLOUT_MODEL)
    parser.add_argument("--n-episodes-per-point", type=int, default=100)
    # Stage 2 args
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--n-epochs", type=int, default=30)
    # Stage 3 args
    parser.add_argument("--worldmodel-path", type=str, default=None)
    parser.add_argument("--target-timesteps", type=int, default=2_000_000)
    parser.add_argument("--continue-from", type=str, default=None)
    # Eval-only stage args
    parser.add_argument("--model-path", type=str, default=None,
        help="SAC checkpoint (.zip) to evaluate - --stage eval only.")
    parser.add_argument("--eval-latency", action="store_true",
        help="Evaluate WITH real action latency present (same "
             "ACTION_LATENCY_RANGE as training), instead of the usual "
             "latency-off eval/sweep convention - --stage eval only.")
    parser.add_argument("--n-eval-episodes", type=int, default=10)
    args = parser.parse_args()

    if args.stage == "data":
        run_stage_data(args)
    elif args.stage == "world-model":
        run_stage_world_model(args)
    elif args.stage == "eval":
        run_stage_eval(args)
    else:
        run_stage_rl(args)


if __name__ == "__main__":
    main()
