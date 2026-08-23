"""
Port of the pendulum's world-model belief pipeline
(`diag_rotary_pendulum_worldmodel.py`) to the quadcopter hover task
(2026-08-02), now that `diag_quadcopter_hover_latency.py` established a
real, robust latency-induced effect here (reward p=4.97e-7 at n=100,
crash-rate p=1.81e-5 - see RESEARCH-GOAL.md) - the precondition SO-101
never had, reopening whether the pendulum's latency-robustness recipe
(world-model belief + physics DR + curriculum warm-start) transfers to a
second, genuinely different embodiment.

Originally scoped to JUST world model + latency first (physics DR OFF),
mirroring the pendulum arc's own order (world-model belief validated on
latency alone FIRST, physics DR added only afterward, since combining
both from scratch is this project's already-known "learn everything at
once" collapse mode). That validated: Stage 1+2 passed decisively, and
Stage 3 (no physics DR) cut the latency gap by more than half at 1M
steps, then closed it to statistical non-significance by 2M (reward
Welch p=0.122, crash-rate Fisher p=0.497 - see RESEARCH-GOAL.md).

**Physics DR (2026-08-02)**: now built (`rlsim/pybullet_physics_dr.py`,
`PyBulletPhysicsDRWrapper` - mass via `pybullet.changeDynamics`, thrust/
torque coefficient via direct attribute assignment, both re-randomized
in `reset()` since `HoverAviary.reset()` reloads the URDF from nominal
every episode; verified to actually perturb the simulated dynamics in
the expected direction, not just that the API calls succeed - see that
module's docstring). `--stage rl --physics-dr` turns it on for the
TRAINING env only (eval stays NO_OP, same convention as every other
eval/sweep in this project) and is meant to be combined with
`--continue-from` pointed at the 2M belief-fix-alone checkpoint
(`runs/ppo_hover_worldmodel_belief_1785679038/final_model.zip`) -
mirroring exactly how the pendulum arc combined physics DR with its own
belief fix (collapsed from scratch, worked warm-started).

Key difference from the pendulum port: `HoverAviary` episodes are NOT
fixed-length - `_computeTerminated`/`_computeTruncated` end an episode
early on instability (drone >1.5m off target, tilt >0.4 rad), unlike the
pendulum's always-exactly-400-steps episodes the original script assumed
throughout (`np.stack` over raw sequences would fail on this env's
ragged episode lengths). Sequences are zero-padded to the longest episode
actually observed in each collected batch (empirically up to 242, not
the naive EPISODE_LEN_SEC*ctrl_freq=240 figure - HoverAviary's own
truncation check allows 1-2 steps of slack, measured directly rather
than assumed) with an explicit `lengths` array, and both training and
evaluation apply a per-timestep mask so padded steps never contribute to
the loss/metrics - this also means an episode ending early (crashed) is
itself informative (a real dynamics discontinuity, not an artifact), not
something to hide by only training on full-length episodes.

Three stages implemented (same names as the pendulum script, for
consistency):

Stage 1 (--stage data): rolls out the already-trained latency-only PPO
checkpoint (`runs/ppo_hover_latency_1785605817/final_model.zip`,
stochastic sampling for broad state coverage) under real latency
conditions (ACTION_LATENCY_RANGE=(0,2), same as the diagnostic that
found the effect), fixed nominal physics (no sweep points here - there's
no physics-DR mechanism yet to characterize discrete corners of).

Stage 2 (--stage world-model): trains the same GRU world-model
architecture (encoder: obs_t, action_t -> GRU -> h_t; decoder: h_t ->
predicted normalized delta), teacher-forced, episode-level train/val
split, masked for padding. Reports validation MSE against a naive
"predict no change" baseline and per-obs-dim R^2, same standing
discipline as the pendulum version: a model that doesn't clearly beat
the naive baseline is a real, stopping-worthy negative result, not a
reason to build Stage 3 anyway.

Result (2026-08-02, 300 episodes, 30 epochs): decisive pass - 56.7%
aggregate MSE reduction vs. naive, EVERY one of 72 obs dims has positive
R^2 (min 0.207, median 0.582, max 0.899, zero dims below 0). Green light
for Stage 3.

Stage 3 (--stage rl): wraps the latency env with `WorldModelBeliefWrapper`
(ported from the pendulum version - appends the world model's own
causal, online GRU hidden state to the raw, FLATTENED observation; the
raw obs/action here are flattened from HoverAviary's own (1,72)/(1,4)
shapes to match Stage 1/2's preprocessing, so the augmented observation
is a flat (72+HIDDEN_SIZE,) vector rather than HoverAviary's native 2D
shape - fine for PPO's MlpPolicy, which flattens Box observations
internally regardless), then trains PPO from scratch under latency
(can't warm-start from the latency-only checkpoint - the observation
space itself is a different shape/dimensionality now). Same PPO
hyperparameters as `diag_quadcopter_hover_latency.py`, since that's the
one already confirmed to solve `HoverAviary`. Evaluates latency-OFF vs.
latency-ON on both reward (Welch's t-test) and crash rate (Fisher's
exact test, threshold 350 - same as the raw-latency diagnostic), at
n=100 episodes from the start (the raw-latency diagnostic's own n=30
first pass turned out underpowered, not null - no reason to repeat that
mistake here), compared directly against the raw latency-only baseline's
numbers (OFF=444.0/ON=368.1 reward, 10%/36% crash rate) to see whether
the belief fix closes the gap.

Run: ./scripts/run.sh python -m rlsim.diag_quadcopter_hover_worldmodel --stage data --smoke-test
     ./scripts/run.sh python -m rlsim.diag_quadcopter_hover_worldmodel --stage data
     ./scripts/run.sh python -m rlsim.diag_quadcopter_hover_worldmodel --stage world-model --data-path runs/<...>/rollout_data.npz
     ./scripts/run.sh python -m rlsim.diag_quadcopter_hover_worldmodel --stage rl --worldmodel-path runs/<...>/world_model.pt
"""

import argparse
import os
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from gym_pybullet_drones.envs.HoverAviary import HoverAviary  # noqa: E402
from rlsim.diag_quadcopter_hover_latency import ACTION_LATENCY_RANGE, NO_OP_RANGE, make_env  # noqa: E402
from rlsim.domain_randomization import DomainRandomizationWrapper  # noqa: E402
from rlsim.pybullet_physics_dr import PyBulletPhysicsDRWrapper  # noqa: E402

# Physics-DR ranges for the drone (rlsim/pybullet_physics_dr.py) - same
# spirit as every other track's MASS_RANGE/GEAR_RANGE (~0.8-1.2x
# mass, ~0.85-1.15x motor-strength), see that module's docstring for the
# behavioral verification these ranges were checked against.
MASS_RANGE = (0.8, 1.2)
THRUST_COEFF_RANGE = (0.85, 1.15)
# Narrower variant (2026-08-02): the full-width ranges above, warm-started
# from the belief-fix-alone checkpoint, regressed for two consecutive
# training extensions in a row (crash rate ON 2%->26%->30% - getting
# worse, not converging) rather than showing the "collapses initially,
# recovers with more budget" pattern this project has seen before for
# other mechanism combinations. Testing whether the perturbation magnitude
# itself is the problem (hover precision directly depends on knowing
# mass/thrust accurately, unlike the pendulum's balance task) with half
# the deviation from nominal on both axes, before concluding the
# combination doesn't work at all.
MASS_RANGE_NARROW = (0.9, 1.1)
THRUST_COEFF_RANGE_NARROW = (0.95, 1.05)
# Single-axis ablation (2026-08-23): every physics-DR attempt above
# randomized mass AND thrust-coefficient together, so it's never been
# possible to tell which axis is actually driving the elevated crash
# rate under latency (narrow-range plateaued at 21-24% vs. the 2%
# no-DR reference - see "Honest conclusion on the physics-DR
# combination sub-thread" in RESEARCH-GOAL.md). Pinning the other axis
# to a no-op (1.0, 1.0) range isolates each one - cheap (1M steps each,
# warm-started from the same 2M belief-fix checkpoint) and decides
# whether a bigger mechanism (e.g. an annealed DR-range curriculum) is
# even worth building, or whether one axis alone explains most of the
# gap. NO_OP_RANGE (imported below) is reused for the pinned axis.
PHYSICS_DR_AXIS_CHOICES = ("both", "mass", "thrust")

BASE_OBS_DIM = 72   # HoverAviary's own observation_space.shape, flattened
ACTION_DIM = 4      # its action_space.shape, flattened
HIDDEN_SIZE = 32    # GRU hidden state size - the belief-state dimensionality
CRASH_THRESHOLD = 350  # same threshold as diag_quadcopter_hover_latency.py's crash-rate check

DEFAULT_ROLLOUT_MODEL = "runs/ppo_hover_latency_1785605817/final_model.zip"


# ---------------------------------------------------------------------
# Stage 1: sequence data collection
# ---------------------------------------------------------------------

def _rollout_one_episode(env, rollout_model):
    """Returns RAGGED (un-padded) sequences - padding to a common length
    across the whole collected batch happens in collect_sequences, once
    the actual max length in this batch is known. Not hardcoded to a
    computed step budget: empirically, HoverAviary's own truncation
    check (`step_counter/PYB_FREQ > EPISODE_LEN_SEC`, checked BEFORE that
    step's counter increment) allows episodes to run 1-2 steps past the
    naive EPISODE_LEN_SEC*ctrl_freq=240 figure (242 observed directly) -
    safer to measure than to assume.
    """
    obs, info = env.reset()
    obs_ep, action_ep, next_obs_ep = [], [], []
    done = False
    while not done:
        action, _ = rollout_model.predict(obs, deterministic=False)
        base_obs = np.asarray(obs, dtype=np.float32).reshape(BASE_OBS_DIM)
        next_obs, reward, terminated, truncated, info = env.step(action)
        next_base_obs = np.asarray(next_obs, dtype=np.float32).reshape(BASE_OBS_DIM)

        obs_ep.append(base_obs)
        action_ep.append(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM))
        next_obs_ep.append(next_base_obs)

        obs = next_obs
        done = terminated or truncated

    return np.stack(obs_ep), np.stack(action_ep), np.stack(next_obs_ep)


def _pad_to(arr, target_len):
    pad = target_len - arr.shape[0]
    if pad <= 0:
        return arr
    return np.concatenate([arr, np.zeros((pad,) + arr.shape[1:], dtype=arr.dtype)])


def collect_sequences(rollout_model, n_episodes, seed_base=0, physics_dr=False, physics_dr_narrow=False):
    """Rolls out `rollout_model` stochastically under latency_only
    conditions. physics_dr=False (default) uses fixed nominal physics
    (NO_OP) - the original Stage 1 convention this project's world model
    was trained on. physics_dr=True (2026-08-23, for --stage
    check-transfer) instead uses `_make_base_env`'s own physics-DR
    stacking (below), the same mechanism Stage 3's RL training env uses -
    mirrors the pendulum arc's own "does an existing checkpoint still
    predict well under a different data distribution" check, which was
    never run for this embodiment before physics DR got combined with
    the belief fix directly (see RESEARCH-GOAL.md's single-axis-ablation
    section for why this gap mattered).
    Returns zero-padded (obs, action, next_obs) arrays (padded to the
    longest episode actually observed in this batch) plus a `lengths`
    array recording each episode's real (pre-padding) length.
    """
    raw_obs, raw_action, raw_next_obs, lengths = [], [], [], []
    for i in range(n_episodes):
        if physics_dr:
            env = _make_base_env(
                action_latency=True, physics_dr=True, physics_dr_narrow=physics_dr_narrow,
                seed=seed_base + i)
        else:
            env = make_env(action_latency=True, seed=seed_base + i)()
        obs_ep, action_ep, next_obs_ep = _rollout_one_episode(env, rollout_model)
        raw_obs.append(obs_ep)
        raw_action.append(action_ep)
        raw_next_obs.append(next_obs_ep)
        lengths.append(obs_ep.shape[0])
        env.close()

    max_len = max(lengths)
    obs_seqs = np.stack([_pad_to(a, max_len) for a in raw_obs]).astype(np.float32)
    action_seqs = np.stack([_pad_to(a, max_len) for a in raw_action]).astype(np.float32)
    next_obs_seqs = np.stack([_pad_to(a, max_len) for a in raw_next_obs]).astype(np.float32)
    return obs_seqs, action_seqs, next_obs_seqs, np.array(lengths, dtype=np.int64)


def run_stage_data(args):
    assert torch.cuda.is_available(), "GPU not available"
    n_episodes = 4 if args.smoke_test else args.n_episodes

    print(f"Loading rollout policy from {args.rollout_model} (stochastic sampling)...")
    rollout_model = PPO.load(args.rollout_model, device="cuda")

    mode = ("physics-DR " + ("narrow" if args.physics_dr_narrow else "wide") + " + latency"
             if args.physics_dr else "latency_only")
    print(f"Collecting {n_episodes} episodes under {mode} conditions...")
    t0 = time.time()
    obs_seqs, action_seqs, next_obs_seqs, lengths = collect_sequences(
        rollout_model, n_episodes, physics_dr=args.physics_dr, physics_dr_narrow=args.physics_dr_narrow)
    max_len = obs_seqs.shape[1]
    print(f"Collected {obs_seqs.shape[0]} episodes ({obs_seqs.shape}) in {time.time() - t0:.1f}s "
          f"(mean length {lengths.mean():.1f}/{max_len}, "
          f"{(lengths < max_len).sum()}/{len(lengths)} truncated early)")

    suffix = "_physicsdr" + ("_narrow" if args.physics_dr_narrow else "") if args.physics_dr else ""
    run_name = f"quadcopter_belief_worldmodel_stage1{suffix}_{int(time.time())}"
    out_dir = f"runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    data_path = f"{out_dir}/rollout_data.npz"
    np.savez(data_path, obs=obs_seqs, action=action_seqs, next_obs=next_obs_seqs, lengths=lengths)
    print(f"Saved to {data_path}")
    print(f"Done. Logs in {out_dir}/")


# ---------------------------------------------------------------------
# Stage 2: self-supervised world model
# ---------------------------------------------------------------------

class WorldModel(nn.Module):
    """Same architecture/rationale as the pendulum's WorldModel (per-
    dimension obs normalization, delta prediction + separate delta
    normalization - see diag_rotary_pendulum_worldmodel.py's docstring
    for why both were necessary there). Padding-agnostic by construction:
    the GRU/decoder don't know about padding at all - masking happens
    entirely in the training/eval loss computation below, since zero-
    padded steps after an episode ends don't affect the GRU's hidden
    state at earlier, real timesteps (causal, processed in order).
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
        obs_norm = self.normalize_obs(obs_seq)
        x = torch.cat([obs_norm, action_seq], dim=-1)
        h_seq, h_n = self.gru(x, h0)
        pred_delta_norm = self.decoder(h_seq)
        return pred_delta_norm, h_seq, h_n

    def predict_next_obs(self, obs_seq, action_seq, h0=None):
        pred_delta_norm, h_seq, h_n = self.forward(obs_seq, action_seq, h0)
        pred_delta = self.unnormalize_delta(pred_delta_norm)
        return obs_seq + pred_delta, h_seq, h_n


def _length_mask(lengths, max_len):
    """(len(lengths), max_len, 1) float mask, 1 for real steps, 0 for padding."""
    steps = np.arange(max_len)[None, :]
    mask = (steps < lengths[:, None]).astype(np.float32)
    return torch.from_numpy(mask).unsqueeze(-1)


def _valid_entries(arr, lengths):
    """Flattens (N, max_len, D) -> (total_real_steps, D), dropping padding."""
    return np.concatenate([arr[i, :lengths[i]] for i in range(len(lengths))], axis=0)


def train_world_model(obs_seqs, action_seqs, next_obs_seqs, lengths, n_epochs, val_frac=0.2, seed=0):
    """Episode-level train/val split, masked for padding throughout."""
    rng = np.random.default_rng(seed)
    n_episodes = obs_seqs.shape[0]
    perm = rng.permutation(n_episodes)
    n_val = max(1, int(n_episodes * val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    obs_t = torch.from_numpy(obs_seqs)
    action_t = torch.from_numpy(action_seqs)
    next_obs_t = torch.from_numpy(next_obs_seqs)

    # Normalization stats from TRAIN episodes' REAL (non-padded) steps only.
    train_obs_flat = _valid_entries(obs_seqs[train_idx], lengths[train_idx])
    obs_mean = train_obs_flat.mean(axis=0)
    obs_std = train_obs_flat.std(axis=0)
    train_delta_flat = _valid_entries(
        next_obs_seqs[train_idx] - obs_seqs[train_idx], lengths[train_idx])
    delta_mean = train_delta_flat.mean(axis=0)
    delta_std = train_delta_flat.std(axis=0)

    model = WorldModel()
    model.set_normalization(obs_mean, obs_std, delta_mean, delta_std)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    obs_dim = obs_seqs.shape[-1]
    batch_size = min(32, len(train_idx))
    for epoch in range(n_epochs):
        perm_e = np.random.permutation(train_idx)
        epoch_loss, n_batches = 0.0, 0
        for start in range(0, len(perm_e), batch_size):
            idx = perm_e[start:start + batch_size]
            mask = _length_mask(lengths[idx], obs_seqs.shape[1])
            opt.zero_grad()
            pred_delta_norm, _, _ = model(obs_t[idx], action_t[idx])
            target_delta_norm = model.normalize_delta(next_obs_t[idx] - obs_t[idx])
            sq_err = (pred_delta_norm - target_delta_norm) ** 2 * mask
            loss = sq_err.sum() / (mask.sum() * obs_dim)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        if epoch == 0 or epoch == n_epochs - 1 or (epoch + 1) % max(1, n_epochs // 5) == 0:
            print(f"  epoch {epoch + 1}/{n_epochs}: normalized train MSE = {epoch_loss / n_batches:.4f}")

    mse_model, mse_naive, r2_dim = evaluate_world_model(
        model, obs_seqs[val_idx], action_seqs[val_idx], next_obs_seqs[val_idx], lengths[val_idx])
    return model, mse_model, mse_naive, r2_dim


def evaluate_world_model(model, obs_seqs, action_seqs, next_obs_seqs, lengths):
    """No training - pure evaluation against the naive 'predict no
    change' baseline, masked so padded steps never contribute.
    """
    model.eval()
    obs_t = torch.from_numpy(obs_seqs)
    action_t = torch.from_numpy(action_seqs)
    next_obs_t = torch.from_numpy(next_obs_seqs)
    mask = _length_mask(lengths, obs_seqs.shape[1])
    with torch.no_grad():
        pred, _, _ = model.predict_next_obs(obs_t, action_t)
        pred = pred.numpy()
    true = next_obs_t.numpy()
    naive = obs_t.numpy()  # "predict no change"
    mask_np = mask.numpy()

    n_valid = mask_np.sum()
    mse_model_dim = ((pred - true) ** 2 * mask_np).sum(axis=(0, 1)) / n_valid
    mse_naive_dim = ((naive - true) ** 2 * mask_np).sum(axis=(0, 1)) / n_valid
    r2_dim = 1.0 - mse_model_dim / mse_naive_dim

    return float(mse_model_dim.mean()), float(mse_naive_dim.mean()), r2_dim


def run_stage_world_model(args):
    assert args.data_path, "--data-path is required for --stage world-model"
    n_epochs = 2 if args.smoke_test else args.n_epochs

    print(f"Loading rollout data from {args.data_path}...")
    d = np.load(args.data_path)
    obs_seqs, action_seqs, next_obs_seqs, lengths = d["obs"], d["action"], d["next_obs"], d["lengths"]
    print(f"Loaded {obs_seqs.shape[0]} episodes, max {obs_seqs.shape[1]} steps "
          f"(mean real length {lengths.mean():.1f})")

    print(f"Training world model ({n_epochs} epochs)...")
    model, mse_model, mse_naive, r2_dim = train_world_model(
        obs_seqs, action_seqs, next_obs_seqs, lengths, n_epochs)

    print(f"Val MSE (model): {mse_model:.6f}   Val MSE (naive 'no change'): {mse_naive:.6f}")
    print(f"Aggregate reduction vs. naive: {100 * (1 - mse_model / mse_naive):.1f}%")
    print(f"Per-obs-dim R^2 vs. naive baseline: min={r2_dim.min():.3f} "
          f"median={np.median(r2_dim):.3f} max={r2_dim.max():.3f} "
          f"(n_dims_R2_below_0={int((r2_dim < 0).sum())}/{len(r2_dim)})")

    run_name = f"quadcopter_belief_worldmodel_stage2_{int(time.time())}"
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
# Stage 3: RL with the world-model belief wrapper
# ---------------------------------------------------------------------

class WorldModelBeliefWrapper(gym.Wrapper):
    """Ported from diag_rotary_pendulum_worldmodel.py - appends the world
    model's own causal, online GRU hidden state (the FULL HIDDEN_SIZE-dim
    vector) to the raw observation. Same feature/update convention: at
    step t, the hidden state is updated using (obs_t, action_t) BEFORE
    stepping the env, so the state exposed alongside obs_{t+1} was
    computed on the same basis Stage 2 trained on.

    Unlike the pendulum version, the underlying env's obs/action are 2D
    ((1, 72) / (1, 4), HoverAviary's own shape) - flattened to 1D here to
    match Stage 1/2's preprocessing exactly, so the augmented observation
    is a flat (72+hidden_size,) vector. The action passed to `env.step`
    stays in its original (1, 4) shape (only the GRU's own input is
    flattened) - the wrapper doesn't change action_space at all.
    """

    def __init__(self, env, world_model, hidden_size, obs_dim, action_dim, expose_physics_params=False):
        super().__init__(env)
        self.world_model = world_model
        self.world_model.eval()
        self.hidden_size = hidden_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.expose_physics_params = expose_physics_params
        obs_low = np.concatenate([
            env.observation_space.low.flatten(), np.full(hidden_size, -np.inf, dtype=np.float32)])
        obs_high = np.concatenate([
            env.observation_space.high.flatten(), np.full(hidden_size, np.inf, dtype=np.float32)])
        if expose_physics_params:
            # Oracle ablation (2026-08-02) - see RESEARCH-GOAL.md's "does
            # the policy need to know the true physics params" section.
            # Bounds generous relative to any range actually used (0.8-1.2
            # at widest); NOT realistic for sim-to-real, an oracle probe
            # only, same status as the pendulum's expose_latency_value.
            obs_low = np.concatenate([obs_low, [0.0, 0.0]])
            obs_high = np.concatenate([obs_high, [2.0, 2.0]])
        self.observation_space = gym.spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        self._h = None
        self._last_obs = None
        self._physics_params = None

    def _gru_step(self, obs_t, action_t):
        obs_tensor = torch.from_numpy(obs_t.astype(np.float32)).view(1, 1, -1)
        action_tensor = torch.from_numpy(action_t.astype(np.float32)).view(1, 1, -1)
        with torch.no_grad():
            obs_norm = self.world_model.normalize_obs(obs_tensor)
            x = torch.cat([obs_norm, action_tensor], dim=-1)
            _, h_n = self.world_model.gru(x, self._h)
        self._h = h_n
        return h_n.squeeze(0).squeeze(0).numpy()

    def _augment(self, obs, h_np):
        parts = [obs, h_np]
        if self.expose_physics_params:
            parts.append(np.array(
                [self._physics_params["mass_scale"], self._physics_params["thrust_coeff_scale"]],
                dtype=np.float32))
        return np.concatenate(parts).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._h = torch.zeros(1, 1, self.hidden_size)
        self._last_obs = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        h_np = self._h.squeeze(0).squeeze(0).numpy()
        if self.expose_physics_params:
            # physics_dr_params is only ever set in reset()'s info by
            # PyBulletPhysicsDRWrapper (physics is fixed for the whole
            # episode) - cached here and reused for every step() this
            # episode, since step()'s own info never carries it.
            self._physics_params = info.get(
                "physics_dr_params", {"mass_scale": 1.0, "thrust_coeff_scale": 1.0})
        return self._augment(self._last_obs, h_np), info

    def step(self, action):
        action_arr = np.asarray(action, dtype=np.float32).reshape(self.action_dim)
        h_np = self._gru_step(self._last_obs, action_arr)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_obs = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        return self._augment(self._last_obs, h_np), reward, terminated, truncated, info


def _load_world_model(worldmodel_path):
    ckpt = torch.load(worldmodel_path, map_location="cpu")
    model = WorldModel(ckpt["obs_dim"], ckpt["action_dim"], ckpt["hidden_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def run_stage_check_transfer(args):
    """No training. Loads the EXISTING (nominal-physics-trained) world
    model and evaluates it (its own baked-in normalization, never
    recomputed) on a NEW dataset - typically one collected under
    physics DR - to check whether its predictions still hold up before
    trusting the GRU belief state it feeds the policy is still
    informative once physics DR is on. Ported from the pendulum arc's
    own --stage check-transfer (that arc ran this BEFORE combining
    physics DR with the belief fix and found the existing model
    transferred cleanly, 60.8% aggregate MSE reduction - this exact
    check was never run for the quadcopter before physics DR got
    combined directly, a real gap the 2026-08-23 single-axis ablation
    surfaced). Same metric definition as Stage 2's own validation
    (evaluate_world_model), so results are directly comparable to the
    original training-time report baked into the checkpoint.
    """
    assert args.worldmodel_path, "--worldmodel-path is required for --stage check-transfer"
    assert args.data_path, "--data-path is required for --stage check-transfer"

    print(f"Loading world model from {args.worldmodel_path}...")
    model, ckpt = _load_world_model(args.worldmodel_path)
    print(f"Loading data from {args.data_path}...")
    d = np.load(args.data_path)
    obs_seqs, action_seqs, next_obs_seqs, lengths = d["obs"], d["action"], d["next_obs"], d["lengths"]
    print(f"Loaded {obs_seqs.shape[0]} episodes, max {obs_seqs.shape[1]} steps "
          f"(mean real length {lengths.mean():.1f})")

    mse_model, mse_naive, r2_dim = evaluate_world_model(model, obs_seqs, action_seqs, next_obs_seqs, lengths)
    print(f"MSE (model): {mse_model:.6f}   MSE (naive 'no change'): {mse_naive:.6f}")
    print(f"Aggregate reduction vs. naive: {100 * (1 - mse_model / mse_naive):.1f}%")
    print(f"Per-obs-dim R^2 vs. naive baseline: min={r2_dim.min():.3f} "
          f"median={np.median(r2_dim):.3f} max={r2_dim.max():.3f} "
          f"n_below_zero={(r2_dim < 0).sum()}/{len(r2_dim)}")
    print(f"(Original training-time val R^2, for comparison: min={min(ckpt['val_r2_per_dim']):.3f} "
          f"median={np.median(ckpt['val_r2_per_dim']):.3f} max={max(ckpt['val_r2_per_dim']):.3f})")


def _make_base_env(action_latency, physics_dr, physics_dr_narrow=False, physics_dr_axis="both", seed=None):
    """Same latency/obs-noise stack as diag_quadcopter_hover_latency.py's
    make_env, with PyBulletPhysicsDRWrapper optionally spliced in between
    the raw env and the latency wrapper - can't reuse make_env directly
    since it doesn't expose that hook.

    physics_dr_axis pins the OTHER axis to a no-op (1.0, 1.0) range so
    only mass or only thrust-coefficient varies - see
    PHYSICS_DR_AXIS_CHOICES above for why.
    """
    env = HoverAviary()
    if physics_dr:
        mass_range = MASS_RANGE_NARROW if physics_dr_narrow else MASS_RANGE
        thrust_range = THRUST_COEFF_RANGE_NARROW if physics_dr_narrow else THRUST_COEFF_RANGE
        if physics_dr_axis == "mass":
            thrust_range = NO_OP_RANGE
        elif physics_dr_axis == "thrust":
            mass_range = NO_OP_RANGE
        env = PyBulletPhysicsDRWrapper(env, mass_range=mass_range, thrust_coeff_range=thrust_range, seed=seed)
    return DomainRandomizationWrapper(
        env,
        mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
        friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
        obs_noise_std=0.0,
        action_latency_range=ACTION_LATENCY_RANGE if action_latency else None,
        seed=seed,
    )


def make_worldmodel_env(worldmodel_path, seed=None, for_eval=False, physics_dr=False, physics_dr_narrow=False,
                         physics_dr_axis="both", physics_dr_oracle=False):
    """physics_dr only affects the TRAINING env (for_eval=False) - the
    eval env stays at NO_OP physics regardless, same convention as the
    pendulum's own make_worldmodel_env (measuring whether training under
    randomized physics produces a policy that generalizes to the nominal
    case, not evaluating under randomized physics itself). physics_dr_
    oracle (observation-space-shape flag, applies to both train and eval
    so they stay compatible) exposes the true mass/thrust-coefficient
    scale to the policy - see WorldModelBeliefWrapper's docstring; at
    eval (physics DR off), this is always the neutral (1.0, 1.0) value.
    """
    def _make():
        model, ckpt = _load_world_model(worldmodel_path)
        use_dr = physics_dr and not for_eval
        env = _make_base_env(
            action_latency=not for_eval, physics_dr=use_dr, physics_dr_narrow=physics_dr_narrow,
            physics_dr_axis=physics_dr_axis, seed=seed)
        return WorldModelBeliefWrapper(env, model, ckpt["hidden_size"], ckpt["obs_dim"], ckpt["action_dim"],
                                        expose_physics_params=physics_dr_oracle)
    return _make


def train_rl(worldmodel_path, target_timesteps, n_envs, n_steps, smoke_test, continue_from=None,
             physics_dr=False, physics_dr_narrow=False, physics_dr_axis="both", physics_dr_oracle=False, seed=0):
    axis_suffix = "_massonly" if physics_dr_axis == "mass" else "_thrustonly" if physics_dr_axis == "thrust" else ""
    suffix = "_physicsdr" + ("_narrow" if physics_dr_narrow else "") + axis_suffix \
        + ("_oracle" if physics_dr_oracle else "") \
        if physics_dr else ""
    seed_suffix = f"_seed{seed}" if seed != 0 else ""
    run_name = f"ppo_hover_worldmodel_belief{suffix}{seed_suffix}_{int(time.time())}"
    print(f"=== Training quadcopter-hover world-model-belief RL{' + physics DR' if physics_dr else ''}"
          f"{' (narrow range)' if physics_dr and physics_dr_narrow else ''}"
          f"{' (axis=' + physics_dr_axis + ')' if physics_dr and physics_dr_axis != 'both' else ''}"
          f"{' (oracle physics params)' if physics_dr and physics_dr_oracle else ''}"
          f"{' (seed=' + str(seed) + ')' if seed != 0 else ''} "
          f"-> {run_name} {'(continuing from ' + continue_from + ')' if continue_from else ''} ===", flush=True)

    # seed offsets train/eval env seeds too (not just the PPO constructor's
    # seed=) so a reseed run doesn't collect data along the exact same
    # env-reset trajectory as seed 0 - same convention as this project's
    # other seed-reproducibility checks (e.g. the pendulum recurrent-policy
    # one), which vary env seeding alongside the algorithm's own seed.
    train_env = make_vec_env(
        make_worldmodel_env(worldmodel_path, seed=seed, for_eval=False, physics_dr=physics_dr,
                             physics_dr_narrow=physics_dr_narrow, physics_dr_axis=physics_dr_axis,
                             physics_dr_oracle=physics_dr_oracle),
        n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(
        make_worldmodel_env(worldmodel_path, seed=1000 + seed, for_eval=True, physics_dr_oracle=physics_dr_oracle),
        n_envs=1)

    if continue_from:
        model = PPO.load(continue_from, env=train_env, device="cuda")
        print(f"Resumed at num_timesteps={model.num_timesteps}", flush=True)
    else:
        model = PPO(
            "MlpPolicy", train_env, device="cuda", seed=seed, verbose=1,
            tensorboard_log="runs/",
            n_steps=n_steps if not smoke_test else 128,
            batch_size=64,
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


def eval_worldmodel_latency_off_on(model_path, worldmodel_path, n_episodes, physics_dr_oracle=False):
    model = PPO.load(model_path, device="cpu")
    results = {}
    for label, for_eval in [("off", True), ("on", False)]:
        env = make_worldmodel_env(worldmodel_path, seed=2000, for_eval=for_eval,
                                   physics_dr_oracle=physics_dr_oracle)()
        rewards, ep_lens = [], []
        for ep in range(n_episodes):
            obs, info = env.reset()
            done = False
            ep_reward, n_steps = 0.0, 0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                n_steps += 1
                done = terminated or truncated
            rewards.append(ep_reward)
            ep_lens.append(n_steps)
        env.close()
        results[label] = {
            "reward_mean": float(np.mean(rewards)), "reward_std": float(np.std(rewards)),
            "rewards": rewards,
            "ep_len_mean": float(np.mean(ep_lens)),
            "crash_rate": float(np.mean([r < CRASH_THRESHOLD for r in rewards])),
            "n_crashed": int(sum(r < CRASH_THRESHOLD for r in rewards)),
        }

    t, p = stats.ttest_ind(results["off"]["rewards"], results["on"]["rewards"], equal_var=False)
    results["welch_t"] = float(t)
    results["welch_p"] = float(p)
    _, fisher_p = stats.fisher_exact([
        [results["off"]["n_crashed"], n_episodes - results["off"]["n_crashed"]],
        [results["on"]["n_crashed"], n_episodes - results["on"]["n_crashed"]],
    ])
    results["fisher_p"] = float(fisher_p)
    return results


def run_stage_rl(args):
    assert args.worldmodel_path, "--worldmodel-path is required for --stage rl"
    assert torch.cuda.is_available(), "GPU not available"

    run_name, model_path = train_rl(
        args.worldmodel_path, args.target_timesteps, args.n_envs, args.n_steps, args.smoke_test,
        continue_from=args.continue_from, physics_dr=args.physics_dr, physics_dr_narrow=args.physics_dr_narrow,
        physics_dr_axis=args.physics_dr_axis, physics_dr_oracle=args.physics_dr_oracle, seed=args.seed)

    n_eval_episodes = 2 if args.smoke_test else args.n_eval_episodes
    print(f"Evaluating latency-OFF vs latency-ON with belief wrapper ({n_eval_episodes} episodes each)...",
          flush=True)
    r = eval_worldmodel_latency_off_on(model_path, args.worldmodel_path, n_episodes=n_eval_episodes,
                                        physics_dr_oracle=args.physics_dr_oracle)

    record = {
        "run_name": run_name, "model_path": model_path, "worldmodel_path": args.worldmodel_path,
        "physics_dr": args.physics_dr, "physics_dr_narrow": args.physics_dr_narrow,
        "physics_dr_axis": args.physics_dr_axis, "physics_dr_oracle": args.physics_dr_oracle,
        "reward_off": r["off"]["reward_mean"], "reward_on": r["on"]["reward_mean"],
        "crash_rate_off": r["off"]["crash_rate"], "crash_rate_on": r["on"]["crash_rate"],
        "welch_t": r["welch_t"], "welch_p": r["welch_p"], "fisher_p": r["fisher_p"],
        # Reference points: the raw latency-only baseline (no belief fix at all) and the
        # belief-fix-alone 2M checkpoint (no physics DR) this run's --continue-from warm-starts from.
        "baseline_raw_latency_reward_off": 444.0, "baseline_raw_latency_reward_on": 368.1,
        "baseline_raw_latency_crash_off": 0.10, "baseline_raw_latency_crash_on": 0.36,
        "baseline_belief_fix_2M_reward_off": 473.1, "baseline_belief_fix_2M_reward_on": 463.9,
        "baseline_belief_fix_2M_crash_off": 0.0, "baseline_belief_fix_2M_crash_on": 0.02,
    }
    print(f"  belief-fix{'+physicsDR' if args.physics_dr else ''} reward OFF={record['reward_off']:.1f} "
          f"ON={record['reward_on']:.1f}  Welch p={record['welch_p']:.2e}", flush=True)
    print(f"  belief-fix{'+physicsDR' if args.physics_dr else ''} crash rate OFF={record['crash_rate_off']:.2f} "
          f"ON={record['crash_rate_on']:.2f}  Fisher p={record['fisher_p']:.2e}", flush=True)
    print(f"  (raw latency-only baseline: reward OFF=444.0 ON=368.1, crash OFF=0.10 ON=0.36; "
          f"belief-fix-alone 2M: reward OFF=473.1 ON=463.9, crash OFF=0.0 ON=0.02)", flush=True)

    import json
    with open(args.output, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Done. Results in {args.output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["data", "world-model", "rl", "check-transfer"], required=True)
    parser.add_argument("--smoke-test", action="store_true")
    # Stage 1 args
    parser.add_argument("--rollout-model", type=str, default=DEFAULT_ROLLOUT_MODEL)
    parser.add_argument("--n-episodes", type=int, default=300)
    # Stage 2 args
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--n-epochs", type=int, default=30)
    # Stage 3 args
    parser.add_argument("--worldmodel-path", type=str, default=None)
    parser.add_argument("--physics-dr", action="store_true",
        help="Turn on mass/thrust-coefficient domain randomization "
             "(rlsim/pybullet_physics_dr.py) alongside the existing "
             "action latency, on the TRAINING env only (eval stays "
             "NO_OP physics, same convention as the pendulum arc).")
    parser.add_argument("--physics-dr-narrow", action="store_true",
        help="Use MASS_RANGE_NARROW/THRUST_COEFF_RANGE_NARROW (half the "
             "deviation from nominal) instead of the default wider "
             "ranges - only has an effect combined with --physics-dr. "
             "Added after the full-width ranges regressed for two "
             "consecutive training extensions (crash rate ON went from "
             "2%% to 26%% to 30%%) rather than recovering.")
    parser.add_argument("--physics-dr-axis", choices=PHYSICS_DR_AXIS_CHOICES, default="both",
        help="Which physics-DR axis to randomize - 'mass' or 'thrust' pins "
             "the other axis to a no-op (1.0, 1.0) range, isolating which "
             "one drives the elevated crash rate under latency (2026-08-23 "
             "single-axis ablation, see PHYSICS_DR_AXIS_CHOICES above). "
             "Only has an effect combined with --physics-dr.")
    parser.add_argument("--physics-dr-oracle", action="store_true",
        help="Expose the TRUE per-episode mass_scale/thrust_coeff_scale "
             "to the policy as an oracle observation - only has an "
             "effect combined with --physics-dr. Not realistic for "
             "sim-to-real; an ablation to test whether the missing "
             "ingredient for combining physics DR with the belief fix "
             "is physics-parameter inference specifically, mirroring "
             "the pendulum arc's own expose_latency_value ablation.")
    parser.add_argument("--target-timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--n-eval-episodes", type=int, default=100)
    parser.add_argument("--continue-from", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0,
        help="Stage rl only: PPO + train/eval-env seed. Default 0 matches "
             "every existing checkpoint in this arc exactly (verified: "
             "passing --seed 0 explicitly reproduces the seed-0 behavior "
             "that used to be hardcoded). Non-zero values are for "
             "reproducibility checks (2026-08-04/05) - see "
             "RESEARCH-GOAL.md's oracle-baseline-first section.")
    parser.add_argument("--output", type=str, default="runs/quadcopter_hover_worldmodel_results.json")
    args = parser.parse_args()

    if args.stage == "data":
        run_stage_data(args)
    elif args.stage == "world-model":
        run_stage_world_model(args)
    elif args.stage == "check-transfer":
        run_stage_check_transfer(args)
    else:
        run_stage_rl(args)


if __name__ == "__main__":
    main()
