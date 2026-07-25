# Hard CBF Safety Filters vs. Soft Barrier-Reward Shaping: A Joint-Jitter Reward-Hacking Case Study

**Status: draft skeleton, in progress (2026-07-25).** Not publication-formatted.
Sections marked `[TODO]` need more data before they can be written honestly;
everything else reflects real, committed, verified results as of this draft.

---

## Abstract

`[TODO - write last, once scope is finalized]`

Working draft of the core claim: soft barrier-function reward shaping for
joint-limit avoidance (Nilaksh et al., ICRA 2024) can be exploited by an RL
policy via high-frequency joint oscillation ("jitter") that farms the
shaping term's Bdot component without producing task-relevant motion. We
show, on Ant-v5, that replacing the soft reward term with a hard,
closed-form discrete-time CBF safety filter (adapting the technique from
CBF-RL, Yang et al. 2025) eliminates this specific failure mode (jitter
reduced from 5.46 to 1.64-1.70, p<0.01, n=4 seeds/condition), at the cost
of task performance unless the same reward term is layered back on top of
the filter (reward recovers significantly, p=0.0022, without reintroducing
jitter, p=0.88 vs. filter-only) - evidence that the filter and the reward
term address two distinct problems (safety-suppression vs. task guidance)
that both need to be present together. `[TODO: update numbers/seed count
once additional seeds and second task are decided/run]`

---

## 1. Introduction

- Barrier-function reward shaping (Nilaksh et al., ICRA 2024,
  arXiv:2403.01410) is a soft-constraint technique for accelerating RL
  training while respecting safety-relevant limits (joint limits,
  actuation effort). Reported strong headline results (1.4-2.8x faster
  convergence, 50-60% lower actuation effort) on CartPole, Ant, Humanoid,
  and Unitree Go1.
- Reimplementing this technique independently (it's IsaacGym-locked
  upstream; not reproducible on non-NVIDIA hardware) and applying it to
  Ant-v5 surfaced a failure mode not discussed in the original paper: the
  policy learns to oscillate joints at high frequency near mid-range,
  which repeatedly satisfies the barrier's `Bdot >= 0` condition (moving
  "away from" whichever limit is nearer, cheaply, without net
  displacement) instead of producing real locomotion. Reward improves
  during training; the policy doesn't actually walk.
- This is a soft-constraint failure mode in the general sense already
  known in the safe-RL literature (reward shaping can be gamed when the
  shaping signal is separable from genuine task success), but this
  specific mechanism (Bdot-jitter exploitation) does not appear to be
  documented anywhere - checked via a targeted literature search
  (2026-07-25) that found general discussion of reward-shaping
  instability but nothing describing this pattern.
- CBF-RL (Yang, Werner, de Sa, Ames; arXiv:2510.14959, Oct 2025) proposes
  exactly the alternative this failure mode calls for: internalizing
  safety via a **hard**, closed-form discrete-time safety filter applied
  during training rollouts, rather than a soft reward penalty - designed
  specifically to avoid the failure modes naive reward shaping has. Their
  own evaluation is on 2D point-robot obstacle avoidance and (qualitative
  only) Unitree G1 stair-climbing - not joint-limit barriers, and not
  legged locomotion with quantitative metrics.
- **This work**: adapts CBF-RL's hard-filter technique to the *same*
  joint-limit barrier used in the original soft-shaping reimplementation,
  and asks directly: does the hard filter eliminate the joint-jitter
  reward-hacking, under matched training conditions?

## 2. Related Work

- **Barrier-function reward shaping** (Nilaksh et al., ICRA 2024): the
  soft-shaping technique under test. Notably, their own experiments never
  covered Ant/Humanoid for the `use_bf` (barrier-function) reward path -
  only Anymal and a robot arm. This work is already outside their tested
  regime, which is relevant context for interpreting why none of our
  three barrier-mechanism conditions beat the unshaped Ant-v5 baseline on
  raw task reward.
- **CBF-RL** (Yang et al., arXiv:2510.14959, 2025): the hard-filter
  technique adapted here. Key differences from their setup, all confirmed
  by direct inspection of the paper (not assumed):
  - Their barrier functions are obstacle/collision-avoidance (Euclidean
    distance to obstacles/walls) and a stair-edge hyperplane - never a
    joint-limit-style barrier. We apply the same closed-form
    projection *technique* to a joint-position barrier instead.
  - Their reduced-order-model input `v` is a hand-designed, robot-specific
    "control interface" (planar velocity + swing-foot kinematics for
    G1). No such interface exists off-the-shelf for a torque-actuated
    quadruped's joint-limit constraint; this work instead measures the
    real local action-to-acceleration sensitivity via `mujoco.mj_forward`
    (a genuine one-step dynamics lookahead) rather than assuming an
    idealized control-affine model.
  - Their own navigation ablation (Table I) reports **success rate** as
    the primary metric (Dual/full-CBF: 99.0%, Filter Only: 98.8%, Reward
    Only: 91.9%, Nominal: 51.4%, all without domain randomization) - not
    directly comparable to this work's task-reward/joint-jitter metrics,
    since the task (2D navigation vs. Ant-v5 locomotion) and barrier type
    differ. **We do not claim a numeric comparison to their table** - the
    honest position is that this work tests a different barrier type
    (joint limits, not obstacles) on a different task (legged locomotion,
    not point navigation), extending the same underlying technique.
  - Checked directly: **CBF-RL's own paper reports no cross-seed
    variance, confidence intervals, or standard deviations** for any of
    its results, and its G1 humanoid section is qualitative only (stair
    heights cleared, no success rates or failure statistics). This work's
    n=4-seed statistics with Welch's t-tests fill a gap neither source
    paper addresses.
- **Sim-to-real / reward hacking generally**: `[TODO - broader lit review
  of reward-shaping exploitation if this goes further toward publication;
  today's search was targeted at the specific jitter pattern, not a full
  survey]`

## 3. Method

### 3.1 Environment and barrier definition

Ant-v5 (gymnasium/MuJoCo), 8 actuated hip/knee joints, each with a
position limit `[l, h]`. Barrier function (shared by both soft and hard
variants - `rlsim/barrier_shaping.py`'s `barrier_terms()`):

```
B(pos)    = 1 - exp(beta*(pos - h)) - exp(beta*(l - pos))
Bdot(pos,vel) = vel * dB/dq
```

with `A=0.1269, beta=11.0` (upstream's values for Anymal/Arm, reused here
unchanged).

### 3.2 Four conditions

1. **baseline**: vanilla Ant-v5 reward, no barrier mechanism.
2. **soft_bf**: `BarrierShapingWrapper` - `reward += A*(B + Bdot)`
   (Milestone 6's original reimplementation).
3. **hard_filter_only**: `HardBarrierFilterWrapper`
   (`rlsim/hard_barrier_filter.py`) - projects the policy's action onto
   the CBF-safe halfspace in closed form each step (adapting CBF-RL's
   Eq. 20-21), no reward modification.
4. **hard_filter_reward**: hard filter + the same soft reward term
   together (CBF-RL's own "dual"/cbf condition).

### 3.3 Hard filter derivation

`[Already documented in rlsim/hard_barrier_filter.py's module docstring -
TODO: pull into a clean subsection here with the actual equations
formatted properly once the write-up is closer to final.]`

Key adaptation: CBF-RL's closed-form filter assumes a control-affine
reduced-order velocity input `v` with a hand-designed lift to full-order
commands. Ant-v5 has no such interface (it's directly torque-actuated);
this work substitutes a measured local sensitivity
(`d(qacc)/d(ctrl)` via finite-difference through `mujoco.mj_forward`,
a genuine read-only one-step dynamics evaluation) for the assumed
control-affine structure, then solves the same boundary-projection
algebra in action space.

### 3.4 Training and evaluation

PPO (stable-baselines3), 1M timesteps, `n_steps=1024, batch_size=256,
n_epochs=10, lr=3e-4, gamma=0.99`, 4 parallel envs (SubprocVecEnv). 4
seeds per condition (0-3). Evaluation: 20 deterministic episodes on plain
(unshaped) Ant-v5 - same metric across all 4 conditions. Two metrics
reported: task reward (real, unshaped), and `joint_vel_jitter_std` (std
of all 8 actuated joints' qvel across an episode, averaged over episodes)
- the quantitative proxy for the jitter-hacking behavior.

Exact reproduction commands and the committed raw results:
`results/ant_barrier_ablation_results.json`; see RESEARCH-GOAL.md's
"Phase 2" section for the full command lines.

## 4. Results

`[Numbers current as of 4 seeds/condition, 2026-07-25 - will update if
more seeds/tasks are added]`

| variant | reward (mean±std, n=4) | jitter (mean±std, n=4) |
|---|---|---|
| baseline | 1714.2 ± 150.2 | 2.659 ± 0.174 |
| soft_bf | -142.1 ± 587.1 | 5.459 ± 1.100 |
| hard_filter_only | -697.4 ± 186.5 | 1.643 ± 0.501 |
| hard_filter_reward | 620.8 ± 330.1 | 1.696 ± 0.308 |

Welch's t-tests (unequal variance, n=4/condition):

| comparison | metric | t | p |
|---|---|---|---|
| soft_bf vs. baseline | jitter | 4.36 | 0.020 |
| soft_bf vs. hard_filter_only | jitter | 5.47 | 0.0047 |
| soft_bf vs. hard_filter_reward | jitter | 5.71 | 0.0071 |
| hard_filter_only vs. hard_filter_reward | jitter | -0.16 | 0.88 |
| soft_bf vs. baseline | reward | -5.31 | 0.0095 |
| hard_filter_only vs. baseline | reward | -17.44 | <0.0001 |
| hard_filter_reward vs. baseline | reward | -5.22 | 0.0056 |
| soft_bf vs. hard_filter_reward | reward | -1.96 | 0.11 |
| hard_filter_only vs. hard_filter_reward | reward | -6.02 | 0.0022 |

**A real, reported irregularity, not smoothed over**: soft_bf's per-seed
results are bimodal - seeds 0-2 show the expected jitter-hacking pattern
(jitter 5.4-6.9, reward -730 to -212), seed 3 does not (jitter 3.83,
reward +824). This single seed is the reason soft_bf's reward isn't
statistically distinguishable from hard_filter_reward's despite a large
mean gap - the honest read is that soft-shaping's failure mode is
seed-dependent, not deterministic, which is itself a finding worth keeping
in the write-up rather than a nuisance to average away.

## 5. Discussion: why, not just that

The hard filter alone suppresses jitter *below even the unshaped
baseline's natural level* (1.64 vs. 2.66) while producing the worst task
reward of all four conditions - it isn't surgically removing only the
exploitable oscillation, it's suppressing more motion than an
unconstrained policy naturally uses, including motion needed for
effective locomotion. Adding the soft reward term back
(`hard_filter_reward`) doesn't change the jitter level at all
(statistically identical to filter-only, p=0.88) but does recover a large
share of task reward (p=0.0022) - consistent with the reward term's role
being to redirect the policy toward *useful* motion within the filter's
narrower, jitter-free action set, rather than to fight the filter's
suppression of jitter. The two mechanisms address different problems
(safety/jitter suppression vs. task guidance) and, in this setup, both
are needed together to get a policy that is simultaneously non-exploitative
and functional.

## 6. Limitations (honest, as of this draft)

- **n=4 seeds/condition.** Reasonable for an initial result but soft_bf's
  own seed-3 outlier demonstrates how much a single additional seed can
  shift the picture - `[TODO: more seeds before any external claim]`.
- **Single task, single barrier type.** Everything here is Ant-v5's
  joint-limit barrier. Generalization to other robots/tasks or other
  barrier types (obstacle avoidance, contact-force limits) is untested -
  `[TODO: second task]`.
- **No comparison on CBF-RL's own task/metric.** This work and CBF-RL
  test different things (joint limits vs. obstacles; jitter+reward vs.
  success rate); positioning is qualitative, not a shared benchmark.
- **hard_filter_only's poor reward is not yet root-caused beyond "it
  over-suppresses motion"** - `[TODO: a more targeted ablation, e.g.
  varying the filter's alpha gain, could clarify whether this is a
  fundamental filter/task-performance tradeoff or a tunable artifact of
  alpha=1.0 chosen for reward-shaping parity rather than for task
  performance].`

## 7. Reproducibility

All code (`rlsim/barrier_shaping.py`, `rlsim/hard_barrier_filter.py`,
`rlsim/train_ant_barrier_ablation.py`, `rlsim/eval_ant_ablation.py`) and
the aggregated results (`results/ant_barrier_ablation_results.json`) are
committed to the `rl-sim` repository. Exact seeds and commands documented
in `RESEARCH-GOAL.md`'s Phase 2 section.
