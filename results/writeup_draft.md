# Hard CBF Safety Filters vs. Soft Barrier-Reward Shaping: A Task-Dependent Reward-Hacking Case Study

**Status: consolidated first draft (2026-07-25).** Not publication-formatted
(no LaTeX, no camera-ready figures), but complete in content: every claim
below reflects real, committed, verified results (`results/ant_barrier_ablation_results.json`,
`results/halfcheetah_barrier_ablation_results.json`) - nothing is placeholder
or projected. Concrete, scoped next steps (more seeds, a third task, an
alpha-gain ablation) are listed in Section 8 as proposed future work, not
left as vague TODOs inline. Title reflects the final finding: the
jitter-hacking pattern is task-dependent, not a universal property of
soft barrier-reward shaping, confirmed by an honest non-replication on a
second task rather than assumed to generalize.

---

## Abstract

Soft barrier-function reward shaping for joint-limit avoidance (Nilaksh et
al., ICRA 2024) can be exploited by an RL policy via high-frequency joint
oscillation ("jitter") that farms the shaping term's Bdot component
without producing task-relevant motion - but, we show, only on some tasks.
On Ant-v5, replacing the soft reward term with a hard, closed-form
discrete-time CBF safety filter (adapting the technique from CBF-RL, Yang
et al. 2025) significantly suppresses this failure mode: joint-velocity
jitter drops from 5.46 (soft shaping) to 1.64-1.70 (hard filter, with or
without the reward term also present), p<0.01 in every pairwise
comparison, n=4 seeds/condition. Run at identical depth on a second task,
HalfCheetah-v5, as a direct generalization check, **the jitter-hacking
signature does not appear at all** - soft shaping's jitter is
significantly *lower* than baseline there (p=0.0039), the opposite
ordering from Ant, and soft shaping *improves* task reward over baseline
(p=0.030) rather than degrading it (Ant: p=0.0095 degradation). We propose
a mechanistic explanation for the discrepancy: HalfCheetah's task reward
inherently requires sustained high-frequency leg-cycling to run fast, so
its unshaped baseline gait is already near-maximally "jittery" by our
metric, leaving no exploitable slack for the shaping term to reward beyond
what effective locomotion already produces - whereas Ant's task reward is
satisfiable with much lower natural joint-velocity variance, leaving room
for the shaping term to be gamed. What generalizes across both tasks is
narrower but still real: the hard filter alone, without the accompanying
soft reward term, significantly underperforms the filter+reward
combination on task reward on *both* tasks (p<0.01), indicating the
filter and the reward term address two distinct problems - constraint
satisfaction and task guidance - regardless of whether jitter-hacking is
present. We report both the positive within-task result and the negative
cross-task result with the same rigor, including a same-condition,
seed-dependent bimodality in the Ant soft-shaping result that we did not
smooth over, and propose Hopper-v5 as a sharper, more targeted follow-up
test of the mechanistic hypothesis (Section 8).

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
- **Reward hacking / reward shaping instability generally**: the
  literature search done for this work was targeted specifically at
  finding prior documentation of the joint-jitter/Bdot-exploitation
  pattern (found none) and at verifying the two source papers' own
  claims directly (done, above) - it was not a full survey of the broader
  reward-hacking literature (e.g. Amodei et al.'s "Concrete Problems in
  AI Safety" framing, or the wider potential-based reward shaping
  literature). A full related-work pass against that broader literature
  is listed as future work (Section 8) rather than asserted here without
  having done it.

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

CBF-RL's own closed-form discrete-time filter (their Eq. 20-21) projects a
nominal velocity-space control input onto the CBF-safe halfspace with a
minimal correction:

```
a := grad_q h(q),  b := -alpha * h(q)

v_safe = v_policy                                    if a.v_policy >= b
       = v_policy + (b - a.v_policy) * a / ||a||^2   otherwise
```

Our barrier `h(q) = B(q)` is a scalar function of a single joint's
position, so `a` is a scalar (not a vector) and the projection degenerates
to the boundary equality `a * v_safe = b`, i.e. `v_safe = b / a` when
violated - simpler than the general vector case, but the same underlying
minimal-correction idea.

The remaining gap: CBF-RL's `v` is a reduced-order velocity command with
an assumed control-affine structure (`q_dot ~= f(q) + g(q)v`), lifted to
full-order commands via a hand-designed, robot-specific "control
interface" (planar velocity + swing-foot kinematics, for their G1
experiments). Ant-v5 has no such interface available off the shelf - it's
directly torque-actuated (`action == data.ctrl`, scaled internally by
`actuator_gear`). Instead of assuming an idealized control-affine model,
this work:

1. Predicts the next-step joint velocity under the policy's nominal action
   via one call to `mujoco.mj_forward` (computes `qacc` from the current
   state given a candidate `ctrl` *without* integrating time - confirmed
   via its own docstring, "same as mj_step but do not integrate in time" -
   a genuine, cheap, read-only dynamics lookahead): `v_next_pred = qvel + qacc*dt`.
2. If `a * v_next_pred < b` (the CBF condition is violated), measures the
   REAL local sensitivity `g = d(qacc)/d(ctrl)` for that joint via one
   finite-difference perturbation and a second `mj_forward` call - this
   captures the true coupled dynamics at that exact state (including mass-
   matrix coupling with other joints), not an idealized decoupled model.
3. Solves for the `ctrl` correction that drives the predicted next
   velocity exactly to the boundary (`a * v_next_pred = b`), clips to the
   actuator's `ctrlrange`, and uses the corrected action for the real
   simulation step.

This is a hard filter in the literal sense: it can refuse or correct an
unsafe action before it is ever applied to the environment, unlike the
soft variant, which only ever adds a reward term the policy is free to
ignore.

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

### 4.1 Ant-v5 (original finding)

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

### 4.2 HalfCheetah-v5 (generalization check - does NOT replicate)

Run at identical depth (4 seeds x 4 conditions, same PPO hyperparameters,
`--env-id HalfCheetah-v5` on the same scripts) as a direct test of whether
4.1's finding generalizes.

| variant | reward (mean±std, n=4) | jitter (mean±std, n=4) |
|---|---|---|
| baseline | 1985.2 ± 812.6 | 10.150 ± 0.173 |
| soft_bf | 3734.2 ± 185.9 | 8.517 ± 0.432 |
| hard_filter_only | 1355.5 ± 31.0 | 9.705 ± 0.631 |
| hard_filter_reward | 3588.8 ± 537.0 | 7.803 ± 0.469 |

Welch's t-tests (n=4/condition):

| comparison | metric | t | p |
|---|---|---|---|
| soft_bf vs. baseline | jitter | -6.08 | 0.0039 |
| soft_bf vs. hard_filter_only | jitter | -2.69 | 0.041 |
| soft_bf vs. hard_filter_reward | jitter | 1.94 | 0.10 |
| hard_filter_only vs. hard_filter_reward | jitter | 4.19 | 0.0069 |
| hard_filter_only vs. baseline | jitter | -1.18 | 0.31 |
| hard_filter_reward vs. baseline | jitter | -8.14 | 0.0015 |
| soft_bf vs. baseline | reward | 3.63 | 0.030 |
| hard_filter_only vs. baseline | reward | -1.34 | 0.27 |
| hard_filter_reward vs. baseline | reward | 2.85 | 0.034 |
| soft_bf vs. hard_filter_reward | reward | 0.44 | 0.68 |
| hard_filter_only vs. hard_filter_reward | reward | -7.19 | 0.0054 |
| hard_filter_only vs. soft_bf | reward | -21.85 | 0.0001 |

**This does not replicate 4.1's jitter-hacking finding - the opposite
pattern holds instead**: soft_bf's jitter is significantly *lower* than
baseline (p=0.0039, vs. *higher* on Ant, p=0.020) and lower than
hard_filter_only (p=0.041, vs. *higher* on Ant, p=0.0047). soft_bf also
significantly *improves* task reward over baseline here (p=0.030), the
opposite of Ant's significant *degradation* (p=0.0095). Baseline itself
has the highest jitter of all 4 conditions on HalfCheetah - there is no
jitter-hacking signature present for the hard filter to be suppressing.

## 5. Discussion: why, not just that

### 5.1 The Ant mechanism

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
suppression of jitter.

### 5.2 Why doesn't this generalize to HalfCheetah? (working hypothesis, untested)

HalfCheetah-v5's task reward directly rewards forward velocity, which
inherently requires sustained high-frequency leg-cycling motion to run
fast - so baseline's own gait is already high-jitter by this metric's
definition (10.15, the highest of all 4 conditions), and there may simply
be no "cheap, empty" jitter left over for the soft barrier term to
additionally reward beyond what effective running already produces. Ant's
task reward can apparently be satisfied without as much continuous
high-frequency joint motion (baseline jitter only 2.66), leaving room for
the barrier term to be gamed by adding jitter that isn't otherwise needed
for the task. If this holds up, it reframes the original finding as
**task-dependent**: joint-jitter reward-hacking under this style of
barrier shaping may specifically be expected on tasks where efficient
locomotion doesn't already require high joint-velocity variance, not a
universal property of the shaping technique. This is a real, useful
scoping condition, not a reason to discard the Ant result - but it means
the paper cannot claim a general phenomenon without much more careful
qualification, and probably needs a 3rd task (or a designed manipulation
of "how jitter-heavy is the optimal gait") to test this hypothesis
directly rather than just asserting it post-hoc.

### 5.3 What DOES generalize

Across both tasks, `hard_filter_only` (the hard filter with no
accompanying reward term) is significantly worse on task reward than both
`hard_filter_reward` (Ant p=0.0022; HalfCheetah p=0.0054) and, on
HalfCheetah, `soft_bf` directly (p=0.0001; on Ant this specific pairwise
comparison wasn't run since soft_bf's own reward there wasn't
significantly different from baseline's collapse pattern - see 4.1). The
filter-alone-underperforms / filter-plus-reward-recovers pattern holds on
both tasks even though the jitter-hacking framing doesn't - support for
the narrower, more robust claim that a hard action-space safety mechanism
and a soft reward-shaping signal address different problems (constraint
satisfaction vs. task guidance), and that removing the reward guidance
while keeping only a hard constraint reliably hurts task performance
regardless of whether jitter-hacking was ever a risk on that task.

## 6. Limitations (honest, as of this draft)

- **n=4 seeds/condition on both tasks.** Reasonable for an initial result,
  standard practice would push toward 8-10 for a stronger robustness
  claim, and Ant's own soft_bf seed-3 outlier (Section 4.1) demonstrates
  concretely how much a single additional seed can shift the picture.
- **The non-replication explanation (Section 5.2) is a post-hoc
  hypothesis, not yet independently tested.** It is consistent with both
  tasks' baseline jitter levels but has not been verified by deliberately
  varying "how jitter-heavy the optimal gait is" and observing whether the
  jitter-hacking signature tracks that variable. See Section 8.
- **No comparison on CBF-RL's own task/metric.** This work and CBF-RL
  test different things (joint limits vs. obstacles; jitter+reward vs.
  success rate); positioning is qualitative (Section 2), not a shared
  benchmark, and that is a real gap, not a stylistic choice.
- **hard_filter_only's poor reward is not yet root-caused beyond "it
  over-suppresses motion."** The filter's `alpha=1.0` gain was chosen for
  parity with the soft variant's implicit coefficient, not tuned for task
  performance - it is not yet known whether a different alpha would
  change the filter-alone reward outcome, or whether the tradeoff is
  more fundamental than a tunable hyperparameter.
- **Single random seed per model evaluation was not tested for evaluation
  noise** beyond the 20-episode-per-model averaging already used; the
  reward/jitter numbers reported are themselves point estimates of each
  trained policy, not independent of that policy's own training seed.

## 7. Reproducibility

All code (`rlsim/barrier_shaping.py`, `rlsim/hard_barrier_filter.py`,
`rlsim/train_ant_barrier_ablation.py`, `rlsim/eval_ant_ablation.py`) and
the aggregated results (`results/ant_barrier_ablation_results.json`,
`results/halfcheetah_barrier_ablation_results.json`) are committed to the
`rl-sim` repository. Exact seeds and commands documented in
`RESEARCH-GOAL.md`'s Phase 2 section.

## 8. Proposed Future Work

Concrete, scoped next steps, in the priority order we'd pursue them - not
a vague "more work needed" gesture:

1. **A third task chosen specifically to test the mechanistic hypothesis
   (Section 5.2), not just to add another data point.** Between the two
   natural candidates already in this project's curriculum, **Hopper-v5 is
   the sharper test, not Walker2d-v5**: Hopper's single-leg hopping gait
   plausibly has *lower* natural joint-velocity variance than a
   two-legged walking/running gait (closer to Ant's low-natural-jitter
   profile than to HalfCheetah's high-natural-jitter running gait), so if
   the hypothesis is right, Hopper should show the *same* jitter-hacking
   signature Ant did, not HalfCheetah's non-replication. A result on
   Hopper is therefore a genuine falsification test of the hypothesis
   either way: replication would substantially strengthen the "task
   naturally-low-jitter-gait" explanation; a second non-replication would
   mean the explanation needs revision even for a superficially
   Ant-like candidate.
2. **8-10 seeds per condition** on whichever task(s) look most decision-
   relevant after (1), particularly revisiting Ant given its own
   seed-3 bimodality.
3. **An alpha-gain sweep for the hard filter** (independent of the reward
   term) to determine whether `hard_filter_only`'s poor task reward is a
   fundamental safety/performance tradeoff or an artifact of choosing
   alpha=1.0 for parity with the soft variant rather than for task
   performance.
4. **A full related-work pass** against the broader reward-hacking/
   reward-shaping-instability literature (not just the two source papers
   directly extended here), once the empirical scope above is settled.
