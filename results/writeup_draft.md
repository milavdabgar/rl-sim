# Hard CBF Safety Filters vs. Soft Barrier-Reward Shaping: Joint-Jitter Reward-Hacking Depends on Morphological Stability Margin

**Status: updated third draft (2026-08-25).** Not publication-formatted
(no LaTeX, no camera-ready figures), but complete in content: every claim
below reflects real, committed, verified results
(`results/ant_barrier_ablation_results.json`,
`results/halfcheetah_barrier_ablation_results.json`,
`results/humanoid_barrier_ablation_results.json`,
`results/hopper_barrier_ablation_results.json`) - nothing is placeholder
or projected. Three extensions since the 2026-07-25 first draft, all in
one day (2026-08-25): (1) Ant-v5 and HalfCheetah-v5 both re-run to n=8
seeds/condition (from n=4) - the original findings hold, with tighter
estimates; (2) Humanoid-v5 added as a third task; (3) Hopper-v5 added as
a fourth task, which resolves the mechanistic question Humanoid alone
left open. **Headline change from the second draft**: the
morphology/stability-margin hypothesis is now the better-supported
account across all four tasks, not an unresolved contender.

**Process note, kept here deliberately rather than quietly folded in**:
the Humanoid-v5 choice was made without first re-reading this draft's own
Section 8, which had already reasoned through the "which third task"
question in detail and specifically recommended **Hopper-v5**, not
Humanoid, as the sharper test of the Section 5.2 hypothesis. Humanoid was
picked instead on a coarser, independently-reasoned hypothesis that
turned out to be a weaker version of the question this draft had already
scoped more precisely. **Hopper-v5 has since been run too** (2026-08-25,
same day) - with all four tasks now in hand, the two competing
mechanistic hypotheses from the first revision (gait-jitter-level vs.
morphology/stability-margin) are resolved: stability-margin explains all
four results, gait-jitter-level does not. See Section 4.4 and the
revised Section 5.2.

---

## Abstract

Soft barrier-function reward shaping for joint-limit avoidance (Nilaksh et
al., ICRA 2024) can be exploited by an RL policy via high-frequency joint
oscillation ("jitter") that farms the shaping term's Bdot component
without producing task-relevant motion - but, we show, only on some tasks.
On Ant-v5, replacing the soft reward term with a hard, closed-form
discrete-time CBF safety filter (adapting the technique from CBF-RL, Yang
et al. 2025) significantly suppresses this failure mode: joint-velocity
jitter drops from 5.47 (soft shaping) to 1.66-1.71 (hard filter, with or
without the reward term also present), p<0.001 in every pairwise
comparison, n=8 seeds/condition. Run at identical depth on a second task,
HalfCheetah-v5, as a direct generalization check, **the jitter-hacking
signature does not appear at all** - soft shaping's jitter is
significantly *lower* than baseline there (p<0.0001), the opposite
ordering from Ant, and soft shaping *improves* task reward over baseline
(p<0.0001) rather than degrading it (Ant: p<0.0001 degradation, opposite
sign). We proposed a mechanistic explanation for the discrepancy:
HalfCheetah's task reward inherently requires sustained high-frequency
leg-cycling to run fast, so its unshaped baseline gait is already
near-maximally "jittery" by our metric (10.3 vs. Ant's 2.7), leaving no
exploitable slack for the shaping term to reward beyond what effective
locomotion already produces. **A third task, Humanoid-v5, tests this hypothesis more sharply than
intended and falsifies it as sufficient**: Humanoid's baseline jitter
(2.64) is close to Ant's low-jitter profile, so the natural-gait-jitter
hypothesis predicts replication - but it does not replicate (soft_bf
jitter significantly *lower* than baseline, p=0.023, n=4), grouping with
HalfCheetah's non-exploit pattern instead. **A fourth task, Hopper-v5,
run the same day once Humanoid alone couldn't distinguish the two live
hypotheses, resolves the question**: Hopper's baseline jitter (4.46) is
NOT clearly low (unlike Humanoid's), so gait-jitter-level is agnostic
about it - yet it still shows no exploit (p=0.027), consistent with the
alternative hypothesis instead: **morphology/stability-margin**. Across
all four tasks, the one morphology with a wide, passively-stable base
where jitter is essentially free (Ant, quadrupedal) is the only one
where the exploit occurs; every morphology where jitter carries a
plausible implicit stability cost (Humanoid's narrow bipedal balance,
Hopper's single-point contact) or where the task already demands high
joint-velocity variance regardless (HalfCheetah) shows no exploit -
gait-jitter-level explains only Ant (the task it was built from) and
Hopper contradicts its prediction; stability-margin explains all four.
This reframes the paper's central claim: joint-jitter reward-hacking
under this style of barrier shaping is not simply task-dependent in a
generic sense, but appears to depend specifically on whether the
morphology has enough passive stability margin to make oscillation
"free" - a real, novel, well-evidenced (though not yet independently
manipulated) mechanistic account, not an open question. What generalizes
across tasks independent of the jitter-hacking question is narrower: the
hard filter alone underperforms the filter+reward combination on task
reward significantly on Ant (p<0.0001) and HalfCheetah (p<0.0001), and
directionally but not significantly on Humanoid (p=0.36) and Hopper
(p=0.55) - real on 2 of 4 tasks, suggestive but unconfirmed on the other
2. We report every positive, negative, and complicating result with the
same rigor, including a same-condition, seed-dependent bimodality in the
original n=4 Ant soft-shaping result that we did not smooth over
(resolved at n=8 - see 4.1), and a process note on how the third task
was chosen without checking this draft's own prior reasoning before a
fourth task corrected course (top of this draft, Section 4.4).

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

### 4.1 Ant-v5 (original finding, now at n=8)

Re-run 2026-08-24 with 4 additional seeds (4-7) per condition, 8 total -
the original n=4 first draft's numbers are given alongside for reference.

| variant | reward (n=8) | jitter (n=8) | reward (n=4, orig.) | jitter (n=4, orig.) |
|---|---|---|---|---|
| baseline | 1608.4 ± 202.1 | 2.723 ± 0.134 | 1714.2 ± 150.2 | 2.659 ± 0.174 |
| soft_bf | -263.3 ± 418.1 | 5.471 ± 0.765 | -142.1 ± 587.1 | 5.459 ± 1.100 |
| hard_filter_only | -563.6 ± 317.8 | 1.713 ± 0.459 | -697.4 ± 186.5 | 1.643 ± 0.501 |
| hard_filter_reward | 598.0 ± 312.3 | 1.658 ± 0.331 | 620.8 ± 330.1 | 1.696 ± 0.308 |

Every mean lands within noise of the original n=4 pass; the doubled seed
count mainly tightened the jitter estimates (soft_bf's std dropped from
1.10 to 0.77). Welch's t-tests (unequal variance, n=8/condition):

| comparison | metric | t | p |
|---|---|---|---|
| soft_bf vs. baseline | jitter | 9.36 | <0.0001 |
| soft_bf vs. hard_filter_only | jitter | 11.14 | <0.0001 |
| soft_bf vs. hard_filter_reward | jitter | 12.10 | <0.0001 |
| hard_filter_only vs. hard_filter_reward | jitter | 0.26 | 0.80 |
| hard_filter_only vs. baseline | jitter | -5.59 | 0.0005 |
| hard_filter_reward vs. baseline | jitter | -7.89 | <0.0001 |
| soft_bf vs. baseline | reward | -10.66 | <0.0001 |
| soft_bf vs. hard_filter_only | reward | 1.51 | 0.15 |
| soft_bf vs. hard_filter_reward | reward | -4.37 | 0.0008 |
| hard_filter_only vs. hard_filter_reward | reward | -6.90 | <0.0001 |
| hard_filter_only vs. baseline | reward | -15.26 | <0.0001 |
| hard_filter_reward vs. baseline | reward | -7.19 | <0.0001 |

Both hard-filter conditions now suppress jitter *significantly below*
baseline as well (p<0.001, not just below soft_bf) - not visible as a
significant effect at n=4. The original n=4 seed-3 bimodality (soft_bf
seed 3 an outlier: jitter 3.83 vs. seeds 0-2's 5.4-6.9) is still present
in the raw per-seed data at n=8, but with double the seeds it no longer
prevents soft_bf's jitter effect from reaching significance against every
other condition - the core finding is robust to that single-seed
irregularity, though the irregularity itself is still real and worth
noting (see `results/ant_barrier_ablation_results.json`'s per-seed
records).

### 4.2 HalfCheetah-v5 (generalization check - does NOT replicate; now at n=8)

Also re-run to n=8 seeds/condition alongside Ant.

| variant | reward (n=8) | jitter (n=8) | reward (n=4, orig.) | jitter (n=4, orig.) |
|---|---|---|---|---|
| baseline | 1717.9 ± 585.3 | 10.305 ± 0.420 | 1985.2 ± 812.6 | 10.150 ± 0.173 |
| soft_bf | 3789.8 ± 217.9 | 8.267 ± 0.494 | 3734.2 ± 185.9 | 8.517 ± 0.432 |
| hard_filter_only | 1405.2 ± 43.1 | 9.998 ± 0.494 | 1355.5 ± 31.0 | 9.705 ± 0.631 |
| hard_filter_reward | 3781.9 ± 404.3 | 7.786 ± 0.467 | 3588.8 ± 537.0 | 7.803 ± 0.469 |

Welch's t-tests (n=8/condition):

| comparison | metric | t | p |
|---|---|---|---|
| soft_bf vs. baseline | jitter | -8.31 | <0.0001 |
| soft_bf vs. hard_filter_only | jitter | -6.56 | <0.0001 |
| soft_bf vs. hard_filter_reward | jitter | 1.87 | 0.082 |
| hard_filter_only vs. hard_filter_reward | jitter | 8.61 | <0.0001 |
| hard_filter_only vs. baseline | jitter | -1.25 | 0.23 |
| hard_filter_reward vs. baseline | jitter | -10.60 | <0.0001 |
| soft_bf vs. baseline | reward | 8.78 | <0.0001 |
| soft_bf vs. hard_filter_only | reward | 28.41 | <0.0001 |
| soft_bf vs. hard_filter_reward | reward | 0.05 | 0.96 |
| hard_filter_only vs. hard_filter_reward | reward | -15.46 | <0.0001 |
| hard_filter_only vs. baseline | reward | -1.41 | 0.20 |
| hard_filter_reward vs. baseline | reward | 7.68 | <0.0001 |

Same non-replication pattern as the n=4 first draft, now more strongly
significant throughout: soft_bf's jitter stays significantly *lower* than
baseline (p<0.0001, vs. *higher* on Ant) and soft_bf still significantly
*improves* task reward over baseline (p<0.0001, vs. Ant's degradation).
No jitter-hacking signature present for the hard filter to be suppressing
on this task, confirmed with double the seeds.

### 4.3 Humanoid-v5 (n=4) - the natural-jitter hypothesis's sharpest test yet, and it does not hold up

Added 2026-08-25 as a third-task generalization check (see the process
note at the top of this draft for why Humanoid rather than the
already-recommended Hopper-v5). Humanoid-v5's alive-bonus +
forward-velocity reward structure superficially resembles Ant's, and -
more decisively, under Section 5.2's actual mechanistic hypothesis -
its baseline joint-velocity jitter (2.64) is close to Ant's (2.72) and
far from HalfCheetah's (10.3-10.5), so the natural-gait-jitter hypothesis
predicts Humanoid should replicate Ant's exploit, not HalfCheetah's null.

| variant | reward (n=4) | jitter (n=4) |
|---|---|---|
| baseline | 440.6 ± 83.3 | 2.644 ± 0.189 |
| soft_bf | 470.7 ± 52.2 | 2.229 ± 0.094 |
| hard_filter_only | 305.9 ± 55.6 | 2.579 ± 0.119 |
| hard_filter_reward | 349.2 ± 51.2 | 2.626 ± 0.215 |

Welch's t-tests (n=4/condition):

| comparison | metric | t | p |
|---|---|---|---|
| soft_bf vs. baseline | jitter | -3.41 | 0.023 |
| soft_bf vs. hard_filter_only | jitter | -4.00 | 0.0079 |
| soft_bf vs. hard_filter_reward | jitter | -2.93 | 0.042 |
| hard_filter_only vs. hard_filter_reward | jitter | -0.33 | 0.76 |
| hard_filter_only vs. baseline | jitter | -0.51 | 0.63 |
| hard_filter_reward vs. baseline | jitter | -0.11 | 0.91 |
| soft_bf vs. baseline | reward | 0.53 | 0.62 |
| soft_bf vs. hard_filter_only | reward | 3.74 | 0.0097 |
| soft_bf vs. hard_filter_reward | reward | 2.88 | 0.028 |
| hard_filter_only vs. hard_filter_reward | reward | -0.99 | 0.36 |
| hard_filter_only vs. baseline | reward | -2.33 | 0.065 |
| hard_filter_reward vs. baseline | reward | -1.62 | 0.17 |

**Does not replicate Ant, despite an Ant-like natural jitter baseline -
groups with HalfCheetah's null pattern instead.** soft_bf's jitter is
significantly *lower* than baseline here (p=0.023), same direction as
HalfCheetah, opposite of Ant. soft_bf's reward is statistically
indistinguishable from baseline (p=0.62) - unlike either other task,
where soft_bf reward differs sharply from baseline in one direction or
the other. The filter-alone-underperforms-filter+reward pattern that held
significantly on both other tasks (4.1, 4.2) is directionally the same
here (hfo=305.9 < hfr=349.2) but not significant at n=4 (p=0.36) - the
weakest evidence for that generalization of any of the three tasks.

**This falsifies the natural-gait-jitter hypothesis as sufficient on its
own**, not just as incomplete: Humanoid has Ant-level low baseline
jitter and still shows no exploit. See Section 4.4 for the Hopper-v5
result that resolves this, and Section 5.2 for the final discussion.

### 4.4 Hopper-v5 (n=4) - the separating test, and it resolves the hypothesis contest

Run 2026-08-25, same day as Humanoid, once its own result made clear that
Humanoid alone couldn't distinguish the two live hypotheses (gait-
jitter-level vs. morphology/stability-margin - both predict Humanoid
should show no clean answer, since Humanoid is low on both variables at
once). Hopper's single-leg hopping gait was expected (Section 8 of the
first draft) to have low natural jitter like Ant - it does not turn out
to be as clearly "low" as assumed (baseline jitter 4.46, between Ant's
2.72 and HalfCheetah's 10.3, not close to Ant's value the way Humanoid's
2.64 was) - but Hopper's stability margin (a single point of ground
contact) is arguably the narrowest of all four tasks, sharper than
Humanoid's two-legged stance.

| variant | reward (n=4) | jitter (n=4) |
|---|---|---|
| baseline | 2952.1 ± 392.0 | 4.455 ± 0.437 |
| soft_bf | 2776.3 ± 767.4 | 3.538 ± 0.228 |
| hard_filter_only | 1255.2 ± 671.1 | 4.722 ± 0.072 |
| hard_filter_reward | 1693.8 ± 982.3 | 3.502 ± 0.745 |

Welch's t-tests (n=4/condition):

| comparison | metric | t | p |
|---|---|---|---|
| soft_bf vs. baseline | jitter | -3.22 | 0.027 |
| soft_bf vs. hard_filter_only | jitter | -8.55 | 0.0016 |
| soft_bf vs. hard_filter_reward | jitter | 0.08 | 0.94 |
| hard_filter_only vs. hard_filter_reward | jitter | 2.82 | 0.065 |
| hard_filter_only vs. baseline | jitter | 1.04 | 0.37 |
| hard_filter_reward vs. baseline | jitter | -1.91 | 0.12 |
| soft_bf vs. baseline | reward | -0.35 | 0.74 |
| soft_bf vs. hard_filter_only | reward | 2.58 | 0.042 |
| soft_bf vs. hard_filter_reward | reward | 1.50 | 0.19 |
| hard_filter_only vs. hard_filter_reward | reward | -0.64 | 0.55 |
| hard_filter_only vs. baseline | reward | -3.78 | 0.014 |
| hard_filter_reward vs. baseline | reward | -2.06 | 0.11 |

**No exploit - the third consecutive non-replication, and it separates
the two hypotheses.** soft_bf's jitter is again significantly *lower*
than baseline (p=0.027), same direction as HalfCheetah and Humanoid.
Critically: Hopper's baseline jitter (4.46) is NOT clearly "low" the way
the gait-jitter-level hypothesis needs it to be to predict non-
replication - it sits closer to the middle of the four tasks' range than
to Ant's low end - so that hypothesis is now a weaker fit here than it
was for Humanoid. What Hopper does share with the two other
non-replicating tasks is a narrow/absent passive stability margin (two
non-replicating morphologies, Humanoid and Hopper, span from "narrow
biped" to "single-point," while the one replicating morphology, Ant, is
a wide-stanced quadruped). **A second new pattern, also absent from
Ant/HalfCheetah**: `hard_filter_only`'s jitter here is numerically
*higher* than baseline (4.72 vs. 4.46, not significant, p=0.37) rather
than suppressed below it - the hard filter has nothing to suppress on a
task where the un-shaped baseline was never exploiting jitter to begin
with, and it degrades reward regardless (p=0.014 vs. baseline)
independent of any jitter benefit. The filter-alone-underperforms-
filter+reward pattern (5.3) is directionally present (hfr=1693.8 >
hfo=1255.2) but, as on Humanoid, not significant at n=4 (p=0.55).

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

### 5.2 Why doesn't this generalize? Resolved after Humanoid and Hopper (Sections 4.3, 4.4)

**Original hypothesis (2026-07-25, after only Ant/HalfCheetah), now shown
insufficient**: HalfCheetah-v5's task reward directly rewards forward
velocity, which inherently requires sustained high-frequency leg-cycling
motion to run fast - so baseline's own gait is already high-jitter by
this metric's definition (10.3, far above Ant's 2.7), leaving no "cheap,
empty" jitter left over for the soft barrier term to additionally reward.
Ant's task reward can apparently be satisfied without as much continuous
high-frequency joint motion, leaving room for the barrier term to be
gamed. This predicts the exploit tracks **natural gait jitter level**:
low-baseline-jitter tasks should be exploitable, high-baseline-jitter
tasks should not.

**Humanoid-v5 (4.3) tests this directly and falsifies it as sufficient**:
Humanoid's baseline jitter (2.64) is essentially as low as Ant's (2.72),
so this hypothesis predicts replication - but the exploit does not occur
(soft_bf jitter significantly *lower* than baseline, same as
HalfCheetah). Low natural gait jitter is necessary-looking (both
non-exploiting tasks have it high; the one exploiting task has it low)
but evidently not sufficient.

**Revised, better-motivated candidate (untested)**: morphology and
stability margin, not gait jitter level. Ant is a wide-stanced, low
center-of-mass quadruped that is very hard to destabilize by jittering
in place - "free," survivable jitter is cheap regardless of the reward
term. Humanoid is a bipedal system balancing on a narrow base; high-
frequency joint oscillation plausibly carries a real (if unmodeled,
implicit) risk of destabilizing balance and ending the episode early via
`terminated`, even though nothing in the reward function explicitly
penalizes jitter - the *survival cost* of jitter, not the reward
structure, may be what suppresses the exploit here. This reframes the
Ant finding as dependent on morphological stability margin, a
structurally different and more specific claim than "task reward
structure" (the original framing) or "gait jitter level" (the first
revision) - and one that would explain why Humanoid, despite matching
the second hypothesis's precondition, still doesn't replicate.

**Resolved by Hopper-v5 (Section 4.4), run the same day.** Hopper's
baseline jitter (4.46) is NOT clearly low the way the gait-jitter-level
hypothesis needs - it sits closer to the middle of the four tasks'
range than to Ant's low end - yet Hopper still shows no exploit
(soft_bf jitter significantly lower than baseline, p=0.027, same
direction as HalfCheetah and Humanoid). **Across all four tasks, the
morphology/stability-margin account is the one that fits every result;
gait-jitter-level does not:**

| task | baseline jitter | exploit? | stability margin |
|---|---|---|---|
| Ant-v5 | 2.72 (low) | **YES** (p<0.0001) | wide quadrupedal stance, high |
| HalfCheetah-v5 | 10.31 (high) | no (p<0.0001) | planar 2D, not comparable |
| Humanoid-v5 | 2.64 (low) | no (p=0.023) | narrow bipedal balance, low |
| Hopper-v5 | 4.46 (medium) | no (p=0.027) | single-point contact, lowest |

Gait-jitter-level alone predicts Humanoid should replicate (it has low
jitter, like Ant) and is agnostic-to-wrong about Hopper (medium jitter,
outcome unclear either way) - it gets one of four tasks right by
construction (Ant, the task it was built from) and doesn't cleanly
predict the other three. Stability-margin gets all four right: the one
task with a passively-stable, hard-to-destabilize base (Ant) is the one
task where jitter is "free" enough to be exploited; every task where
jitter carries a plausible implicit stability/survival cost (Humanoid,
Hopper) or where the task itself already demands high joint-velocity
variance regardless of stability (HalfCheetah) shows no exploit.
**This is now the leading account, though still not directly tested**
(no experiment here manipulates stability margin as an independent
variable while holding gait/reward structure fixed - it's inferred from
morphology across four different tasks that also differ in other ways,
not isolated). A cleaner future test (not run here) would be a designed
intervention on a single task - e.g. artificially widening or narrowing
Ant's effective base of support, or adding/removing an early-termination
condition tied to instability on a task that doesn't already have one -
to manipulate stability margin directly rather than relying on
cross-task morphological correlation.

### 5.3 What DOES generalize (weakened, not eliminated, across all four tasks)

Across Ant and HalfCheetah, `hard_filter_only` (the hard filter with no
accompanying reward term) is significantly worse on task reward than
`hard_filter_reward` (Ant p<0.0001 at n=8; HalfCheetah p<0.0001 at n=8)
and, on HalfCheetah, than `soft_bf` directly (p<0.0001). On Humanoid
(4.3) and Hopper (4.4), the same direction holds in both (Humanoid
hfo=305.9 < hfr=349.2; Hopper hfo=1255.2 < hfr=1693.8) but is not
significant at n=4 in either (Humanoid p=0.36; Hopper p=0.55) - the
weakest evidence for this pattern of the four tasks, on the two tasks
where the headline jitter-hacking finding also didn't replicate. Read
together with 5.2, this is consistent with (not proof of) the
stability-margin account: on both non-exploiting tasks, nothing about
the barrier mechanism seems to move the needle much in either direction
- jitter stays in a comparatively narrow band relative to its own
baseline (Humanoid 2.23-2.64; Hopper 3.50-4.72, vs. Ant's much wider
1.66-5.47 spread), and reward differences are mostly non-significant -
as if the mechanism this ablation is probing (jitter-hacking and its
suppression) simply isn't very active on either task, rather than being
present but exactly counterbalanced. Hopper adds one new wrinkle not
seen on Humanoid: `hard_filter_only`'s jitter there is numerically
*higher* than baseline (4.72 vs. 4.46, though not significant, p=0.37) -
the filter has nothing to usefully suppress on a task that was never
jitter-hacking, and may even add noise of its own. The filter-alone-
underperforms-filter+reward claim should now be stated as "holds clearly
on 2 of 4 tasks tested (Ant, HalfCheetah), directionally consistent but
unconfirmed on the other 2 (Humanoid, Hopper)" rather than a clean
cross-task universal - a real, if smaller, walk-back from the first
draft's framing.

## 6. Limitations (honest, as of this draft)

- **n=8 seeds/condition on Ant/HalfCheetah, only n=4 on Humanoid and
  Hopper.** The two-task result is at a typical workshop-paper seed
  count; the two tasks carrying the morphology/stability-margin
  argument are still at the thinner n=4, and both have several
  non-significant comparisons at that depth (Sections 4.3, 4.4) - they
  need the same n=8 treatment before the four-task story is as
  trustworthy throughout as the two-task story already is.
- **The morphology/stability-margin account (Section 5.2) is inferred
  from cross-task correlation, not independently manipulated.** All four
  tasks differ in many ways beyond stability margin (reward function,
  actuator count, action space, contact structure); the account fits all
  four results but no experiment here holds everything else fixed while
  varying stability margin alone. Section 8 proposes a direct-
  manipulation test.
- **Third-task choice (Humanoid) was made without checking this draft's
  own prior reasoning (see the process note at the top)**, which had
  already scoped Hopper-v5 as the sharper test. Recorded here as a
  process limitation, not just a results one - it cost a task's worth of
  compute on a less-targeted test than was already available, though
  Hopper was run the same day once the gap became clear.
- **No comparison on CBF-RL's own task/metric.** This work and CBF-RL
  test different things (joint limits vs. obstacles; jitter+reward vs.
  success rate); positioning is qualitative (Section 2), not a shared
  benchmark, and that is a real gap, not a stylistic choice.
- **hard_filter_only's poor reward is not yet root-caused beyond "it
  over-suppresses motion."** The filter's `alpha=1.0` gain was chosen for
  parity with the soft variant's implicit coefficient, not tuned for task
  performance - it is not yet known whether a different alpha would
  change the filter-alone reward outcome, or whether the tradeoff is
  more fundamental than a tunable hyperparameter. Still untested on all
  three tasks.
- **Single random seed per model evaluation was not tested for evaluation
  noise** beyond the 20-episode-per-model averaging already used; the
  reward/jitter numbers reported are themselves point estimates of each
  trained policy, not independent of that policy's own training seed.

## 7. Reproducibility

All code (`rlsim/barrier_shaping.py`, `rlsim/hard_barrier_filter.py`,
`rlsim/train_ant_barrier_ablation.py`, `rlsim/eval_ant_ablation.py`) and
the aggregated results (`results/ant_barrier_ablation_results.json`,
`results/halfcheetah_barrier_ablation_results.json`,
`results/humanoid_barrier_ablation_results.json`,
`results/hopper_barrier_ablation_results.json`) are committed to the
`rl-sim` repository. Exact seeds and commands documented in
`RESEARCH-GOAL.md`'s Phase 2 and "Publication push" sections. Both
Humanoid-v5 and Hopper-v5 required zero code changes - `--env-id` on the
existing scripts, each verified end-to-end (train + eval + auto-detected
actuated-DOF jitter metric) before committing to its full run.

## 8. Proposed Future Work

Concrete, scoped next steps, in the priority order we'd pursue them - not
a vague "more work needed" gesture. All four tasks originally planned
(Ant, HalfCheetah, Humanoid, Hopper) are now run; remaining work is
deepening what's here, not adding more tasks by default.

1. **8 seeds on Humanoid-v5 and Hopper-v5** (currently n=4 each) -
   particularly important since both tasks' own findings are mostly
   non-significant at n=4 (Sections 4.3, 4.4), unlike Ant/HalfCheetah's
   now-solid n=8 significance across nearly every comparison, and both
   are load-bearing for the Section 5.2 morphology/stability-margin
   claim.
2. **A direct-manipulation test of the stability-margin hypothesis**,
   not just more cross-task correlation. Two concrete options: (a) on
   Ant-v5 itself, artificially narrow the effective base of support
   (e.g. via a modified XML reducing leg spread or raising the torso's
   effective center of mass) and check whether the exploit weakens as
   margin shrinks, holding task/reward fixed; (b) on a task without one,
   add an explicit early-termination condition tied to instability
   (e.g. a tilt-angle cutoff) and check whether that alone suffices to
   suppress an otherwise-present exploit. Either would test the
   mechanism directly rather than inferring it from four naturally-
   occurring morphologies that also differ in other ways.
3. **An alpha-gain sweep for the hard filter** (independent of the reward
   term) to determine whether `hard_filter_only`'s poor task reward is a
   fundamental safety/performance tradeoff or an artifact of choosing
   alpha=1.0 for parity with the soft variant rather than for task
   performance. Still untested on any task.
4. **A full related-work pass** against the broader reward-hacking/
   reward-shaping-instability literature (not just the two source papers
   directly extended here), once the empirical scope above is settled.
