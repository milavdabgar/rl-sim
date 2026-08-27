# Research goal & status

Sandbox for RL-for-robotics experiments (locomotion, balancing, manipulation,
control) using MuJoCo/PyBullet, trained on the local AMD GPU. Research
direction informed by Chelsea Finn/Dorsa Sadigh-style robot learning and
IISc RBCCPS-style control-theory-aware RL (Pushpak Jagtap, Ravi Kumar,
Shishir Kolathaya — safe/formal control, legged locomotion, barrier
functions) — not a literal checklist, a lens for what "done well" looks
like here (verify stability, don't just chase reward numbers).

This file only records results I've independently checked against the raw
logged data (tensorboard event files / eval `.npz`), not just a script's
final printed line. Dates below use IST (system clock).

## Current status snapshot (maintained in place - last updated 2026-08-24)

Everything below this section is a chronological log; this section is
the exception - kept current rather than dated, so a quick read here is
enough to reorient without scrolling ~3000 lines. Update this in place
whenever the standing objective or open threads change; don't let it
drift the way the old Tier 4 roadmap line just did (see the Roadmap
section's Tier 4 entry for that correction).

**Standing objective** (Phase 2 of the Long-term vision below): prove
the pendulum's action-latency-robustness recipe (world-model belief +
physics DR + curriculum warm-start) transfers to a second, genuinely
different embodiment - the actual thesis/patent-relevant claim, not "N
robots solved." **Consolidated across all three embodiments tested
(pendulum/SO-101/quadcopter) in one place: see the "Phase 2
cross-embodiment-transfer: consolidated conclusion (2026-08-04)" section
near the end of this file** - the per-embodiment detail below is kept as
the historical record, not duplicated here.

**Where the cross-embodiment-transfer thread stands:**
- Pendulum (source recipe): DONE, closed 2026-07-30. Reference checkpoint
  in the "Full arc of this investigation" section.
- SO-101: CLOSED, genuine negative - action latency never produced a
  real gap on this embodiment at any literature-grounded magnitude
  tested, so the recipe's transfer was never actually stress-tested
  (precondition not established, not falsified).
- Quadcopter (`HoverAviary`): SPLIT RESULT, physics-DR chase paused
  (2026-08-02) - see the dedicated sections below for full numbers.
  **Latency-robustness half: clean success.** World-model belief fix
  closed the latency gap to statistical non-significance by 2M steps
  (reward Welch p=0.122, crash-rate Fisher p=0.497) - this alone is the
  Phase-2 cross-embodiment-transfer result SO-101 couldn't produce, and
  stands regardless of what follows. **Physics-DR combination half:
  unresolved, not negative, after two rounds of investigation.** Round 1
  (four warm-started attempts, wide/narrow ranges x two increments each)
  plateaued at ~21-30% crash rate under latency, ~10x the no-DR
  reference (2%) - pre-committed stopping rule reached. Checked the
  actual pendulum precedent before proposing a next lever and caught a
  mischaracterization: the pendulum's own successful combination also
  warm-started from its most-converged checkpoint (not an earlier one as
  first written), so that wasn't a real untried option. Round 2: an
  oracle ablation (expose the TRUE mass/thrust-coefficient to the
  policy, testing whether physics-parameter inference was the missing
  ingredient) had to train from scratch (obs space gained 2 dims, can't
  warm-start) and hit a DIFFERENT failure mode instead - non-convergence
  (100% crash rate both conditions, reward ~140-167 vs. the ~470
  "converged" level) - confounded, not a clean test either way. Pausing
  here: the next well-motivated step (train an oracle-augmented baseline
  under latency alone FIRST, matching how every other checkpoint in this
  arc was built, then warm-start with physics DR on) is a new experiment
  to design, not a quick variant, and this sub-thread has now consumed
  substantial compute across six variants without resolving either way.

**Open threads:**
1. **Update (2026-08-04)**: the oracle-baseline-first design (see above)
   was picked up - see "Oracle-baseline-first attempt (2026-08-04)" near
   the end of this file. Did not deliver the clean test it was meant to:
   the prerequisite baseline checkpoint itself regressed on its first
   continuation (2M reward ON dropped from 458.6 to 442.1, gap went from
   non-significant to Fisher p=0.0068), so Stage B (the physics-DR
   warm-start) was never run - warm-starting onto a checkpoint that had
   already diverged from the reference would confound the question
   further, not resolve it. Third distinct failure mode on this
   sub-thread now (plateau; from-scratch non-convergence; this
   continuation regression). Paused again, flagged for direction.
   **Update (2026-08-05)**: checked whether that regression was single-
   seed noise (Milav's direction: "plan overnight experiments for this")
   - it wasn't. All 3 seeds (0/1/2) regressed on the 1M->2M continuation,
   three different failure signatures, same bottom line - see "Seed-
   reproducibility check on the oracle-baseline continuation regression
   (2026-08-05)" near the end of this file. Closes the oracle-observation
   ablation as a viable tool for this question on this embodiment; the
   underlying physics-DR-combination question stays open, now four
   angles tried without resolution. Stopped per the pre-committed cap
   (seeds 0/1/2, no more) - a different mechanism, not another oracle
   variant, is the next well-motivated move if picked up again.
   **Update (2026-08-23)**: ran the "different mechanism" flagged above -
   a single-axis ablation (mass-only vs. thrust-only narrow-range DR,
   isolating which physics parameter drives the elevated crash rate).
   Decisive but not in the hypothesized direction: neither axis
   dominates (mass-only 24% crash, thrust-only 20%, both-together 21% -
   all three statistically indistinguishable in practice, all ~10-12x
   the 2% no-DR reference). Rules out "jointly inferring two parameters
   is the difficulty" cleanly - a single axis alone, at narrow-range
   magnitude, already reproduces nearly the full effect. See "Quadcopter
   physics-DR combination: single-axis ablation (2026-08-23)" at the end
   of this file for the full table and what this does/doesn't rule out.
   Fifth angle tried on this sub-thread without a positive resolution;
   flagging for direction again rather than picking a sixth unprompted.
   **Update (2026-08-23, same day)**: before designing an RL-side fix,
   checked something the pendulum arc ran before ever combining physics
   DR with its belief fix but that was never run here - does the
   existing (nominal-physics-trained) world model still predict well
   under physics-randomized data? No - unlike the pendulum (where
   physics-DR MSE reduction was actually slightly HIGHER than nominal,
   60.8% vs 50.4%), the quadcopter's world model measurably degrades
   under physics DR (41.1% vs. 56.7% aggregate MSE reduction, median R²
   0.430 vs 0.582, 5/72 dims now below zero vs 0/72). See "Quadcopter
   world-model transfer check under physics DR (2026-08-23)" at the end
   of this file. This reframes the whole sub-thread: no RL-side fix can
   fully compensate for a belief signal that's degraded at its source -
   retraining the world model itself under physics DR is now the leading
   candidate.
   **Update (2026-08-24)**: ran it - retrained the world model on
   physics-DR data (0/72 dims now below zero, up from 5/72), rebuilt
   belief-fix from scratch on top of it (converges same as the original,
   472.7/461.5), then warm-started physics DR from that. **Crash rate
   under latency+physics-DR: 22%, statistically identical to the
   original 21%** - a clean negative. Fixing the belief state's own
   prediction quality did not fix the downstream robustness problem, so
   "belief signal degraded at the source" is now ruled out too. See
   "Quadcopter physics-DR combination: world-model retrain result
   (2026-08-24)" at the end of this file. Sixth angle tried on this
   sub-thread, two candidate explanations now cleanly ruled out
   (two-parameter inference; belief-signal quality) without a positive
   resolution - flagging for direction rather than a seventh attempt.
2. **Correction (2026-08-02)**: "Tiers 1-3 broad-curriculum backfill" was
   listed here as an open thread, citing the Roadmap section below as
   the source - checked it properly before picking it up (same drift
   this file's own Tier 4 roadmap line already turned out to have) and
   it's stale too. Mountain Car, Acrobot, Walker2d, Hopper,
   HumanoidStandup, Reacher, Pusher, and all three Metaworld tasks
   (`pick-place-v3`/`door-open-v3`/`button-press-v3`) are all DONE per
   their own detailed sections in this file - the Roadmap bullet listing
   them was just never reconciled after each landed. Not a real open
   thread; removed.
3. Waypoint-drone precision ceiling (~0.2-0.25m, see Tier 4 section) -
   flagged as an unresolved follow-up, never revisited.
4. **HandManipulateBlock, now CLOSED with a genuine negative result
   (2026-08-02)**: picked up the flagged HER follow-up (see the
   dedicated section below) - SAC + HER, same 2M-step budget as the
   original failed PPO run, for a direct comparison. Checked the raw
   eval data, not just the log: 0 successes across all 4000 evaluation
   episodes (400 eval points x 10 episodes) for the ENTIRE run,
   `ep_lengths` never dropped below the 100-step cap (no early-success
   termination ever). Exactly matches vanilla PPO's 0.0 success rate.
   HER is the standard, well-motivated fix for this exact failure mode,
   so trying it was the right call - that it also failed at this budget
   is itself a real, informative result, not a wasted attempt. Follow-up
   options (much larger budget - published HER benchmarks on comparable
   tasks often use tens of millions of steps across many parallel
   workers; a dense-reward env variant; a different HER configuration)
   are flagged as future work, not attempted - per the overnight
   charter's stopping rule, a flatline gets reported honestly rather
   than triggering an immediate pivot to a new variant unprompted.
5. **New (2026-08-05): Tier 6 multi-agent (`MultiHoverAviary`) - DONE,
   clean success.** First-ever multi-agent attempt in this project,
   picked instead of extending the paused quadcopter physics-DR thread.
   Converged in 4M total steps to a zero-variance reward plateau
   (~948-950) landing within a fraction of a percent of exactly 2x
   single-agent `HoverAviary`'s own converged ceiling (474.2) - both
   drones solving their individual hover targets about as well as the
   single-agent case does independently. See the dedicated Tier 6
   section near the end of this file for the full three-run arc
   (1M -> 2M -> 4M) and the honest caveats along the way (a real tail
   dip on the first run that turned out to be noise, not regression).
   Scaling to more drones or a decentralized (non-joint-policy)
   formulation are flagged as open follow-ups, not attempted.

**Where things stand now**: three threads closed in the 2026-08-05
session with real results (quadcopter latency-robustness = success,
HandManipulateBlock + HER = genuine negative, Tier 6 multi-agent
MultiHoverAviary = clean success), one thread still paused pending a
design decision (quadcopter physics-DR combination, open thread #1, now
checked six separate ways without resolution - see the world-model
retrain section at the end of this file for the latest). `Milavs-Mac-
mini.local` is available for any CPU-heavy parallel work (see
[[rlsim_macmini_ssh]] memory) but doesn't have `gym_pybullet_drones`
installed yet.

## Long-term vision & mission (agreed with Milav, 2026-07-28)

**The bet**: embodied AI — robots and drones that learn and adapt, not
just execute a fixed policy — is one of the biggest technology waves of
the next 10-20 years. The plan is not to build many robots. It's to build
**one real, transferable capability** — fast adaptation across
embodiments, tasks, and physical quirks the policy wasn't trained on
(domain randomization, sim-to-real robustness, the action-latency POMDP
work already underway here) — and let that one capability pay out four
ways: papers, a patent, a QIP-funded PhD, and eventually a company.

This ties directly to Milav's institutional timeline: advance admission
under the QIP scheme, a 60-day contact period in 2026, then a 3-year
deputation to SVNIT's EC department for the PhD itself.

**Staged plan:**
- **Phase 1 (Year 1 — contact period + PhD start)**: build the core
  adaptation mechanism on the cheapest platform (pendulum → SO-100 arm,
  per the Tier 5 roadmap below) as *reusable infrastructure*
  (`domain_randomization.py`, `control_bridge.py`, whatever the
  latency-fix architecture turns out to be) — not a one-off script tied
  to one robot.
- **Phase 2 (Years 1-2)**: prove the *same* mechanism transfers to a
  second, genuinely different embodiment (a drone — Tier 4) with minimal
  re-engineering. This cross-embodiment transfer, not "N robots built,"
  is the actual thesis-worthy claim and the patent claim.
- **Phase 3 (Years 2-3)**: teach it, deliberately, while the GTU faculty
  platform still exists — recruit a small student cohort via the
  existing SSIP grant structure (including Milav's sister, once her ICT
  diploma has taken her far enough to contribute) to actually run the
  toolkit. This is the real test of whether the method is IP (teachable,
  externalized into an artifact) or just tacit skill that only works in
  Milav's hands.
- **Phase 4 (Year 3, transition)**: formalize the company — sister as
  operating founder, the trained cohort as early staff, Milav as
  technical mentor rather than day-to-day operator. Deliberately
  structured this way to keep the government-service conduct-rule
  question clean; get that specific question answered by someone who
  knows the actual rules once this phase is close, not before.
- **Phase 5 (Year 4+)**: optionality, not a pre-commitment. Milav leaves
  the government job only if the company has real traction by then — the
  job is the fallback throughout this whole plan, never bet away up
  front.

The discipline that makes any of this real: verify stability and actual
transfer, don't just chase reward numbers or a single demo. Every
milestone in this file already gets checked this way — that habit *is*
the research training, not a separate step.

### Literature anchor for the action-latency thread (checked 2026-07-28)

Before treating the history-fix/oracle-fix findings above as novel, checked
the actual current literature — they aren't, and that recalibrates what's
actually left to do:

- **Time-in-State RL** (`nesl/Time-in-State-RL`, CoRL 2020) already showed
  exposing the *true* delay value as an extra observation fixes variable
  sensor/actuation delay - this is exactly our oracle-fix result, five
  years earlier. Same for `rmst/rlrd` ("Reinforcement Learning with Random
  Delays", ICLR 2020, DC/AC algorithm) - random/variable delay handling via
  augmented critics, code exists but looks stale (2020 gym/mujoco APIs,
  authors note the implementation itself was never optimized).
- **Alves Neto, "RL for Control Systems with Time Delays: A Comprehensive
  Survey"** (arXiv 2602.00399, Jan 2026) is the right lit-review anchor -
  categorizes the whole space into five families: (1) state augmentation/
  history (what we tried, confirmed insufficient alone), (2) recurrent
  policies with learned memory, (3) predictor/belief-based model-aware
  methods, (4) robust/domain-randomized training, (5) safe-RL with explicit
  constraints.
- The actual open frontier, per this survey and corroborated by recent
  papers still actively working the problem in 2026 - "Belief-Based
  Offline RL for Delay-Robust Policy Optimization" (arXiv 2506.00131, Jun
  2026), "Residual RL for Robot Teleoperation under Stochastic Delays"
  (arXiv 2605.15480) - is families (2) and (3): inferring *unknown*,
  time-varying delay from history/belief state, not being handed the
  ground-truth value. That's the real next experiment here, not another
  pass at history-length tuning.
- **The validation gap, not the algorithm, is the wedge.** NVIDIA's own
  official SO-101 sim-to-real pipeline (`isaac-sim/Sim-to-Real-SO-101-Workshop`)
  does domain randomization + teleop + GR00T VLA, but nothing found
  confirms it addresses actuation-latency variability specifically - and
  every delay-RL paper found above stops at synthetic sim benchmarks
  (HalfCheetah/Ant/DeepRacer), not real end-to-end hardware transfer on an
  affordable current-gen arm. A recurrent/belief-state delay-robust policy,
  actually validated on real SO-100/101 hardware, is the underserved,
  publishable, and patentable claim - not "we invented delay-awareness."

**Next concrete experiment**: implement a recurrent (GRU/LSTM) SAC policy
variant on the same rotary-pendulum diagnostic harness already used for
the history-fix/oracle-fix runs, testing whether learned memory closes the
gap those two left open - before moving to the SO-100 hardware phase with
whichever method wins as the thing being transferred.

## Roadmap (source of truth, last updated 2026-07-25)

Strategic direction, agreed with Milav: build broad foundational competency
across the standard range of RL-for-robotics environments, then specialize
toward real hardware. Physics-parameter domain randomization and a reusable
real-time control-loop harness are written once, generically
(`rlsim/domain_randomization.py`, `rlsim/control_bridge.py`), and reused
across every hardware-facing target rather than rebuilt per robot.

- **Tier 1 — classic control**: Pendulum (done, Milestone 1). Mountain Car
  (done - vanilla PPO failed the exploration problem, `--use-sde` fixed it,
  see Tier 1 section), Acrobot (done, see Tier 1 section).
- **Tier 2 — locomotion, increasing DOF**: Hopper (done), Walker2d (done),
  standalone HalfCheetah (plain PPO/SAC, not the MAML meta-learning
  wrapper used in Milestone 3), Ant (done via Milestone 6's baseline run),
  Humanoid, HumanoidStandup (done, the hard tier-2 item) - see Tier 2
  section for all of these.
- **Tier 3 — manipulation, increasing dexterity**: Reacher (done), Pusher
  (done), Metaworld beyond `reach-v3` (Milestone 4) — `pick-place-v3`,
  `door-open-v3`, `button-press-v3` (all done) — see Tier 3 section.
  Dexterous in-hand manipulation (`HandManipulateBlock-v1`) is the one
  genuinely open item: vanilla PPO flat failure, HER attempt in progress
  (2026-08-02) - see the dedicated section below.
- **Tier 4 — flight**: quadcopter attitude/hover control, a genuinely
  different control paradigm (continuous thrust/torque, unstable dynamics).
  Hover and waypoint-tracking both DONE (2026-07-25/26, see Tier 4 section
  below); now also the second embodiment in the action-latency
  cross-embodiment-transfer thread (2026-08-01/02, see that section) -
  this stale "a real gap" framing left in place until 2026-08-02 despite
  the section below already describing completed work; corrected once
  noticed rather than left to keep drifting.
- **Tier 5 — real-hardware targets**, resumed after Tiers 1-4, using
  everything learned from the broader curriculum:
  - *Stage 1, pendulum/cart-pole* (₹2,000-15,000): DIY rotary inverted
    pendulum (e.g. `ferrolho/rotary-inverted-pendulum` design), Arduino/
    ESP32 + DC motor + AS5600 or rotary encoder. Fastest path to a first
    real-hardware result — the RL problem is trivial, the value is
    entirely in exercising the sim-to-real pipeline end to end.
  - *Stage 2, arm manipulation* (₹15,000-40,000): SO-100/SO-101 (LeRobot
    ecosystem), MuJoCo sim community-supported
    (`lachlanhurst/so100-mujoco-sim`, `EE5108-DigitalTwins/lerobot_mujoco_sim`,
    official NVIDIA SO-101 sim-to-real tutorial). Metaworld's `reach-v3`
    work is a head start, not a direct transfer (different arm model).
  - *Stage 3, quadruped locomotion* (~₹250,000, one full SSIP grant):
    Unitree Go2 — confirmed `loco-mujoco` (already cloned, top-level)
    supports it natively via `GymnasiumWrapper`/`RLFactory`, verified
    working. Directly informed by the Milestone 6 transfer-failure finding
    — verify barrier-shaping-style gains actually transfer to this robot
    rather than assuming they will.
  - **Hardware purchases (all three stages) require Milav's explicit
    go-ahead before any money is spent** — flagged as decisions for him,
    never bought autonomously.
- **Tier 6 — frontier stretch work**, ongoing, not time-pressured: humanoid
  locomotion at the Unitree G1/H1 level of ambition, multi-agent/swarm
  coordination.

The milestones below predate this roadmap structure (numbered
chronologically) but their verified results stand as-is; new work is
tracked under the tiers above going forward.

## Milestone 0: GPU compute verified — DONE (2026-07-24)

Real GPU tensor op (not just `torch.cuda.is_available()`), with the
LD_PRELOAD fix (`rlsim/gpu_bootstrap.py`):

- Device: `AMD Radeon AI PRO R9700` (gfx1201)
- torch build: apt `python3-torch-rocm` 2.9.1+debian, confirmed
  `gfx1201` in `torch.cuda.get_arch_list()`
- 2048x2048 matmul, seed 42: `sum=-143709.59375`, `mean=-0.0343`,
  `std=45.268`, ~1.34ms/iter over 50 iterations
- Reproduced the documented failure mode first (`HIP error: invalid
  argument` on `x.to('cuda')` without the preload), then confirmed the fix
  resolves it — so this isn't a coincidental pass.

## Milestone 1: PPO on InvertedPendulum-v5 (MuJoCo-backed) — DONE (2026-07-25)

Run: `runs/ppo_invpend_run1/`, tensorboard: `runs/ppo_invpend_run1_1/`.
300,000 timesteps, 8 parallel envs (SubprocVecEnv), PPO (`MlpPolicy`),
`device='cuda'`, seed 0.

**Verified from `runs/ppo_invpend_run1/eval/evaluations.npz`** (10-episode
mean, deterministic eval, every 2000 steps — parsed directly with numpy, not
read off console output):

| timestep | mean eval reward |
|---|---|
| 2,000   | 22.3  |
| 22,000  | 94.2  |
| 42,000  | 107.9 |
| 62,000  | 167.3 |
| 82,000  | 510.4 |
| 92,000  | 1000.0 (max possible — episode length cap) |
| 302,000 | 1000.0 |

Full-curve checks actually run (not assumed):
- Every one of the 151 eval points inspected. 15 small early/mid-training
  dips (normal PPO noise, e.g. 121.1→99.0 at step 34k→36k), **zero** dips
  after first reaching max reward at step 92,000 — reward stays pinned at
  exactly 1000.0/1000.0 for the remaining 210,000 steps. This directly
  addresses the "improves then collapses" instability failure mode: it does
  not happen here.
- Cross-checked against the independent `rollout/ep_rew_mean` scalar
  (training-side, different aggregation than the eval callback) in the
  tensorboard event file — same story: 7.89 at step 8k rising to 1000.0 by
  end, no divergence between the two signals.
- `train/value_loss` dropped from ~13-29 (early) to ~0.001-0.002 (late) as
  the policy converged; `train/entropy_loss` moved from -1.39 to -0.92
  (mild exploration reduction, not policy collapse to a degenerate
  deterministic action).

**Caveat worth keeping**: SB3 warns that PPO with an `MlpPolicy` (small
network, tiny per-step batches) is "primarily intended to run on CPU" and
GPU utilization will be poor for this specific task size. This milestone
was about verifying the GPU path works correctly end-to-end for network
updates, not about GPU giving a speed advantage on a task this small — that
tradeoff will matter more once Milestone 2 has bigger networks and/or larger
rollout batches.

## Milestone 2: harder task (Ant-v5 or double pendulum) — SUPERSEDED, both done elsewhere (reconciled 2026-07-25)

This heading predates the curriculum-tier restructuring and was never
updated once the work it describes actually happened under a different
name - flagged by Milav as an apparent gap ("Acrobot NOT STARTED") that
turned out, on inspection, to already be closed. Reconciled here rather
than silently left stale a second time:

- **Double pendulum** = Acrobot-v1 (the classic actuated-double-pendulum
  swing-up task) - **DONE, verified**, see Tier 1 / classic control below
  (`runs/ppo_acrobot_run1/`, Q1 -148.8 → Q4 -84.0). Re-verified directly
  (2026-07-25) against the real `evaluations.npz`: last 5 eval means
  -81.0, -85.2, -78.9, -83.6, -79.0 - matches the documented numbers
  exactly, not a stale claim.
- **Ant-v5** = covered by Milestone 6's `baseline` run (vanilla PPO, no
  barrier shaping) and again by the Phase 2 ablation's own `baseline`
  condition (4 seeds) - see Milestone 6 and the Phase 2 section below.
  The prior, discarded session's Ant-v5 attempt (reward-collapse
  reliability problems) was never redone under this heading specifically,
  but has been superseded by these two independent, verified, working
  Ant-v5 results elsewhere in this document.

No new work needed under this heading - kept only as a pointer so a
future reader (or Milav) doesn't get the same false "not started"
impression from this file again.

## Milestone 3: reproduce tristandeleu/pytorch-maml-rl (MAML-RL) on HalfCheetahVel — DONE, with caveats (2026-07-25)

Goal for this milestone (per project decision): before attempting anything
from a paper description, prove we can reproduce an existing, known-working
GitHub repo on this hardware. Target: [tristandeleu/pytorch-maml-rl](https://github.com/tristandeleu/pytorch-maml-rl)
(commit `21d4ba1`, 2020-08-31), a PyTorch reproduction of Chelsea Finn's
original MAML-RL (ICML 2017). Cloned into `third_party/pytorch-maml-rl/`,
kept as close to upstream as possible — every change is marked in-code with
a `PORTED (2026-07-25)` or `ADDED (2026-07-25)` comment and summarized below.

### What had to change to run at all

This repo predates gymnasium and native MuJoCo bindings entirely (last
commit 2020, built against old `gym`+`mujoco-py`). None of this was
optional/stylistic — the old stack (`gym`+`mujoco-py`) does not install on
Python 3.14, so porting to gymnasium/native `mujoco` was the only path to
"runs on this machine" at all:

- `gym` → `gymnasium` throughout (registration, wrappers, spaces).
- `maml_rl/envs/mujoco/{half_cheetah,ant}.py`: rewritten to subclass
  gymnasium's native-MuJoCo-binding env classes (`self.data`/`self.model`
  instead of mujoco-py's `self.sim.data`), 5-tuple `step()`
  (terminated/truncated) instead of the old 4-tuple, explicit
  `observation_space` re-derivation (base class sizes it from its own
  default `_get_obs`, which these subclasses override), explicit
  `EzPickle.__init__` re-calls with each subclass's own actual constructor
  args (needed for `spawn` to correctly reconstruct these envs in worker
  processes — the base class's own EzPickle call captured the wrong args).
  Old rendering code (`viewer_setup`/`render`) dropped — unused by training,
  depended on the removed mujoco-py viewer API.
- `maml_rl/envs/utils/sync_vector_env.py`: rewritten as a small standalone
  class rather than subclassing gymnasium's `SyncVectorEnv`, which now
  auto-resets sub-envs the moment they're done — incompatible with this
  codebase's "skip already-done envs, build variable-length episodes"
  batching scheme.
- `asyncio.get_event_loop()` no longer auto-creates a loop in the main
  thread on Python 3.14 — added an explicit `new_event_loop()` fallback.
- Multiprocessing start method forced to `spawn` (`train.py`). Python's own
  Linux default moved off `fork`, but more importantly: PyTorch refuses to
  let a *forked* child touch CUDA/HIP once the *parent* has touched it even
  once (`torch.cuda.is_available()` counts) — fatal for `--use-cuda` workers
  under `fork`. `spawn` requires everything crossing the process boundary to
  be picklable, which is what forced the EzPickle fix above.
- Several CPU/GPU device-placement bugs in `baseline.py`, `episode.py`,
  `utils/torch_utils.py` (`torch.arange`/`torch.zeros`/`torch.as_tensor`
  default to CPU; mixed with GPU-resident tensors once `--use-cuda` was
  used) — these only ever surface with GPU sampling, exactly why upstream's
  own README hedges "Using CPU is encouraged."
- `torch.lstsq` (used in `LinearFeatureBaseline.fit`) was removed from
  PyTorch; its replacement `torch.linalg.lstsq` requires MAGMA, which this
  apt ROCm torch build wasn't compiled with. The resulting `RuntimeError`
  was being silently swallowed by the fit loop's broad `except RuntimeError`
  (retried 5x against an error that doesn't depend on `reg_coeff`, always
  ending in a generic "not full-rank" message that masked the real cause).
  Fixed by switching to `torch.linalg.solve` — actually the mathematically
  correct tool here too, since `XT_X + reg_coeff*I` is square by
  construction, and it doesn't need MAGMA.
- Added `metrics.jsonl` logging to `train.py` — upstream computes
  `train_returns`/`valid_returns` per batch but never persists them (its own
  docstring says so); needed this to independently verify a real curve
  rather than eyeballing the tqdm bar.

### A real stall, found and fixed before trusting any result

First full 500-batch run (`--use-cuda`, 11 spawned workers all doing GPU
sampling) silently hung solid at batch 67/500 for 50+ minutes — one of the
11 worker processes pegged at ~95% CPU with zero progress while the other 10
sat idle, main process CPU time still climbing the whole time (looked
"running", wasn't). A bounded (150s/728-trial) CPU-only stress test of the
identical rollout code found zero hangs or NaNs, pointing at GPU
multi-process contention (11 separate processes each opening their own
HIP context and hitting the GPU concurrently) rather than an algorithmic
bug — not something worth chasing at the ROCm driver level for this project.

Fix: split sampler device from meta-learner device
(`train.py --sampler-cuda`, default off — sampler workers stay CPU-only,
matching upstream's own "CPU encouraged" guidance and the pendulum
milestone's SB3 finding that GPU is a net negative for small-model,
small-batch inference anyway). The actual network update (`MAMLTRPO.step`,
the real TRPO meta-gradient computation) still runs on `--use-cuda`'s
device, in the single main process, where GPU use has been stable across
every run. Required adding `BatchEpisodes.to(device)` since episodes now
cross a CPU→GPU boundary between worker and meta-learner. Also added
`scripts/train_maml_watchdog.sh`, which kills the run and reports if
`metrics.jsonl` stalls for >180s — so a repeat of this can't silently burn
another hour unnoticed.

### Verified results

Run: `runs/maml_halfcheetah_vel_run2/`, exact upstream config
(`configs/maml/halfcheetah-vel.yaml`, unmodified): 500 batches,
meta-batch-size 40, fast-batch-size 20, `fast-lr=0.1`, `max-kl=1e-2`, seed 1.
All numbers below parsed directly from `metrics.jsonl`, not the tqdm output.

**Fast-adaptation gap (valid_return_mean − train_return_mean)** — the
core MAML signal (does one gradient step of task-specific adaptation help?):
consistently **+0.42**, stable across the entire run (mean of first 50
batches: +0.418; last 50: +0.418). Adaptation is genuinely happening and
isn't degrading — but this gap itself doesn't grow over the 500 batches,
i.e. no visible sign that the *meta*-learned initialization is getting
better at fast-adapting over training.

**Aggregate return level**: does **not** show a clear improving trend over
500 batches — stays noisy, roughly flat around −100 to −105
(`valid_return_mean`: mean of first 50 batches −100.39, mean of last 50
batches −102.06; min −137.35 at batch 102, max −75.14 at batch 197). This is
reported honestly, not spun — unlike the pendulum milestone's clean
monotonic climb to a ceiling, this run does not demonstrate visible
meta-training progress at these exact hyperparameters/500-batch budget. Open
question for later: is 500 batches simply not enough at this `fast-lr`/
`max-kl`, does the shipped config target a different number of batches than
what's in the YAML's `num-batches: 500`, or is there still something to find
here? Not resolved — flagged honestly rather than glossed over.

**`loss_after` numerical explosions — investigated, not a porting bug**:
27% of batches (135/500) show `loss_after` many orders of magnitude outside
a sane range (e.g. `-12386820.0`, `-3.97e+24`, one `-inf`), starting at batch
135 and continuing to the last batch. Root-caused, not just noted:
- Confirmed via `git diff` against the pristine upstream clone that every
  line touched in `maml_trpo.py`, `episode.py`, `baseline.py`,
  `torch_utils.py` is a device-placement or deprecated-API fix — the actual
  loss/advantage/GAE/normal-equations math is byte-identical to upstream.
  This is **not** something introduced by porting.
- Mechanism: TRPO's line search uses an *unclipped* importance-sampling
  ratio `exp(log_pi_new(a) - log_pi_old(a))` (see `surrogate_loss` in
  `maml_trpo.py`). As the policy's action-distribution std narrows with
  training (normal, expected convergence behavior), the same raw action
  deviation corresponds to a larger standardized log-probability gap,
  making the ratio increasingly prone to numerical blowup for outlier
  trajectories — a known theoretical weakness of vanilla TRPO vs. PPO's
  clipped objective (PPO exists partly *because* of this). This explains
  the onset timing (batch ~135, once std has shrunk some) and why it never
  happens at batch 0.
- Checked whether this is silently corrupting training, not just assumed
  benign: compared `valid_return_mean` immediately before vs. after each of
  the 134 anomalous batches with a following batch. 64 regressed after, 70
  improved/held — split roughly at chance, and the **mean delta after
  anomalous batches (+0.054) is not worse than the mean delta across all
  consecutive batch pairs in the run (−0.003)**. No evidence these
  numerically-exploded "accepts" are disproportionately harming subsequent
  performance; the accepted parameter step itself stays KL-bounded regardless
  of how large the pre-acceptance surrogate-loss number reads.
- Gap in the code, worth naming: the `line_search_failed` flag I added does
  **not** catch this — these steps satisfy the literal `improve < 0 and kl <
  max_kl` acceptance condition, they just do so via an exploded, not a
  genuine, "improvement" value. Left as-is: fixing it would mean adopting a
  PPO-style clipped surrogate, which is a real algorithmic change beyond the
  scope of "faithfully reproduce this specific repo."

### Honest bottom line for this milestone

The infrastructure goal is met: this specific known-working repo now runs
end-to-end on this hardware, 500 batches, no crashes, no silent hangs (after
the watchdog fix), real GPU compute verified for the actual network update,
fast-adaptation demonstrably has a small positive effect throughout. The
*modeling* goal — a clearly improving meta-training curve — is **not**
demonstrated by this particular run, and that's reported as-is rather than
buried. This is now the validated infrastructure baseline the task's own
plan calls for before attempting paper-specific numbers; whether the flat
curve is a hyperparameter/budget issue or something deeper is open follow-up
work, not resolved here.

### Follow-up: is the loss_after explosion actually causing the flat curve? — Ruled out (2026-07-25)

Tested directly rather than left as speculation. Two experiments, both run
to completion and independently verified from `metrics.jsonl` (not assumed):

**1. Second-seed sanity check** (`runs/maml_halfcheetah_vel_seed2/`, seed=2,
unclipped, otherwise identical config): confirms the flat curve is
systematic, not one-seed noise. Quartile means: -101.9, -101.1, -100.4,
-101.3 — same flat band as seed 1. The loss_after anomaly also reproduces
(37.2%, 186/500 batches, starting even earlier at batch 76 vs. ~135 for
seed 1) — both the flatness and the numerical quirk are real, repeatable
properties of this setup, not a fluke of one run.

**2. Clip the TRPO importance ratio** (PPO-style, `torch.clamp(ratio, 0.8,
1.2)` in `maml_trpo.py`'s `surrogate_loss` — an explicit **experiment**, not
a faithfulness-preserving port, marked as such in-code): same seed as the
original run (seed=1) for a direct comparison.

- Anomaly rate: **0.0%** (0/500 batches). `loss_after` now stays in a sane,
  bounded range (`-0.0118` to `-0.0000012`) for the entire run — the
  numerical explosion is completely gone, confirming the clip works exactly
  as intended.
- Reward curve: **unchanged**. Quartile means -102.3, -102.8, -102.0,
  -104.2 — statistically indistinguishable from both the unclipped seed-1
  and seed-2 runs, still flat. Adaptation gap also unchanged (0.433 → 0.423,
  same small stable positive value as the unclipped runs).

**Conclusion: the loss_after numerical explosion is ruled out as the cause
of the flat curve.** It's a real, reproducible, now-well-understood
numerical artifact of unclipped TRPO (see Milestone 3 above for the
mechanism), but eliminating it entirely changes nothing about the actual
training dynamics. The flat curve has some other cause — hyperparameters,
batch budget, or something more fundamental in the setup.

### Follow-up: upstream issue tracker + 2D navigation infrastructure sanity check (2026-07-25)

**1. Checked `tristandeleu/pytorch-maml-rl`'s own issue tracker (`gh issue
list`, then read the relevant ones in full)** — this is a known,
independently-reported issue, not something specific to our port:

- **Issue #61** (still open): another user reports `train_returns` and
  `valid_returns` nearly equal (difference always below 1) specifically on
  **halfcheetah-vel and halfcheetah-dir**, tried `fast-lr` in
  {0.1, 0.01, 0.001, 10} and 1000 batches — nothing fixed it. Directly
  matches our finding (adaptation gap ~0.42, flat curve), independently.
- **Issue #57** — the repo author (tristandeleu) responds directly:
  *"The code did change significantly between the version we used in the
  paper and the current version (the paper was written on a very early
  version of the code, which probably got lost in the many refactoring we
  did even prior to open-sourcing the code) ... I don't know if the
  results should still hold with this version (I thought they would)."*
  This is about bandit tasks specifically, but it's a direct admission
  that the current public code's fidelity to the paper's actual reported
  numbers is uncertain, project-wide.
- **Issue #66** — multiple independent users (three, across different
  years) hit the exact same "stuck at 0%, waiting on valid_futures"
  multiprocessing hang we diagnosed and fixed ourselves (different root
  cause on our end — GPU multi-process contention rather than the asyncio/
  fork issue — but the same *class* of "this repo's async plumbing hangs
  and nobody's fixed it upstream" problem).
- **Issue #72** — another user independently found and worked around the
  same `torch.lstsq` removal we hit, with a very similar fix.
- **Issue #45** (worth the caveat) — the author says HalfCheetahVel and
  AntGoal "work well" in his experience, contrasting with AntVel. This
  doesn't contradict #61 directly since "works well" isn't defined against
  the same metric we and #61 are reporting (absolute reward trend /
  train-valid gap) — flagged as a nuance, not a resolution.

**2. Sanity-checked the MAML/TRPO infrastructure itself on 2D point
navigation** (`configs/maml/2d-navigation.yaml`, the simplest task from the
original paper) — needed a small port first: `maml_rl/envs/navigation.py`
still imported legacy `gym` (skipped earlier since HalfCheetahVel didn't
need it). Ported the same way as everything else (`gym`→`gymnasium`,
4-tuple→5-tuple step/reset); it's a small, self-contained, non-MuJoCo file,
verified working standalone before running the full 500-batch job.

Result, parsed from `metrics.jsonl` (`runs/maml_2dnav_run1/`):

- **The absolute reward curve is flat here too**: -140.5 across every
  quartile and every 50-batch rolling window, min -151.4, max -128.5 — no
  visible trend across 500 batches, the same pattern as halfcheetah-vel.
- **But the fast-adaptation gap is large and meaningful**: +22.7 (first 50
  batches) vs. +22.5 (last 50 batches) — one gradient step of task-specific
  adaptation produces a big, real, stable improvement from train to valid
  return. This is qualitatively different from halfcheetah-vel's ~0.42 gap
  and directly answers the diagnostic question: **inner-loop fast
  adaptation genuinely works** in this MAML/TRPO implementation — it's not
  a broken mechanism. 0.0% loss_after anomalies here too (consistent with
  already having ruled that out as the flat-curve's cause).

**Conclusion**: the flat *absolute* reward curve is a real, reproducible
property that shows up across at least two very different tasks
(HalfCheetahVel and 2D navigation) in this specific, publicly-released
implementation — independently corroborated by another user's report on
GitHub, and indirectly acknowledged by the repo's own author as a possible
consequence of refactoring that happened before open-sourcing. The
MAML/TRPO *mechanics* are confirmed sound (adaptation demonstrably works,
sometimes strongly). What doesn't happen, at least at these hyperparameters
and this training budget, is the *meta*-level curve (getting better at fast-
adapting *over the course of* meta-training) showing visible improvement.
This is now a well-evidenced, appropriately-scoped conclusion rather than
an open question — not something to keep chasing further without a new,
specific hypothesis.

## Milestone 4: Metaworld reach-v3 (Sawyer arm manipulation) — DONE (2026-07-25)

Goal: get a second, actively-maintained reference repo running (per project
plan: Metaworld or loco-mujoco next, both meant to run natively on our
stack). Chose Metaworld over loco-mujoco since it's PyTorch/gymnasium-based
(loco-mujoco is JAX-based — new framework, unverified JAX+ROCm story, bigger
separate lift better done on its own).

### A real blocker, found and fixed properly

Metaworld's `pyproject.toml` (`/home/milav/code/Metaworld`, kept top-level
per its own size) hard-requires `python >= 3.10, < 3.14` and pins
`mujoco==3.3.0` exactly — our system Python is 3.14.4, and **mujoco only
ships `cp314` wheels from 3.8.0 onward**, so `mujoco==3.3.0` can't even be
installed on this Python regardless of Metaworld's own version gate. No
Python 3.10-3.13 is available on this system (not installed, not in apt).

Checked with the user before proceeding (real tradeoff, not a call to make
silently): relaxed `requires-python` to `<3.15` and the mujoco pin to
`>=3.3.0` in Metaworld's own `pyproject.toml` (committed there directly,
commit `e6bc056` — it has its own git history/remote, so patches live as a
real commit against upstream rather than buried comments). Then verified
empirically rather than assumed: `reach-v3`, `pick-place-v3`,
`door-open-v3`, `button-press-v3` all create/reset/step correctly against
mujoco 3.10.0 with **zero code changes** needed — Metaworld's own MuJoCo
usage turned out to already be forward-compatible. Installed straight into
the existing rl-sim venv (no separate venv needed — gymnasium 1.3.0 and
mujoco 3.10.0 already satisfied the relaxed constraints).

### A real methodological bug, found by not trusting the reward curve alone

First training run (`rlsim/train_metaworld_reach.py`, PPO, 8 parallel envs,
500k timesteps, `device='cuda'`) showed a clean, genuinely-improving reward
curve (`runs/ppo_metaworld_reach_run1/eval/evaluations.npz`: 679 → 4834
across training, steady quartile growth 2795→3494→4067→4412, no late
collapse). Reward alone said "done." Checked actual task success rate
anyway (Metaworld's dense reward gives partial credit for getting closer,
which doesn't necessarily mean the arm reaches the goal) — **only 40%**
(12/30 eval episodes with randomly sampled goals).

Root-caused rather than shrugged off: each of the 8 parallel training envs
called `env.set_task(random.choice(mt1.train_tasks))` once at construction
and never again — meaning each env trained on a single frozen goal position
for the entire 500k steps (8 goals total, out of 50 in `mt1.train_tasks`),
while eval sampled from all 50. The reward curve was real, but it reflected
memorizing ~8 fixed goals, not learning a policy that generalizes across
Metaworld's goal distribution.

Fixed with a `RandomTaskOnReset` wrapper (`rlsim/train_metaworld_reach.py`)
that resamples the goal from `train_tasks` on every `reset()`, matching
Metaworld's intended MT1 training protocol. Retrained from scratch
(`runs/ppo_metaworld_reach_run2/`): reward curve shows the same healthy
shape (701 → 4812, quartile growth 2399→3024→3997→4700, last-10 eval points
tight and stable at 4683-4812, no collapse) — **and this time, 50/50 (100%)
task success across a fresh 50-episode eval with randomly sampled goals.**

### Honest bottom line for this milestone

Both the infrastructure goal (actively-maintained repo running natively,
verified via real code testing not just install success) and the modeling
goal (genuinely improving reward curve, verified against a meaningful
task-success metric rather than reward alone) are met here — the strongest
verification of any milestone so far, specifically because the reward-curve
check alone was *not* trusted and a second, more meaningful metric caught a
real bug before it could be reported as a false success.

## Milestone 6: reimplement barrier_shaping's reward-shaping technique on Ant-v5 — DONE, technique correctly reproduced, exposes a real transfer failure (2026-07-25)

`references/rl-locomotion-cbf` (queued after Metaworld) turned out to be a
non-functional scaffold, not real research code: its `QuadrupedEnv` robot
is a single jointless box, `_apply_action()` is a literal documented no-op,
joint observations are hardcoded zeros, and `generate_code.py` is a
549-line generator templating the whole repo as strings, with a single-
commit, single-timestamp git history. The README's claimed results (99%
safety rate, zero falls) could not have come from running this code as it
exists. Confirmed with the user and skipped rather than sinking more time
into porting something that can't produce real results — moved straight to
`references/barrier_shaping` (Safe-RL-IISc, ICRA 2024) instead, per the
original plan's fallback.

`barrier_shaping` itself is IsaacGym-locked (CUDA-only PhysX pipeline, no
path on this AMD GPU) — not run, **read**. Found the actual technique in
`env/anymal.py`'s `compute_anymal_reward` (the `use_bf` config path used
for Anymal/Arm, notably *not* used in `ant.py`'s own reward there):

- Per-joint barrier function `B(pos) = 1 - exp(β(pos-h)) - exp(β(l-pos))`
  for joint limits `[l, h]` — ≈1 well inside the limits, collapses near
  either bound.
- Its time-derivative `Ḃ(pos, vel) = β·vel·(exp(β(l-pos)) - exp(β(pos-h)))`
  — positive when velocity points away from whichever bound is closer.
- Shaping reward `rew_bf = A · Σ_joints(B + Ḃ)`, added to the task reward.
  This is exactly the standard CBF forward-invariance condition
  `Ḃ + α·B ≥ 0` (α folded into using the same gain `A` on both terms),
  used as a **soft reward signal** the policy learns from rather than a
  hard QP safety filter applied at inference time — the contrast with
  `rl-locomotion-cbf`'s (non-functional) safety-filter framing is exactly
  the point of this paper. Upstream's own gains: `A=0.1269`, `β=11`.

Reimplemented as a generic `gymnasium.Wrapper`
(`rlsim/barrier_shaping.py`, `BarrierShapingWrapper`) that auto-detects
actuated joint limits from `model.jnt_range` (skipping the free/root
joint) and adds the shaping term to any MuJoCo env's reward — applied to
`Ant-v5` since it's a legged robot with real joint limits, unlike the
paper's own Ant config which doesn't use this technique. Trained two PPO
runs, same seed/hyperparameters, 1M timesteps each, differing only in
whether `BarrierShapingWrapper` wraps the training env (`eval_env` always
scores on **plain** Ant-v5 reward for both, so the comparison is apples-
to-apples on the actual task):

| | `mean first 25%` | `second 25%` | `third 25%` | `last 25%` | last-10 eval range |
|---|---|---|---|---|---|
| baseline | 611 | 203 | 393 | **827** | 792 – 1098 |
| bf-shaped | 933 | 244 | **-34** | **-86** | **-157 – -50** |

**Both curves dip mid-training (a known Ant/PPO pattern — early alive-bonus
reward before the policy learns to move, then a rocky learning phase)**;
the baseline recovers cleanly, the bf-shaped run does not — it keeps
declining into consistently negative *actual task* reward through the
back half of training, even though its raw training-side reward (task +
`rew_bf`, what PPO actually optimizes) climbs to ~2000 by the end
(`rollout/ep_rew_mean`, tensorboard) vs. baseline's ~360-395. Investigated
why rather than just reporting the number:

- Theoretical max of the `B` term alone (all 8 joints perfectly centered,
  zero velocity) is `A × 8 ≈ 1.02`. Actual per-step `rew_bf` from the
  trained bf policy spikes to 20-180+ repeatedly — an order of magnitude
  beyond what `B` alone could ever contribute, meaning the `Ḃ` (velocity-
  direction) term is what's dominating.
- Checked the trained bf policy's actual actions: 2 of 8 action dimensions
  show `std ≈ 1.0` (near the full `[-1,1]` range) with **16 sign changes
  in 50 steps** — high-frequency jitter, not a walking gait. This is a
  reward hack: `Ḃ` rewards "velocity pointing away from whichever bound is
  closer" every single step, which rapid oscillation near a joint's limits
  can farm continuously regardless of whether it produces forward motion,
  since it doesn't require ever completing a real gait cycle.

**Honest conclusion**: the *technique itself* is correctly reproduced — the
formula matches upstream exactly (verified by direct code reading, not
assumption), and it behaves exactly as designed on a per-step basis. What
this reimplementation actually demonstrates is a **transfer failure**: the
gains (`A=0.1269`, `β=11`) were tuned by the original authors for ANYmal's
specific joint configuration and reward scale. Naively carrying those same
constants over to Ant-v5, without re-tuning `A`/`β` relative to Ant's own
task-reward magnitude, lets the shaping term dominate the total reward and
teaches the policy to farm `Ḃ` via joint jitter instead of learning to
walk — a real, mechanistically-understood failure mode, not a bug in the
reimplementation, and a genuinely useful finding about why reward-shaping
gains don't transfer across environments for free.

## Curriculum: Tiers 1-4 (in progress, 2026-07-25)

Per the Roadmap above. Generic reusable trainer: `rlsim/train_gym_env.py`
(any registered gymnasium env-id, PPO, GPU, tensorboard, eval callback) —
used for everything below except Metaworld tasks (their own `MT1`/task
API, `rlsim/train_metaworld_reach.py`, generalized with `--task-name`).

### Tier 1: classic control

- **Acrobot-v1** — DONE, verified. Clean, genuine improvement:
  Q1 -148.8 → Q2 -85.0 → Q3 -86.7 → Q4 -84.0 (`runs/ppo_acrobot_run1/`).
  Started near the -500 episode-length cap (never swinging up), converged
  to reliably solving in ~78-91 steps. Last 10 eval points tight and
  stable, no late collapse.
- **MountainCarContinuous-v0** — run completed, but **did not solve the
  task** — reported honestly rather than checked off. Every single eval
  episode across the full 300k-step run (`runs/ppo_mountaincar_run1/`,
  55 eval points) ran the full 999-step cap (`ep_lengths.min() == 999`,
  zero episodes terminating early) with reward pinned near 0
  (`results.max() == -0.0`). This is the classic, well-documented
  MountainCarContinuous exploration failure: vanilla PPO's per-step
  independent Gaussian action noise averages out to near-zero net
  displacement, so the policy converges to "do nothing" (avoiding the
  small quadratic action-cost penalty) rather than ever discovering the
  "reverse first to build momentum, then accelerate forward" strategy
  needed to reach the flag — a real, instructive lesson about exploration
  in sparse-reward, momentum-building tasks, exactly matching this tier's
  stated purpose, not a bug in the setup. **Follow-up: `--use-sde`
  (state-dependent exploration, correlated-in-time action noise instead of
  independent per-step Gaussian noise) genuinely fixes it** — added as an
  option to `train_gym_env.py`, rerun on the same task/budget
  (`runs/ppo_mountaincar_sde_run1/`, 60 eval points): episode length stays
  pinned at 999 (never solving) through step ~65k, same as the vanilla run
  — then starting around step 80-95k, episode length drops well below 999
  (down to 172 at best) and reward climbs to the 49-81 range across most of
  the remaining evals, matching this task's known "solved" reward band
  (+100 goal bonus minus small per-step action costs). Genuine confirmation,
  not assumed: `ep_lengths.min() == 172` and `(ep_lengths < 999).any() ==
  True` directly show episodes now actually terminating early because the
  goal is reached, not just a reward-scale artifact. A clean, complete
  Tier-1 exploration-strategy lesson: vanilla PPO fails this task, SDE
  fixes it, and both claims are backed by real per-episode data, not just
  the mean reward number.

### Tier 2: locomotion

- **Walker2d-v5** — DONE, verified (full 1M-step run, 201 eval points).
  Clean, strong improvement: Q1 272 → Q2 319 → Q3 508 → Q4 657, last 5
  eval points tight at 693-702 (max 706) (`runs/ppo_walker2d_run1/`). No
  collapse, converges cleanly.
- **Hopper-v5** — DONE, verified (full 1M-step run, 201 eval points).
  Clean, strong improvement: Q1 387 → Q2 1042 → Q3 2396 → Q4 2884, last 5
  eval points 3516-3533 — well past the ~3000 reward level Hopper is
  generally considered solved at (`runs/ppo_hopper_run1/`). No collapse.
- **HalfCheetah-v5 (standalone PPO, not the MAML meta-learning wrapper)**
  — DONE, verified (full 1M-step run, 201 eval points). Clean, strong
  improvement: Q1 174 → Q2 605 → Q3 860 → Q4 1155, last 5 eval points
  1199-1260 (`runs/ppo_halfcheetah_standalone_run1/`). No collapse. Worth
  the explicit contrast: Milestone 3 only ever trained HalfCheetah through
  MAML's meta-learning wrapper (`HalfCheetahVel-v2`, a different,
  velocity-tracking reward); this is the first plain single-task PPO pass
  on the standard `HalfCheetah-v5` forward-locomotion reward.
- **Ant-v5** — already covered by Milestone 6's `baseline` run (vanilla
  PPO, no barrier shaping): recovers to ~950-1080 eval reward by 1M steps.
  Not repeated here.
- **Humanoid-v5** — DONE, verified (2M-step run, 401 eval points). Genuine
  but modest improvement, appropriately so given this is a notoriously
  hard task even at much larger budgets: Q1 297 → Q2 352 → Q3 410 → Q4
  453, last 5 eval points noisy in the 414-508 range
  (`runs/ppo_humanoid_run1/`). Real, positive signal — not a saturated
  solution, and not claimed as one.
- **HumanoidStandup-v5** — DONE, verified (2M-step run, 401 eval points).
  Genuine, strong improvement: Q1 65,218 → Q2 71,395 → Q3 87,271 → Q4
  98,170, last 10 eval points noisy but clearly higher (92k-106k, max
  106,870) (`runs/ppo_humanoidstandup_run1/`). Real, positive learning
  signal on the other deliberately-hard tier-2 item — Tier 2 complete.

### Humanoid deepening: PPO vs. SAC, and what actually makes it hard (2026-07-25/26)

Strategic follow-up per Milav: a "verified-stable PPO/SAC bipedal
standing/locomotion baseline" is foundational for the eventual real-humanoid
ambition (Tier 6), not just curriculum-filling — worth pushing past the
"modest but real" PPO baselines above. Added SAC support to
`rlsim/train_gym_env.py` (`--algo sac`, off-policy replay-buffer training,
`ent_coef="auto"` by default rather than PPO's fixed coefficient) and ran
both tasks at the same 2M-timestep budget as the existing PPO runs, for a
direct, same-budget comparison.

| task | algo | Q1→Q4 reward | last-10 range | max |
|---|---|---|---|---|
| Humanoid-v5 | PPO | 297→453 | 414-508 | ~530 |
| Humanoid-v5 | **SAC** | 1111→4915 | 4887-5979 | **6165** |
| HumanoidStandup-v5 | PPO | 65,218→98,170 | 92k-106k | 106,870 |
| HumanoidStandup-v5 | **SAC** | 118,783→144,368 | 142k-151.6k | **153,599** |

SAC (`runs/sac_humanoid_run1/`, `runs/sac_humanoidstandup_run1/`)
dramatically outperforms PPO on **both** tasks at the identical budget —
Humanoid-v5's reward is >10x higher, and critically, **episode length
stays at exactly 1000 (the max) with zero variance across the last 10
evals** — the SAC policy is not falling, a qualitatively different,
genuinely stable result vs. PPO's still-real-but-modest plateau.

**What actually makes Humanoid harder than Ant/Hopper** (concrete,
checked, not asserted): action-space dimensionality, verified directly
via `model.nu` — **Ant-v5: 8 actuators, Hopper-v5: 3, Humanoid-v5: 17**
(~2x Ant's, ~5.7x Hopper's). Two further, task-structural reasons, not
just "more numbers":
- **Balance margin**: Ant's 4-leg base and Hopper's single-leg-but-forgiving
  reward structure both tolerate a wide range of joint configurations
  without falling; Humanoid balances a comparatively high center of mass
  on two legs, where PPO's on-policy exploration noise more easily produces
  a fall (episode-ending) before any useful gradient about *later*, stable
  behavior is ever collected.
- **Sample-efficiency mismatch at a fixed budget**: PPO is on-policy
  (discards data after each update); at a FIXED 2M-step budget, this
  matters far more in Humanoid's 17-dim action space (much more of the
  space to cover per unit of experience) than in Ant's 8-dim or Hopper's
  3-dim spaces. SAC's replay buffer reuses every transition for many
  gradient updates, which is why its advantage over PPO is large
  specifically on Humanoid and comparatively much smaller-to-nonexistent
  on the already-solved lower-dimensional tasks (Hopper/Walker2d/Ant were
  never revisited with SAC since PPO already converges cleanly there -
  no gap to close).

This same PPO-struggles/SAC-solves pattern was independently reproduced
the same day on a completely different task (the rotary pendulum
swing-up, see Tier 5/Stage 1 below) - not a one-off result specific to
Humanoid's dynamics.

### Tier 3: manipulation

- **Reacher-v5** — DONE, verified. Q1 -29.7 → Q2 -55.0 (dip) → Q3 -25.5 →
  Q4 -8.9, last 10 eval points tight at -7.6 to -9.1
  (`runs/ppo_reacher_run1/`). Healthy mid-training dip-then-recover
  pattern, converges to accurate, stable reaching.
- **Pusher-v5** — DONE, verified. Q1 -50.0 → Q2 -36.2 → Q3 -34.6 → Q4
  -31.7, last 5 eval points -29.0 to -31.5 (`runs/ppo_pusher_run1/`).
  Genuine improvement, stable at the end.
- **Metaworld beyond reach-v3**, all using the same per-episode
  goal-resampling wrapper Milestone 4 found was necessary (applied from
  the start here, not discovered the hard way again per task):
  - **`door-open-v3`** — reward genuinely improves (Q1 508 → Q2 546 → Q3
    926 → Q4 1190, last 5 eval points 1108-1478,
    `runs/ppo_metaworld_dooropen_run1/`) — **but actual task success is
    0% (0/30) across a fresh eval with randomly sampled goals**, checked
    the same way as reach-v3's 40%→100% story. Confirmed this isn't a
    regression of the reach-v3 bug (the resampling wrapper is applied
    correctly here from the start). Genuine, honest finding instead: this
    task is harder than reach-v3 — Metaworld's dense reward gives credit
    for approaching/touching the door handle, which a policy can improve
    on steadily without ever crossing the actual "door opened past X°"
    success threshold. 500k timesteps of vanilla PPO wasn't enough to get
    there on this specific manipulation task, unlike reach-v3. Not
    "fixed" here — reported as a real result and a candidate for a longer
    training budget or better hyperparameters as follow-up work, not
    papered over.
  - **`pick-place-v3`** — same pattern, independently confirmed: reward
    climbs (Q1 20.8 → Q2 37.4 → Q3 56.9 → Q4 121, noisy — last 5 eval
    points 24-46, well below the Q4 average, which was pulled up by one
    486 spike, not a clean convergence) but **actual success is 3.3%
    (1/30)** on a fresh randomly-sampled-goal eval
    (`runs/ppo_metaworld_pickplace_run1/`). Consistent with `door-open-v3`:
    two out of three harder Metaworld tasks tried so far genuinely need
    more than 500-800k timesteps of vanilla PPO to reliably solve, unlike
    `reach-v3`'s clean 100%. A real, useful pattern across this tier, not
    two unrelated one-off misses.
  - **`button-press-v3`** — the third data point, and the most striking
    one: this run shows a *much* cleaner, stronger-looking reward climb
    than the other two (Q1 603 → Q2 1050 → Q3 948 → Q4 1734, last 5 eval
    points 2451-3160, genuinely climbing, not noisy-then-flat) — the kind
    of curve that would look like a clear success if reward were trusted
    alone. **Actual success rate: 6.7% (2/30)**
    (`runs/ppo_metaworld_buttonpress_run1/`) — still low, only marginally
    better than `pick-place-v3`'s 3.3% and `door-open-v3`'s 0%, despite the
    visibly stronger reward curve. This is the strongest version of the
    lesson yet: reward trajectory *shape* (clean vs. noisy, climbing vs.
    flat) is **not even a loose proxy** for actual task success on these
    harder Metaworld tasks at this training budget — the only way to know
    is to check success directly, every time, which is exactly why this
    project's standing rule is to never report a manipulation result
    without it.
- **Dexterous manipulation** (`HandManipulateBlock-v1`, gymnasium-robotics)
  — Dict observation space (`observation`/`achieved_goal`/`desired_goal`),
  needed SB3's `MultiInputPolicy` instead of `MlpPolicy` (added as a
  `--policy` flag to `train_gym_env.py`, along with registering
  `gymnasium_robotics` inside the trainer for the same reason
  `gym_pybullet_drones` needed it — `SubprocVecEnv` workers only see
  registrations that happen inside the reimported module). Sparse -1-per-
  step-until-success reward (no dense shaping at all) — SB3 tracks
  `success_rate` natively for this env type. **Run completed
  (`runs/ppo_handblock_run1/`) — did not learn at all.** `mean_reward`
  sat at exactly -100 (the -1-per-step floor for a 100-step episode) and
  `success_rate` at exactly 0.0 for the *entire* 2M-timestep run — every
  single logged value, not a late plateau after some early progress.
  Reported honestly as a real, unsurprising result rather than omitted:
  vanilla PPO with no dense reward shaping essentially never stumbles
  into a full in-hand block reorientation by chance in a 20-DOF action
  space, which is exactly the scenario Hindsight Experience Replay (HER)
  was designed for — this env's own sparse reward is a known hard case
  for on-policy methods without it. Genuinely the hardest item in this
  tier, exactly as flagged going in; follow-up (HER, or switching to one
  of this same package's dense-reward variants) is future work, not
  attempted here given this tier's explicit "if time allows" priority.

### Dexterous manipulation follow-up: HER (2026-08-02)

Picked up the flagged follow-up rather than a 7th variant of the
quadcopter physics-DR question (see the action-latency section above) -
a real, previously-identified, never-attempted gap rather than another
escalation on an already-expensive question. Added `--use-her` to
`rlsim/train_gym_env.py` (SB3's `HerReplayBuffer`, `n_sampled_goal=4`,
`goal_selection_strategy="future"` - the standard configuration).

**Two real bugs found and fixed before trusting any result** (this
project's standing discipline for new trainer code, same pattern as the
SO-101 pick-place bugs):
1. `train_gym_env.py` had no `--continue-from` support at all, unlike
   every other trainer in this project - added it (same pattern:
   `algo_cls.load()`, remaining-steps computation, `reset_num_timesteps=
   False`).
2. Combining that with `--use-her` crashed immediately on resuming:
   `RuntimeError: Unable to sample before the end of the first episode`.
   Root-caused, not just special-cased away: SB3 doesn't save/restore
   replay buffer contents on `.load()`, so a resumed off-policy run
   starts with an EMPTY buffer, but `learning_starts` is compared against
   the model's *absolute*, persisted `num_timesteps` - already past that
   threshold on resume - so training tries to sample on literally the
   first step of the continuation, before any episode has been
   re-collected. Plain SAC would silently degrade on this (sampling
   whatever's in the buffer, even if sparse); `HerReplayBuffer` correctly
   hard-errors instead, since it specifically requires >=1 complete
   episode to sample at all. Fixed generally, not just for HER: on
   resume, `model.learning_starts` is bumped to `model.num_timesteps +
   args.learning_starts`, re-establishing a real warmup window relative
   to the resumption point rather than the checkpoint's original step
   count. Verified directly: crashed before the fix, resumed cleanly
   after it, at multiple `learning_starts` values.

Smoke-tested end to end (fresh start, continuation, and the crash
reproduced-then-fixed) before any real run. Launched
`HandManipulateBlock-v1`, SAC + HER, `MultiInputPolicy`, matching the
original failed run's 2M-step budget for a direct comparison.

**Result: HER did not fix it either - a clean, definitive negative
result.** Checked the raw eval data, not just the log's tail (this
project's standing discipline) - `runs/sac_handblock_her_run1/eval/
evaluations.npz` has 400 eval points x 10 episodes = 4000 evaluation
episodes across the full 2M-step run, and the `successes` array is
**zero everywhere** (`.any() == False`). `ep_lengths` never dropped
below the 100-step cap either (no episode ever early-terminated via
success). Reward showed trace-level variation (max -69 vs. the -100
floor in a handful of episodes, vs. vanilla PPO's exactly-flat -100
result) but the actual success indicator - the ground truth, not a
reward proxy - never fired once, across 20,000 training episodes and
4,000 held-out eval episodes. This exactly matches the original vanilla-
PPO run's 0.0 success rate for its entire 2M-step budget.

**Honest bottom line**: HER is the standard, textbook fix for exactly
this failure mode (sparse -1-per-step reward, no dense shaping, a
high-DOF goal-conditioned task) - trying it was the right, well-
motivated next step, not a wasted one. That it also failed at this
budget is itself a real, informative result: either this specific task
(20-DOF in-hand block reorientation) needs a budget well beyond 2M steps
even with HER (published HER benchmarks on comparable tasks often use
tens of millions of steps across many parallel workers - this ran
single-env, ~64fps, so 2M steps took ~8.6 hours), or something about the
`n_sampled_goal=4`/`goal_selection_strategy="future"` configuration
isn't well-matched to this specific env's goal structure. Not chasing
either explanation further right now - per the overnight operating
charter's stopping rule, a flatline-either-way result gets reported
honestly rather than triggering an immediate pivot to a different
variant (dense-reward env swap, hyperparameter search) without checking
in first. Both the original PPO and this HER attempt are now on record
as genuine, checked negative results for this task at a 2M-step budget -
the follow-up (larger budget, dense-reward variant, or a different HER
configuration) is future work, flagged rather than attempted here.

### Tier 4: flight

- **Quadcopter hover** (`utiasDSL/gym-pybullet-drones`, `hover-aviary-v0`)
  — actively maintained (2088 stars, pushed 2026-07-11), cloned into
  `references/`, installed cleanly (pybullet builds from source on this
  Python, as already established). Hit one real integration bug: the
  env's registration only happens as an import side-effect, which
  `SubprocVecEnv` workers never saw (they re-import fresh and only run
  what's inside `train_gym_env.py`) — fixed by importing
  `gym_pybullet_drones` inside the trainer itself, not just the calling
  shell. **DONE, verified** (200 eval points): Q1 120 → Q2 409 → Q3 474 →
  Q4 474, converging to an extremely tight, stable plateau (474.18-474.20
  across the last 5 evals, essentially zero variance, max 474.20). Clean
  convergence, no collapse — first real result in a genuinely different
  control paradigm (continuous thrust/torque, unstable dynamics) than
  anything else in this project so far.

- **Quadcopter waypoint tracking** (2026-07-25/26, deepening Tier 4 for
  the planned SSIP drone project): `hover-aviary-v0` only ever holds one
  fixed setpoint - not representative of what a real drone project needs
  (sequential navigation). Built `rlsim/waypoint_aviary.py`
  (`WaypointAviary`, extending the same `BaseRLAviary` base class
  `HoverAviary` itself subclasses): visit 4 corners of a 0.5m x 0.5m
  square at 1m altitude in order, real `ActionType.RPM` control (raw
  per-motor commands - the policy has full responsibility for attitude
  stabilization, same as the hover result, not a simplification specific
  to this task).

  **PPO, 1M timesteps, 201 eval points** (`runs/ppo_waypoint_drone_run1/`):
  reward genuinely improves, Q1 95.4 → Q2 731.8 → Q3 1131.5 → Q4 1174.1,
  last 10 evals tight at 976-1191.

  **Checked actual task success rather than trusting the reward curve**
  (this project's standing rule, following the Metaworld/HandManipulateBlock
  precedent) - fresh 30-episode eval with randomized seeds: **0/30 (0%)
  complete all 4 waypoints** at the designed 0.15m completion tolerance.
  Not reported as a flat failure, though - dug into *why*, and the honest
  picture is meaningfully different from the Metaworld/HandManipulateBlock
  cases:
  - Every single episode (30/30) passes at least the first waypoint - the
    `waypoint_idx` reached distribution is [0, 3, 9, 18] (episodes stuck at
    idx 0/1/2/3 respectively) - **zero** episodes fail to make any
    progress at all, and 18/30 (60%) make it all the way to attempting
    the final leg.
  - Of those 18, the minimum distance ever achieved to the final waypoint
    is 0.174-0.307m (mean 0.248m) - **consistently just outside** the
    0.15m tolerance, not wildly off.
  - Recomputed success rate at looser (not retrained, purely a
    post-hoc evaluation-threshold check) tolerances: 3.3% at 0.18m, 3.3%
    at 0.20m, 40.0% at 0.25m, **90.0% at 0.30m**.

  **Honest characterization**: this is a real, substantial navigation
  capability (the policy reliably flies the whole 4-corner path and gets
  within ~17-31cm of each corner) that a strict 0.15m completion
  threshold reports as a flat 0% - a genuinely different failure mode from
  Metaworld's door-open/pick-place (where the policy never approached
  real task completion at all). Whether the right fix is a longer training
  budget, a looser real-world-appropriate tolerance (0.15m is tight even
  for real hardware GPS/vision-based waypoint following), or reward
  shaping that doesn't flatten out near the target (the quartic
  `max(0, 2 - dist^4)` term is nearly saturated by ~0.3m, giving weak
  gradient to close the last few cm) is not resolved here - flagged as
  concrete follow-up, not silently fixed by loosening the threshold after
  the fact.

  **Follow-up 1: longer budget alone** (`ppo_waypoint_drone_longer_run1`,
  3M steps, 3x the original) - reward plateaus by ~1M steps and doesn't
  improve further (Q4 1102 vs. the original run's Q4 1174, if anything
  slightly noisier). Real success check: still **0% at 0.15m**, though
  precision at looser tolerances did improve (0.20m: 3.3%→23.3%, 0.25m:
  40%→86.7%). **Rules out "just needs more training"** as a complete fix -
  it helps some, but doesn't cross the threshold.

  **Follow-up 2: precision-bonus reward shaping** (`ppo_waypoint_precision_run1`,
  `rlsim/waypoint_aviary.py`'s opt-in `precision_bonus_scale` - a tight
  Gaussian bonus centered on the target, steep gradient in exactly the
  0.1-0.3m band where the quartic term goes flat), same 1M-step budget as
  the original run. Real success: still **0% at 0.15m** (and now 0% even
  at 0.20m) - but the underlying behavior changed in an informative way:
  path-completion reliability jumped from 18-21/30 to **29/30** episodes
  reaching the final leg, and the final-approach distance became far more
  consistent (mean/median both ~0.22-0.23m, vs. the original's noisy
  0.174-0.307m spread) - **100% success at 0.25m**. The policy converged
  to a stable ~0.22m limit rather than continuing to close the gap toward
  the target.

  **Honest synthesis across all three attempts**: budget, and now reward
  shaping, both improve reliability/consistency without moving the actual
  achieved precision past a ~0.2-0.25m floor. This starts to look less
  like "not enough training" or "wrong reward gradient" and more like a
  genuine precision ceiling for this control setup (raw RPM attitude
  control, no position-hold assist) at this control rate - a real,
  evidence-backed case for treating 0.15m as tighter than what this
  approach can currently achieve, rather than a target to keep chasing
  with more of the same kind of fix. Not changed here (would need a
  fresh, clearly-labeled experiment to confirm, e.g. a 4th run at a
  deliberately loosened tolerance to check the reward-hacking risk of
  "success" being too easy) - documented as the honest state, not
  silently resolved.

### Tier 5 (Stage 1) — a head start: domain-randomized pendulum — DONE (2026-07-25)

Started before the curriculum-first reprioritization landed; stands as
genuinely completed Stage 1 work rather than redone later.
`rlsim/train_pendulum_dr.py`: `InvertedPendulum-v5` wrapped in
`DomainRandomizationWrapper` (mass ×[0.7,1.3], damping ×[0.6,1.4],
friction ×[0.7,1.3], gear/motor-strength ×[0.85,1.15], resampled every
episode, plus 0.01-std observation noise), PPO, 300k timesteps.

**Training curve** (`runs/ppo_invpend_dr_run1/eval/evaluations.npz`, 151
eval points): 27.4 → 55.4 → 87.4 → 139.0 → 183.9 → reaches the max
possible 1000.0 at step 82,000, then **stays at exactly 1000.0 for every
remaining eval point through step 302,000** — zero collapse, same clean
shape as the original non-randomized Milestone 1, but achieved despite
physics varying every single episode.

**Robustness sweep** (held-out, non-randomly-sampled corner/center points
of the randomization range, `runs/ppo_invpend_dr_run1/robustness_sweep.json`,
10 episodes each): **mean=1000.0, std=0.0, min=1000.0, max=1000.0 at every
one of the 5 tested points** — including both worst-case corners
(`mass=1.3, damping=0.6, gear=1.15` and `mass=0.7, damping=1.4,
gear=0.85`). Genuinely robust, not just good on average: this is the
strongest possible outcome the sweep could show (zero variance at every
corner), not a lucky mean masking bad worst-case behavior.

This is the first candidate policy for the actual rotary-inverted-pendulum
hardware (Stage 1) once parts are ordered — real sim-to-real transfer is
still unverified until real hardware exists, but the sim-side robustness
claim is now genuinely evidenced, not assumed.

## Tier 5 (Stage 1, deepened): the actual rotary/Furuta pendulum env — SAC solves swing-up, PPO does not (2026-07-25/26)

The work above (`InvertedPendulum-v5`) is a cart-pole (linear slider), not
the rotary/Furuta pendulum the Stage 1 hardware plan actually specifies.
Built the real thing: `rlsim/rotary_pendulum_env.py`
(`RotaryInvertedPendulum-v0`), an independent reimplementation grounded in
`references/rotary-inverted-pendulum` (ferrolho, MIT licensed)'s real
CAD- and sysid-measured physical constants — see that file's module
docstring for the full citation list. Verified `rlsim/domain_randomization.py`
and `rlsim/control_bridge.py` both integrate with this new env with zero
code changes (clean 50Hz real-time loop, 0 overruns, max tick 1.5ms vs a
20ms budget) — the "write once, reuse across every hardware target" design
holds for a third, structurally different robot.

**Sanity-checked the task is physically solvable before trusting any
training result**: a naive fixed-period bang-bang policy (arm acceleration
alternating direction every 100-800ms, no fine resonance tuning) reaches
within 0.1-1.6 degrees of upright. Swing-up is not a physics/actuator-limit
problem.

**PPO (2M timesteps) does not learn real swing-up+balance, across three
separately tested interventions**:

| variant | reward Q1→Q4 | final upright_frac (nominal) |
|---|---|---|
| DR (`ppo_rotarypendulum_dr_run1`) | -2203 → -1843 (~16%) | 0.02 |
| DR + SDE (`ppo_rotarypendulum_sde_run1`) | ~identical to above | 0.02 |
| no DR (`ppo_rotarypendulum_nodr_run1`) | -1867 → -993 (~47%) | 0.00 |
| no DR + upright-reset curriculum (`ppo_rotarypendulum_upright_run1`) | ~identical to no-DR | 0.00-0.02 |

Diagnosed *why*, not just *that*: the no-DR/no-DR+upright runs converge to
a stable plateau around -980 to -1100 reward — closely matching the cost
of holding the pendulum near **horizontal** (theta ≈ 90°, cost ≈ (π/2)² ≈
2.47/step ≈ 988/episode), not upright. This is a genuine local optimum a
purely quadratic swing-up cost is known to produce (the dynamics require
building momentum through a range where per-step cost doesn't monotonically
decrease), not a bug, not a physics limit, and — checked directly, not
assumed — not the same "independent-per-step-noise averages out" failure
SDE fixed on `MountainCarContinuous` earlier in this project (SDE made no
measurable difference here). Domain randomization measurably increases
difficulty (DR plateau -1843 vs no-DR -993) but isn't the root cause
either, since the no-DR runs still fail to reach upright.

**SAC solves it** (`sac_rotarypendulum_nodr_run1`, 2M timesteps, matching
the exact intervention that had just produced a >10x improvement over PPO
on Humanoid-v5 in this same session — a well-motivated follow-up, not a
guess): reward Q1 -1379 → Q2 -494 → Q3 -184 → Q4 -150, last 10 evals tight
at -106 to -150. Robustness sweep (held-out corners, physics this run
never saw since it trained without DR): **upright_frac=0.94 at the nominal
point** (94% of each episode spent within 15° of upright) — genuine,
converged swing-up-and-balance. Off-nominal corners show partial but real
generalization despite no DR exposure (upright_frac 0.34-0.45 under
perturbed mass/damping/gear) rather than total collapse.

**Honest bottom line**: the rotary pendulum env itself is solid and
verified (shared DR/control-bridge infra works, task is physically
sane), and a genuine swing-up-and-balance policy exists (SAC, no DR).
It is NOT yet the DR-robust, hardware-ready policy the SSIP deliverable
ultimately needs — that requires retraining SAC *with* domain
randomization (not yet done, natural next step, expected to be harder
given DR measurably hurt PPO here too) and, once real hardware exists,
actual sim-to-real transfer, both unverified. The clean, load-bearing
finding for now: **on this task, PPO (even with SDE) gets stuck in a real,
diagnosed local optimum that SAC's off-policy sample efficiency avoids** —
consistent with, and independently confirming, the same PPO-vs-SAC gap
found on Humanoid-v5 below.

### SAC+DR from scratch: a real training failure, root-caused (2026-07-27)

Milav asked for SAC+DR combined - trained from scratch
(`sac_rotarypendulum_dr_run1`, 2M timesteps) and the robustness sweep came
back with **upright_frac=0.00 at every single tested corner, including
nominal physics** - flagged as needing investigation before anything else,
not assumed to be "just a hard task." Investigated properly rather than
guessing:

1. **Raw training curve, not just eval quartiles**: `ep_rew_mean` bucketed
   over 200k-step windows across the full run shows genuine but
   insufficient learning (-2440 → -2129 → -1988 → -2107, oscillating in
   the -2000 to -2200 range for the entire second half of training,
   never breaking toward the -100 to -150 the no-DR run reached). Rules
   out a broken eval/sweep harness - training itself gets stuck.
2. **Continue-from-checkpoint fine-tune** (`sac_rotarypendulum_finetune_dr_run1`
   - the already-successful no-DR policy, 1M more steps with DR turned
   on): starts at -276 (matching the loaded checkpoint's real
   performance) and rapidly degrades to -1550..-1760 within ~300k
   additional steps, ending in a chaotic state (final robustness sweep:
   nominal point WORSE, at -1244/upright_frac=0.00, than some off-nominal
   corners reaching upright_frac=0.57). **DR doesn't just slow down
   learning from scratch - it actively destabilizes an already-correct
   policy.**
3. **Traced the destabilization to a specific mechanism**: replaying the
   good no-DR policy at the `mass=0.9, damping=0.5, gear=0.75` sweep
   corner shows real oscillating loss-of-balance (theta swinging out to
   20-40° and partially recovering, not a clean fall) and a peak pendulum
   velocity of 62 rad/s - a genuine dynamics instability, not smooth
   controlled motion. Isolating single parameters (damping=0.5 alone:
   -139 reward; damping=2.0 alone: -156; both close to nominal's -144)
   showed damping RANGE WIDTH alone wasn't the problem - it's the JOINT
   low-damping+low-gear corner specifically (-676) that's much harder, a
   corner independent per-episode uniform sampling rarely produces during
   training even though the robustness sweep deliberately probes it.
4. **Direct fix test**: narrowed `DAMPING_RANGE` from (0.5, 2.0) - copied
   directly from the reference project's own value - to (0.8, 1.2),
   matching the conservative treatment already given to `MASS_RANGE`.
   Result (`sac_rotarypendulum_dr_narrowdamping_run1`, 2M steps): worst-case
   corner severity genuinely improved (no more -7858/-25692-style
   blowups, every corner now bounded in a tighter -1300 to -1850 range)
   **but still upright_frac=0.00 everywhere, including nominal**. Narrow
   damping helped the *symptom* (catastrophic corners) without fixing the
   *underlying* failure to learn swing-up at all under DR.
5. **Isolation diagnostic, completed and decisive** (`diag_rotary_pendulum_noise_only.py`,
   `sac_rotarypendulum_noiseonly_1785118747`, 2M steps, 400 eval points):
   physics randomization held at a true no-op (mass/damping/gear all fixed
   at 1.0, zero variation across the entire run) with the SAME
   observation-noise (position ~0.005 rad, velocity ~0.15 rad/s) and
   action-latency (0-2 steps) stack every other DR run uses. Result:
   **upright_frac=0.00 at every single robustness-sweep point, including
   the exact nominal (mass=1.0, damping=1.0, gear=1.0) physics this run
   trained on with zero randomization**. Reward converges and plateaus
   hard by ~500k steps (Q1 -1731 → Q2 -1332 → Q3 -1273 → Q4 -1261, last 10
   evals tight at -1224 to -1247 - genuinely converged, not still
   learning, ruling out "not enough budget" for this run specifically).
   **This is the decisive result of the investigation**: physics
   randomization is NOT required to reproduce the 0%-upright failure -
   the observation-noise/action-latency stack alone, with physics held
   perfectly fixed, is sufficient on its own. The joint low-damping+low-gear
   corner mechanism found in step 3 is real (it does cause genuine
   instability when replayed) but is now shown to be non-necessary for the
   headline 0% result, not the root cause of it. The obs-noise/action-latency
   stack is the dominant confound.

**Honest state, corrected**: the earlier framing ("joint-extreme physics
corner destabilizes dynamics") explained a real phenomenon but was not
the load-bearing explanation for the DR run's 0%-upright failure - this
diagnostic shows the noise/latency stack alone reproduces the same total
failure with zero physics variation at all. Narrowing damping range
remains a legitimate independent fix (it measurably improved worst-case
corner severity, a separate real finding), but the next step is to
isolate *which part* of the noise/latency stack is doing the damage -
observation noise or action latency - since flattening both blame it at
once here. Natural next experiments: repeat this same no-physics-DR setup
with action latency zeroed (obs noise only) and separately with
observation noise zeroed (latency only), to find the actual culprit
before proposing a fix.

### Isolation completed (2026-07-27): action latency alone is the culprit, obs noise is not

Ran both split diagnostics (`diag_rotary_pendulum_noise_only.py --mode obs_only`
and `--mode latency_only`), same no-op physics (mass/damping/gear fixed at
1.0) and 2M-step budget as the `both` run above. Both were killed mid-run
(~758k/2M steps, ~38% done) by an unrelated system reboot; rather than
restarting from scratch, added `--continue-from` to the diag script
(same checkpoint-resume pattern `train_rotary_pendulum.py` already uses,
d1abbfa) and resumed both from their `EvalCallback` `best_model.zip`
checkpoints, reusing the already-paid compute. Both completed the full
2M-step budget; results below are checked against the raw eval `.npz`
(original run's log concatenated with the continuation's, deduplicated at
the resume boundary - 400 eval points each, the full run) and
`robustness_sweep.json`, not just the script's final printed line.

| mode | Q1→Q4 reward (400 eval pts) | last-10 range | robustness sweep upright_frac |
|---|---|---|---|
| `obs_only` | -1246 → -228 → -142 → -153 | -194 to -127 | 0.51-0.92 (**0.92 at nominal**) |
| `latency_only` | -2026 → -1563 → -1335 → -1255 | -1275 to -1247 | **0.00-0.03 (0.00 at nominal)** |
| `both` (above, for reference) | -1731 → -1332 → -1273 → -1261 | -1247 to -1224 | 0.00 everywhere |

**Decisive, clean split**: `obs_only` genuinely learns the task - converges
by Q2/Q3 (no further improvement Q3→Q4, a real plateau, but at a *good*
level) to a policy close to the no-DR baseline's ~94% upright, and every
sweep corner shows real balance (51-92% upright, degraded off-nominal but
nowhere near collapsed). `latency_only` reproduces `both`'s total failure
almost exactly on its own - reward plateaus hard by Q3/Q4 at essentially
the same -1250 to -1330 band `both` converged to, and upright_frac is
0.00-0.03 at every sweep point including nominal physics. Observation
noise (~0.005 rad position, ~0.15 rad/s velocity) costs the policy
comparatively little; action latency (0-2 randomized per-episode step
delay) is what defeats swing-up+balance learning.

**Why this makes sense, checked against the wrapper's actual mechanism**
(`rlsim/domain_randomization.py`): `_delay_action` holds the agent's sent
action in a buffer and applies a stale one instead, but the observation
returned to the agent never reflects that a delay happened or how long it
is - the agent sees a state transition that doesn't match the action it
just sent, with the delay itself randomized (0-2 steps) fresh every
episode. This is a POMDP from the policy's point of view: the same
observation+action pair can lead to different next states depending on a
hidden per-episode latency value the policy has no way to observe or
infer from a single transition. Obs noise, by contrast, is zero-mean and
i.i.d. per-step - it makes state estimation noisier but doesn't break the
Markov assumption the same way.

**Honest state**: root cause identified with real isolation data, not
guessed. The obvious next step is a *principled* fix - expose the recent
action history in the observation so the policy has the information to
infer and compensate for the pending latency, rather than the escape
hatch of just narrowing `ACTION_LATENCY_RANGE` (which would sidestep the
sim-to-real modeling problem this diagnostic exists to represent, not
solve it) - tested next below.

### Action-history fix tested (2026-07-27): barely helps, doesn't solve it

Added `expose_action_history`/`action_history_len` to
`DomainRandomizationWrapper` - appends the last `action_latency_range[1]`
raw (pre-delay) actions to the observation, zero-padded at episode start
(`--mode latency_only_history_fix`, 2M steps, checked against raw eval
`.npz` and `robustness_sweep.json`, not just the printed summary):

| mode | Q1→Q4 reward (400 eval pts) | last-10 range | robustness sweep upright_frac |
|---|---|---|---|
| `latency_only` (no fix) | -2026 → -1563 → -1335 → -1255 | -1275 to -1247 | 0.00-0.03 (0.00 at nominal) |
| `latency_only_history_fix` | -1806 → -1673 → -1468 → -1395 | -1461 to -1325 | 0.02-0.10 (**0.02 at nominal**) |

A small, real improvement (reward ~140 better at Q4, upright_frac up to
0.10 at some corners vs. 0.03 max before) but nowhere close to fixing the
failure - still essentially total collapse, converged (Q3→Q4 basically
flat, not still climbing) at almost the same catastrophic level.

**Why the fix doesn't work, reasoned through rather than just reported as
a miss**: action history alone doesn't actually restore the Markov
property. Two different active per-episode latency values (e.g. 1 vs. 2
steps of delay) can produce the *same* (state, last-2-actions) tuple but
lead to *different* next states, because the history tells the policy
what it recently sent, not which one of those is the one currently being
applied - that depends on the delay VALUE, which is never observed. A
recurrent/stateful policy could in principle infer the delay from how
observations evolve over the episode and hold it in memory; a
non-recurrent MLP conditioned on only the last 2 actions has no
mechanism to do that inference per step.

**Follow-up oracle ablation, launched immediately** (`--mode
latency_only_oracle_fix`): adds `expose_latency_value=True` - the actual
sampled per-episode delay (normalized), appended as an extra observation
scalar, on top of the action history. Not a realistic sim-to-real fix
(real hardware doesn't self-report its own command latency) - this
isolates whether the delay value is really the missing ingredient before
concluding the fix needs to be architectural (recurrence) rather than a
larger observation.

### Oracle ablation result (2026-07-27/28): reward improves substantially and doesn't plateau, but upright_frac is still ~0 at 2M steps

`latency_only_oracle_fix` (2M steps, checked against raw eval `.npz` and
`robustness_sweep.json`):

| mode | Q1→Q4 reward (400 eval pts) | last-10 range | robustness sweep upright_frac |
|---|---|---|---|
| `latency_only` (no fix) | -2026 → -1563 → -1335 → -1255 | -1275 to -1247 | 0.00-0.03 (0.00 at nominal) |
| `latency_only_history_fix` | -1806 → -1673 → -1468 → -1395 | -1461 to -1325 | 0.02-0.10 (0.02 at nominal) |
| `latency_only_oracle_fix` | -1811 → -1212 → -1061 → -975 | -952 to -929 | **0.00-0.03 (0.00 at nominal)** |

Two things are true at once here, and both matter: reward is
substantially better than either previous attempt (Q4 -975 vs.
history_fix's -1395 and latency_only's -1255 - a real, large gain, not
noise), **and** `upright_frac` is still ~0 - by this task's actual
success metric, the oracle fix has not solved the failure either.
Checked whether this is "converged-but-still-bad" (matching the other two
modes) or "still improving" (which would motivate a continuation, the
same judgment call already made for the G1 humanoid track): Q3→Q4 is
-1061 → -975, still moving in the same direction as Q1→Q2→Q3, not flat -
qualitatively different from `latency_only`/`latency_only_history_fix`,
both of which plateaued hard by Q3. Extending training is a genuinely
motivated next step here, not a repeat of "just train longer" already
ruled out elsewhere - continuing from the 2M checkpoint to 4M via the
now-generalized `--continue-from`/`--target-timesteps` flags.

### Continuation result (2026-07-28): reward keeps improving modestly, upright_frac stays ~0 even at 4M - oracle exposure alone does not solve this task

Full 0-4M picture (800 eval points, original run's log concatenated with
the continuation's, checked against raw `.npz` + `robustness_sweep.json`):
Q1 -1512 → Q2 -1018 → Q3 -907 → Q4 -859, last-10 range -842 to -785 - a
real further improvement over the 2M checkpoint's Q4 of -975. But the
**within-continuation trend** (2M→4M only, its own 400 eval points) tells
a different story: Q1 -885 → Q2 -928 → Q3 -884 → Q4 -834 - flat and
noisy, not still climbing the way 0→2M genuinely was. The "more budget
keeps paying off" pattern held once here but didn't extrapolate to a
second continuation - the exact same corrected-conclusion shape already
seen on the G1 humanoid track (2M→4M paid off, 4M→6M didn't).

Robustness sweep at 4M: upright_frac 0.00-0.02 across every corner
(0.00/0.02/0.01/0.00/0.01) - essentially unchanged from the 2M sweep's
0.00-0.03. Despite reward improving substantially further and genuinely
(not noise), the actual task-success metric hasn't moved at all.

**Honest, load-bearing conclusion**: even the *oracle* fix - handing the
policy the true delay value directly, information no real hardware could
ever self-report - does not solve upright balance under randomized action
latency, not even with double the training budget. This rules out both
"not enough information" and "not enough training" as the explanation.
What's left, per the literature anchor above: this plausibly needs a
policy architecture that carries state *across* steps (recurrent/belief-
state inference), not a richer *per-step* observation - which is exactly
what `diag_rotary_pendulum_recurrent.py` is built to test.

**My view for the next step** (not acted on - per the workflow change,
waiting for explicit direction rather than self-launching): the recurrent
(LSTM) experiment already staged is the right next experiment. This
result specifically strengthens the case for it, rather than just being
"the next thing on the list" - a richer instantaneous observation clearly
isn't the fix (tried twice now, both times reward improved while
upright_frac stayed pinned near 0), so a policy that integrates
information across steps is the most promising untried direction, not a
variant of what's already failed twice.

### Recurrent (LSTM) policy result (2026-07-28): first real upright_frac movement, but noisy and unconverged

`diag_rotary_pendulum_recurrent.py` (RecurrentPPO, `MlpLstmPolicy`, exact
`latency_only` observation - no action-history or oracle augmentation,
2M timesteps). Checked against both the raw per-eval log lines (custom
`RecurrentEvalCallback`, no `evaluations.npz` for this one - see the
script's own docstring for why the stock SB3 tools can't be reused) and
`robustness_sweep.json`, not just the printed summary.

**Final robustness sweep** (10 eval episodes/corner, deterministic):

| mode | upright_frac range | nominal (mass=1.0, damping=1.0, gear=1.0) |
|---|---|---|
| `latency_only` (no fix) | 0.00-0.03 | 0.00 |
| `latency_only_history_fix` | 0.02-0.10 | 0.02 |
| `latency_only_oracle_fix` (2M) | 0.00-0.03 | 0.00 |
| `latency_only_oracle_fix` (4M) | 0.00-0.02 | 0.02 |
| **`recurrent` (LSTM, 2M)** | **0.00-0.11** | **0.086** |

The recurrent policy is the first of these five to get meaningfully off
zero at nominal - nearly 4x `history_fix`'s nominal number, and the two
low-mass/low-gear corners (0.9, 0.8/1.2, 0.75) hit 0.10-0.11, the best
single numbers seen anywhere in this whole latency investigation. **But**
this is a real, qualified win, not a clean one:

- **Training-time eval progression** (200 points, nominal-physics eval env
  only, logged every 10k steps): reward Q1 -2676 → Q2 -1874 → Q3 -1687 →
  Q4 -1573 - genuine, monotonic improvement, still moving at the end, not
  plateaued. `upright_frac` over the same quartiles: **0.042 → 0.089 →
  0.072 → 0.042** - noisy, non-monotonic, actually *lower* in the last
  quartile than the second. Peak upright_frac seen mid-training (0.12 at
  step 360k) was never durably exceeded - the final sweep's 0.086 at
  nominal is within that same noisy 0.04-0.12 band, not a new high after
  a clean climb.
- **High corner-to-corner variance in the sweep itself** (e.g. std=630 on
  the `mass=0.9, damping=1.2, gear=0.75` corner, min -5131/max -2959 across
  only 10 episodes) - consistent with an unstable, inconsistently-balancing
  policy rather than a reliably-converged one.

**Honest characterization**: reward keeps improving cleanly (same
learning-progress signal as every other mode here), but `upright_frac` -
the metric that actually matters - is noisy and not clearly trending
upward by the end of the 2M-step budget, unlike `oracle_fix`'s clean
(if ultimately unsuccessful) reward climb. This is a genuinely different,
more promising failure mode than the flat-zero plateaus of
`latency_only`/`history_fix`/`oracle_fix` - the LSTM is doing *something*
useful the flat architectures weren't - but it is not evidence of a
converged, reliable fix yet. No `--continue-from` support exists yet for
this script (unlike the SAC diag script), so extending this run needs
that added first if that's the direction chosen.

### Seed-reproducibility check (2026-07-28): the recurrent result is real, not one lucky seed

Milav's call, applying the project's existing distributional-verification
habit (already used for physics corners) to seeds: before investing in a
`--continue-from` extension of the seed-0 recurrent run, check whether a
second independent seed lands in the same off-zero band or falls back to
the 0.00-0.03 floor every non-recurrent mode was stuck at. Added `--seed`
to the script (`4391cce`) and ran `--seed 1` (2M steps, same setup).

| | seed 0 | seed 1 |
|---|---|---|
| upright_frac Q1→Q4 (training-eval) | 0.042 → 0.089 → 0.072 → 0.042 | 0.071 → 0.090 → 0.112 → 0.099 |
| upright_frac last-10 range | 0.04-0.09 | 0.08-0.13 |
| max upright_frac seen | 0.12 (step 360k) | 0.16 (step 310k) |
| reward Q1→Q4 (training-eval) | -2676 → -1874 → -1687 → -1573 (clean climb) | -1852 → -1893 → -2035 → -1872 (flat/noisy) |
| final sweep upright_frac range | 0.00-0.11 | 0.08-0.11 |
| final sweep, nominal | 0.086 | 0.11 |

**Both seeds reproduce the same headline result** - solidly and
consistently above the 0.00-0.03 floor, never near it in either seed's
final sweep or last-10 training-eval window. This confirms the recurrent
architecture genuinely helps and isn't one lucky run. The *shape* of how
each seed gets there differs in a way worth being honest about, not
papering over: seed 0 shows a clean monotonic reward climb paired with
noisy upright_frac (including a dip back to 0.042 in Q4); seed 1 shows
roughly flat/noisy reward paired with a more consistently-elevated and
more uniform-across-corners upright_frac (0.08-0.11 at every single sweep
point, vs. seed 0's two near-zero corners at 0.00/0.007 alongside two
~0.10-0.11 corners). Reward trajectory shape is not a reliable predictor
of upright_frac here, in either direction - consistent with this
project's standing rule (first learned from the Metaworld tier) to never
trust reward curve shape as a proxy for the actual success metric.

**Honest, corrected conclusion**: this passes the bar Milav set - "if
seed 1 lands in a similar noisy-but-off-zero band, that's real signal and
continue-from is worth building next." It does. Recurrence is the first
approach in this entire investigation (`latency_only` → `history_fix` →
`oracle_fix` ×2 budgets → `recurrent` ×2 seeds) to reliably clear the
0.00-0.03 floor, across two independent seeds, with two different
reward/upright_frac coupling patterns landing in the same outcome band.
Still far from solved (obs_only's no-latency baseline reached 0.51-0.92),
but this is now the load-bearing candidate direction for this line of
work, not a still-open question of whether it's noise.

**My view for the next step** (not acted on - waiting for direction as
before): add `--continue-from` to this script (same pattern as the SAC
diag script) and extend one or both seeds past 2M, now that the
seed-variance question is answered and extending is well-motivated rather
than speculative.

### Seed 0 continuation, 2M→4M (2026-07-28/29): plateaus in raw performance, but converges onto the same band seed 1 found

Added `--continue-from` to the recurrent script (`b45ff4f`, smoke-tested
fresh-run→continue end to end) and extended seed 0 from its 2M
`final_model.zip` to 4M. Checked against the continuation's own raw
per-eval log lines and `robustness_sweep.json`:

| | seed 0 (0-2M) | seed 0 (2M-4M continuation) |
|---|---|---|
| upright_frac Q1→Q4 | 0.042 → 0.089 → 0.072 → 0.042 | 0.077 → 0.076 → 0.086 → 0.096 |
| upright_frac last-10 range | 0.04-0.09 | 0.06-0.11 |
| upright_frac std (full window) | noisy, wide swings | **0.019** - much tighter |
| reward Q1→Q4 | -2676 → -1874 → -1687 → -1573 (clean climb) | -1689 → -1668 → -1730 → -1766 (flat, slightly worse) |
| final sweep range | 0.00-0.11 (two corners near zero: 0.00, 0.007) | **0.08-0.11 (every corner, no near-zero corners left)** |
| final sweep, nominal | 0.086 | 0.09 |

**Raw progress plateaued** - reward is flat-to-slightly-worse over the
2M-4M window rather than still climbing, and upright_frac's mean barely
moved (0.084 average over 2M-4M vs. the sweep's already-known ~0.09).
This is the third time in this project a "more budget" continuation
didn't keep paying off after paying off once (G1's 4M→6M, `oracle_fix`'s
2M→4M, now this) - a training-budget increase alone reliably helps once,
rarely twice, worth treating as close to a house rule for this project
going forward rather than re-litigating per task.

**But the extension did something seed 1 already showed and seed 0
originally didn't**: the two near-zero sweep corners seed 0 had at 2M
(0.00, 0.007) are gone at 4M - every single corner is now in the tight
0.08-0.11 band, matching seed 1's already-uniform 0.08-0.11 sweep almost
exactly, and the eval-log variance dropped sharply (std 0.019 vs. the
original run's noisy 0.04-0.12 swings). **Two independently-seeded runs
now agree tightly on both the level (~0.08-0.11) and the shape (uniform
across physics corners)** once each is given enough training to settle -
this is stronger evidence than either seed alone that recurrence
produces a real, reproducible ~0.09 upright_frac ceiling under this exact
setup (`latency_only`, no augmentation, this network size/hyperparams),
not an artifact of one noisy seed's transient reading.

**Honest bottom line for this whole latency-fix investigation so far**:
recurrence is confirmed the best approach found (0.08-0.11 vs. every
non-recurrent mode's 0.00-0.03), reproducible across seeds and stable
under more training, but it plateaus well short of solving the task
(obs_only's no-latency baseline: 0.51-0.92). More of the same recipe
(more steps, more seeds) is not expected to close that gap further, per
the plateau just observed - closing it further likely needs a different
lever: larger/different network capacity, reward shaping, a genuinely
different recurrent architecture, or accepting this as this task's
practical ceiling under this observation design and moving to the SO-100
hardware phase with recurrence as the carried-forward technique. No view
strongly favored over the others yet - flagging the fork rather than
picking one, since this is exactly the kind of judgment call to bring
back for direction rather than default into.

### Belief/predictor-family experiment (2026-07-29): Stage A strongly positive, Stage B a clean negative - and a coherent reason why

Milav's call: try the survey's other open family (3, predictor/belief-
state) before accepting the recurrent ceiling as final - `diag_rotary_pendulum_belief_predictor.py`,
two stages, smoke-tested end to end first (fresh Stage A run + fresh
Stage B run + a `--continue-from` check, all clean) before committing
real time to either stage.

**Stage A (`--stage data`)**: rolled out the `history_fix` checkpoint
(deliberately not `oracle_fix` - it never saw the ground-truth latency
value itself, so its behavior isn't already conditioned on the answer
being recovered) under real `latency_only` conditions across nominal
physics + the 4 sweep corners (500 episodes, 50,000 subsampled
(10-step-window, true-delay) rows). Trained a small 3-way MLP classifier
to predict the episode's true sampled delay from the window alone.
**Result: 83.2% validation accuracy vs. 33.3% chance, balanced across all
three classes (81-86% per-class recall)** - checked via the actual
confusion matrix, not just the aggregate number, ruling out "high
accuracy from one dominant class." **The true delay is genuinely
recoverable from a short observation/action history** - a clean, decisive
positive answer to Stage A's own question, independent of what Stage B
would go on to show.

**Stage B (`--stage rl`)**: appended the estimator's own causal, online
prediction (never ground truth) as one extra scalar to the raw
`latency_only` observation, trained plain SAC (2M steps, deliberately not
RecurrentPPO, to keep belief-state and recurrence unconflated), checked
against the raw eval `.npz` and `robustness_sweep.json`:

| mode | reward (last-10 or nominal-quartile range) | robustness sweep upright_frac | nominal |
|---|---|---|---|
| `latency_only` (no fix) | -1275 to -1247 | 0.00-0.03 | 0.00 |
| `history_fix` | -1461 to -1325 | 0.02-0.10 | 0.02 |
| `oracle_fix` (2M) | -952 to -929 | 0.00-0.03 | 0.00 |
| `oracle_fix` (4M) | -842 to -785 | 0.00-0.02 | 0.02 |
| `recurrent` (best of 2 seeds x 2 budgets) | - | 0.08-0.11 | 0.09-0.11 |
| **`belief_fix` (estimated delay, SAC)** | **-1324 to -1276** | **0.00-0.003** | **0.00** |

Reward converged (Q3→Q4 -1387→-1305, not still climbing) at essentially
`latency_only`'s own level - clearly worse than `oracle_fix`'s reward
gain, and **upright_frac is a clean floor result (0.000-0.0028
everywhere)** - no meaningful improvement over `latency_only` at all,
despite an 83%-accurate belief signal.

**Why this makes sense, not just "another miss"**: `oracle_fix` already
tested the *upper bound* of this exact mechanism - a single per-step
scalar (ground truth, i.e. 100%-accurate) appended to a flat SAC policy's
observation - and it topped out at upright_frac 0.00-0.03 even with
double the training budget. An 83%-accurate *estimate* of the same
quantity, fed through the identical mechanism, cannot outperform the
100%-accurate ground-truth case, and empirically it doesn't (both land at
the same ~0.00 floor). This reframes the real finding: **the bottleneck
was never "the policy doesn't have the delay information" - `oracle_fix`
ruled that out weeks ago - it's that a flat (non-recurrent) policy
structurally can't turn a per-step delay scalar, however accurate, into
the fine closed-loop compensation this task needs.** The recurrent
experiment's partial success (0.08-0.11) now reads as evidence for a
different mechanism entirely - integrating information *across* steps via
a carried hidden state - not "the LSTM incidentally infers delay better
than an explicit estimator can." An explicit estimator can predict delay
just fine (83%, cleanly demonstrated here); the missing piece is what the
policy architecture *does* with a delay signal once it has it, not
whether it has an accurate one.

**Honest bottom line for the whole latency-fix investigation now**: five
approaches tried - `history_fix`, `oracle_fix` (2 budgets), `belief_fix`,
and `recurrent` (2 seeds x 2 budgets). Every *flat*-policy approach
(history, oracle value, estimated belief) plateaus at or near the
`latency_only` floor regardless of how much or how accurate the
per-step information is. Only the *architectural* change - a policy that
carries state across steps - broke meaningfully past that floor, and
only partially (0.08-0.11 vs. obs_only's no-latency 0.51-0.92 ceiling).
This is now a well-supported causal story, not a growing pile of
unexplained misses.

**My view for the next step** (not acted on - waiting for direction as
before): recurrence is the load-bearing direction confirmed by process of
elimination now, not just "the best number so far." The open fork from
the seed-0 continuation writeup above (more capacity / reward shaping /
different recurrent architecture / accept the ceiling and move to SO-100
hardware) still stands - this result doesn't resolve that fork, but it
does close off "try more per-step observation augmentation variants" as
a productive branch, since three different variants of that idea
(history, oracle, belief) all converged on the same floor.

### World-model / learned latent-belief experiment (2026-07-29/30, in progress)

Milav's redirect, explicitly superseding the earlier "move to SO-100
hardware next" framing: before touching real hardware, try one more,
bigger simulation approach - a lightweight self-supervised world model,
not another observation-augmentation variant. Motivation: `belief_fix`
(83%-accurate delay *classifier* fed to a flat policy) and `oracle_fix`
(100%-accurate ground truth, same mechanism) both floor at upright_frac
~0.00 - the bottleneck isn't missing information, it's what a *flat*
policy can do with a per-step scalar. `recurrent` broke past that floor
but only partially (0.08-0.11). Hypothesis: RecurrentPPO's LSTM gets only
a weak, incidental signal for tracking delay (a side effect of the RL
loss, not a direct objective) - a representation trained with an
*explicit* next-observation-prediction objective might capture a richer
belief state. Also motivated by the long-term research direction (see
"Long-term vision & mission" above): a component that infers hidden
context from a short interaction window via self-supervised prediction is
exactly the building block the cross-embodiment/meta-RL direction needs
later.

Three stages (`diag_rotary_pendulum_worldmodel.py`), scoped down from a
full Dreamer-style latent-imagination/planning world model to "train a
filter via next-observation prediction, then use its hidden state as an
observation augmentation." Smoke-tested end to end (all three stages,
including `--continue-from`) before any real run.

**Stage 1 (data collection) - done**: rolled out `history_fix`
*stochastically* (not deterministic - broader state coverage) under real
`latency_only` conditions across nominal + the 4 sweep corners, 500
episodes x 400 steps, logging full (obs, action, next_obs) sequences.

**Stage 2 (world model training) - done, two real bugs found and fixed
by inspecting the first attempt's per-dimension breakdown rather than
accepting an extreme result at face value**:

- **First attempt: a genuine, extreme failure** - val MSE 63.4 vs. a
  naive "predict no change" baseline's 9.3 (the model was *worse* than
  doing nothing), aggregate -580%, with one obs dimension (`motor_pos`)
  at R^2 = -309. Too extreme to accept as "delay/dynamics genuinely
  unpredictable" without checking for a methodology bug first, per this
  project's standing discipline.
- **Root cause 1**: this env's 5 obs dims span very different scales
  (`pen_vel` std ~21 rad/s vs. `motor_pos` std ~1), and the training loss
  was computed on raw, unnormalized values - the highest-variance
  dimension dominated the gradient, leaving low-variance dimensions
  essentially untrained. Fixed with per-dimension obs normalization baked
  into the model itself (registered buffers, travel with
  state_dict/`.to(device)` automatically, used identically by training
  and by Stage 3's online inference so they can't drift out of sync).
- **Root cause 2** (found after fixing #1 - `motor_pos` was *still* at
  R^2 = -13): the model was predicting the *absolute* next observation,
  forcing the network to reproduce almost all of a slow-changing
  dimension's value (`motor_pos` delta std ~0.057 vs. its own absolute
  std ~1.04) through a 16-dim bottleneck - much harder than predicting
  the *delta*, which naturally defaults toward zero for slow-changing
  dimensions. Standard world-model practice, adopted here once the
  per-dimension failure pattern made clear why it specifically mattered
  for this env, not applied blindly upfront.
- **Result after both fixes, checked against the real per-epoch training
  log (loss decreasing cleanly, 1.06 to 0.45 over 30 epochs, not
  unstable) and the validation breakdown, not just the final printed
  line**: val MSE 4.62 vs. naive's 9.32 - **50.4% aggregate reduction**,
  every single obs dimension now genuinely positive: R^2 = 0.78
  (`motor_pos`), 0.55 (`sin_theta`), 0.60 (`cos_theta`), 0.29
  (`motor_vel`), 0.51 (`pen_vel`). Train loss was still decreasing at
  epoch 30 (not yet fully plateaued), but already well past "clearly,
  broadly predictive" - decisively clears the bar to proceed to Stage 3.

**Stage 3 (world-model-belief-augmented SAC, 2M steps) - done, and this
is the best result in the entire investigation**: exposes the world
model's full causal online hidden state (16-dim, not a scalar -
deliberately richer than `belief_fix`, since the hypothesis under test is
specifically that a richer, prediction-trained belief state helps where a
single classifier scalar didn't) as an observation augmentation. Plain
SAC, not RecurrentPPO, for the same decoupling-of-mechanisms reason
`belief_fix` used SAC: stacking a learned belief state with policy-level
recurrence in one experiment would leave no way to attribute which
mechanism is doing the work. Checked against the raw eval `.npz` and
`robustness_sweep.json`, not just the printed summary:

| mode | reward (last-10 or nominal-quartile range) | robustness sweep upright_frac | nominal |
|---|---|---|---|
| `latency_only` (no fix) | -1275 to -1247 | 0.00-0.03 | 0.00 |
| `history_fix` | -1461 to -1325 | 0.02-0.10 | 0.02 |
| `oracle_fix` (best, 4M) | -842 to -785 | 0.00-0.02 | 0.02 |
| `belief_fix` | -1324 to -1276 | 0.00-0.003 | 0.00 |
| `recurrent` (best of 2 seeds x 2 budgets) | - | 0.08-0.11 | 0.09-0.11 |
| **`worldmodel_fix` (learned belief, SAC)** | **-917 to -821** | **0.13-0.23** | **0.23** |

Every sweep corner beats `recurrent`'s entire prior range - even
`worldmodel_fix`'s *worst* corner (0.13) exceeds `recurrent`'s best
single corner (0.11), and its nominal (0.23) is roughly double
`recurrent`'s best nominal (0.11). Reward converged similarly to
`oracle_fix`'s level (Q1 -1799 -> Q2 -1260 -> Q3 -1074 -> Q4 -950, last-10
-917 to -821) but - unlike `oracle_fix`, which reached comparable reward
with upright_frac stuck near 0 - this time the reward improvement came
with genuine, non-trivial task success. Q3->Q4 was still trending down
(not clearly flat), suggesting a `--continue-from` extension past 2M
could plausibly pay off further, the same judgment call already applied
to `oracle_fix` and `recurrent`'s earlier continuations - not acted on
here per the current workflow, noted as a candidate.

**Honest bottom line at 2M, six approaches then tried**: `latency_only`
(0.00), `history_fix` (0.02), `oracle_fix` (0.00-0.02 despite a large
reward gain), `belief_fix` (0.00, despite an accurate 83% classifier),
`recurrent` (0.08-0.11, confirmed real and reproducible but plateaued),
`worldmodel_fix` (0.13-0.23, best by a clear margin at that point). The
pattern held and sharpened: three flat-policy per-step-scalar variants
all floor near zero regardless of information accuracy; the two
approaches that carry state *across* steps (recurrent hidden state,
learned world-model hidden state) both broke past that floor, and the one
trained with an *explicit* prediction objective did meaningfully better
than the one trained only incidentally via the RL loss.

### Continuation, 2M→4M (2026-07-30): the reward trend hadn't flattened, and this time extending it paid off enormously

Milav's call, same judgment already applied to `oracle_fix` and
`recurrent`: reward was still trending down (improving) at 2M, not
clearly plateaued, so extend via `--continue-from` before concluding
anything final. Checked against the raw eval `.npz` (original run's log
concatenated with the continuation's, 800 eval points total) and
`robustness_sweep.json`:

| | 0-2M (original) | 2M-4M (continuation, own quartiles) | combined 0-4M |
|---|---|---|---|
| reward Q1→Q4 | -1799→-1260→-1074→-950 | -572→-322→-323→-244 | -1529→-1012→-447→-283 |
| reward last-10 | -917 to -821 | - | **-278 to -158** |
| sweep upright_frac range | 0.13-0.23 | - | **0.66-0.85** |
| sweep upright_frac, nominal | 0.23 | - | **0.85** |

Unlike `oracle_fix`'s 2M→4M continuation (which plateaued - flat/noisy
reward, upright_frac barely moved) or G1's 4M→6M (which reversed
outright), **this continuation's own 2M-4M reward trend kept climbing
cleanly** (-572 → -322 → -323 → -244, a real further ~2.3x improvement
over the window, not noise) - the "more budget keeps paying off" pattern
held a second time here, unlike every other case in this project where it
was tested. The robustness sweep result is the headline: **upright_frac
jumped from 0.13-0.23 at 2M to 0.66-0.85 at 4M** - every corner, not just
the average, and the worst corner at 4M (0.66) already exceeds the best
corner seen anywhere else in this entire investigation before this run.
**This is now within direct comparison range of `obs_only`'s no-latency
ceiling (0.51-0.92)** - the world-model-belief-augmented policy under
REAL randomized action latency is approaching what a policy achieves with
*no latency at all*.

**Honest, corrected bottom line for the whole action-latency
investigation**: the earlier six-approach comparison at 2M already showed
a real, sharp architectural distinction (flat per-step augmentation vs.
carrying state across steps); this continuation shows that distinction
was understating the world-model approach's ceiling specifically -
`recurrent` was seed/budget-checked to have genuinely plateaued at
0.08-0.11 (two seeds, two budgets, tight agreement), while
`worldmodel_fix` was still climbing at the point it was first reported
and, given more of the exact same budget increment that failed to help
`oracle_fix` or `recurrent` further, closed most of the remaining gap to
the no-latency baseline.

**Correction (2026-07-30) to the claim just above**: "close to solving
the task under real action latency" was imprecise in a way that matters.
Every eval/sweep in this entire investigation, including the 0.66-0.85
number above, uses `action_latency_range=None` at eval time - it measures
whether training under randomized delay produces a policy that
*generalizes to the no-delay case*, not performance with delay actually
present at test time. Milav's catch, flagged specifically because this
result is now good enough to make hardware transfer a live question and
that's the number that actually matters before any such discussion.

### Latency-ON vs. latency-OFF eval, same checkpoint (2026-07-30)

Added `--stage eval` (no training - re-runs the robustness sweep against
an already-trained checkpoint) and `_worldmodel_sweep_wrapper`'s new
`latency_range` parameter, then ran the 4M `worldmodel_fix` checkpoint
through the *identical* sweep (same 5 physics corners, same 10 episodes,
same world-model belief augmentation) twice - once with
`action_latency_range=None` (the convention used everywhere above) and
once with it set to `ACTION_LATENCY_RANGE`, matching training exactly:

| point | latency-OFF upright_frac | latency-ON upright_frac | OFF reward | ON reward |
|---|---|---|---|---|
| (0.9, 0.8, 0.75) | 0.83 | 0.32 | -314 | -1007 |
| nominal (1.0, 1.0, 1.0) | 0.93 | 0.51 | -188 | -504 |
| (1.1, 1.2, 1.25) | 0.65 | 0.22 | -553 | -936 |
| (0.9, 1.2, 0.75) | 0.84 | 0.30 | -323 | -1207 |
| (1.1, 0.8, 1.25) | 0.63 | 0.32 | -561 | -829 |
| **mean** | **0.775** | **0.333** | | |

**Real, substantial, honestly-reported gap**: latency-ON performance is
~43% of latency-OFF (0.333 vs. 0.775 mean upright_frac) - roughly halved
at nominal (0.93 -> 0.51). This is not "comparable, strong additional
confirmation" - the earlier headline number materially overstated
performance under the condition that actually matters for hardware.

**But also not a collapse, and this matters just as much**: 0.22-0.51
under real randomized delay is still dramatically better than every
other approach's *latency-OFF* number (the easier condition) -
`latency_only` (0.00-0.03), `history_fix` (0.02-0.10), `oracle_fix`
(0.00-0.02), `belief_fix` (0.00-0.003), `recurrent` (0.08-0.11 at its
best). None of those were re-tested latency-ON here, but since they were
already near the 0.00 floor at the *easier* latency-OFF condition, and
latency-ON is a harder-or-equal condition for a policy that saw the same
training distribution either way, there's no plausible way their
latency-ON numbers would be higher - the comparison holds without
needing to re-run them. The world-model belief state gives the policy
genuine, real delay-compensation capability, not just a lucky
zero-delay-only skill that happened to score well under an eval
convention that never tested what it was actually trained for - it's
just meaningfully less complete than the headline number suggested.

**Honest, corrected bottom line**: `worldmodel_fix` remains the clear
best approach in this investigation by a wide margin, and the mechanism
(explicit-prediction-objective belief state) is validated as doing real
work under the actual deployment-relevant condition, not just an eval-
convention artifact. But "close to solving the task" was wrong - under
real latency, nominal performance is 0.51, not 0.93, and the worst corner
drops to 0.22. Whether to extend to 6M (the original next step being
considered) should be weighed against this corrected number, not the
latency-OFF one - a candidate follow-up worth flagging: track upright_frac
under BOTH conditions during any future continuation, not latency-OFF
alone, so this gap doesn't silently reappear.

### Continuation, 4M→6M (2026-07-30): extending further did NOT help, and off-nominal robustness got meaningfully worse

Milav's call, tracking both latency conditions this time as flagged
above. `--continue-from` the 4M checkpoint to 6M, then both the built-in
latency-OFF sweep (from the training run itself) and a separate
`--stage eval --eval-latency` pass on the resulting checkpoint:

| point | 4M OFF | 6M OFF | 4M ON | 6M ON |
|---|---|---|---|---|
| (0.9, 0.8, 0.75) | 0.83 | 0.50 | 0.32 | 0.17 |
| nominal | 0.93 | 0.80 | 0.51 | **0.51** |
| (1.1, 1.2, 1.25) | 0.65 | 0.25 | 0.22 | 0.13 |
| (0.9, 1.2, 0.75) | 0.84 | 0.49 | 0.30 | 0.42 |
| (1.1, 0.8, 1.25) | 0.63 | 0.28 | 0.32 | 0.14 |
| **mean** | **0.775** | **0.463** | **0.333** | **0.276** |

**This is a real regression, not noise dressed up as one - checked
against the raw eval log, not just the sweep summary**: the EvalCallback's
own nominal-only tracking through the 4M-6M window stayed healthy and
stable (Q1 -241 -> Q2 -171 -> Q3 -172 -> Q4 -200, last-10 -284 to -149,
no sign of collapse) - so this isn't a training blowup in the ordinary
sense. But the *held-out physics-corner* sweep tells a different story:
mean upright_frac dropped in both conditions (OFF: 0.775 -> 0.463, ON:
0.333 -> 0.276), and two of the five corners ((0.9,0.8,0.75) and
(1.1,0.8,1.25)) show genuine instability that wasn't there at 4M -
extreme variance (std up to 3333, one single episode as low as -12,189
reward) alongside otherwise-reasonable upright_frac, consistent with
"usually fine, occasionally catastrophic" rather than uniformly worse.

**Plausible mechanism, not just "it got worse"**: training itself has
always held physics at a true no-op (mass/damping/gear fixed at nominal
the entire time, across every experiment in this whole investigation) -
the 5 sweep corners are held-out generalization checks the policy never
trains against. Continuing to train at fixed nominal physics for 2M more
steps plausibly let the policy specialize further toward nominal dynamics
specifically, actively trading away robustness to the untrained-for
corners it isn't optimizing for - overfitting via overtraining, not a
generic "more budget stopped helping" plateau (which would show flat
numbers, not a corner-specific regression with new catastrophic tail
episodes). The nominal-latency-ON number holding exactly flat (0.51 ->
0.51) while the corner mean drops is consistent with this: nominal is
what training actually optimizes, and it neither improved nor regressed;
the corners it doesn't train against are what got worse.

**Honest bottom line**: the 4M checkpoint is the better artifact of the
two, not 6M - this continuation should be treated as a completed,
informative negative result, not extended further along the same
recipe. Consistent with the pattern already seen twice elsewhere in this
project (`oracle_fix`'s 2M->4M, G1's 4M->6M): "more budget keeps paying
off" does not generalize past one continuation, and this case adds a
sharper, more specific lesson - for a policy trained at fixed nominal
physics, overtraining doesn't just plateau, it can measurably erode
held-out robustness while the metric actually being optimized (nominal
performance) looks unchanged. Worth carrying forward: report robustness-
sweep numbers, not just nominal/training-eval numbers, whenever deciding
whether a continuation helped - nominal alone would have hidden this
entirely.

**Milav's decision (2026-07-30)**: use the 4M checkpoint going forward as
this investigation's reference artifact, not 6M -
`runs/sac_rotarypendulum_noiseonly_latency_only_worldmodel_fix_1785357989/final_model.zip`
(world model: `runs/belief_worldmodel_stage2_1785352043/world_model.pt`).
Its numbers: upright_frac 0.775 mean / 0.93 nominal (latency-OFF), 0.333
mean / 0.51 nominal (latency-ON, the deployment-relevant condition).

Not acting further - waiting for direction, per the current workflow.

### Physics DR + world-model belief fix, trained from scratch (2026-07-30): a clean, informative negative result that maps onto an already-root-caused failure mode

Milav's call: the whole latency investigation trained with physics held
at NO_OP - directly why the 6M continuation's overfitting hurt the
never-trained-on sweep corners. Rather than routing around that, combine
physics DR (`MASS_RANGE`/`DAMPING_RANGE`/`GEAR_RANGE`, same ranges every
other track in this project uses) with the validated world-model belief
mechanism. Added `--physics-dr` and `--stage check-transfer` to
`diag_rotary_pendulum_worldmodel.py` (smoke-tested end to end, including
`--continue-from` combined with `--physics-dr`, before any real run).

**Transfer check, decisively positive - no retraining needed**: evaluated
the EXISTING (nominal-physics-trained) world model against 500 fresh
episodes collected under real continuous physics randomization (not the
5 fixed sweep corners - true per-episode sampling, matching what the RL
training env would actually see). Per-dim R^2: `[0.83, 0.44, 0.63, 0.38,
0.62]`, aggregate 60.8% MSE reduction vs. naive - matching, and on some
dimensions exceeding, the original nominal-only validation (`[0.775,
0.551, 0.597, 0.289, 0.51]`, 50.4% reduction). The world model's short-
horizon dynamics prediction generalizes cleanly across this physics
range without modification.

**RL result: a clean floor, both latency conditions** - trained plain SAC
from scratch (2M steps, `--physics-dr`, reusing the existing world model
unmodified) and swept both latency-OFF and latency-ON, checked against
the raw eval `.npz` (Q1->Q4: -1719 -> -1276 -> -1218 -> -1221, genuinely
converged/flat by Q3, not still improving) and both `robustness_sweep.json`s:

| condition | upright_frac range | nominal |
|---|---|---|
| latency-OFF | 0.01-0.03 | 0.01 |
| latency-ON | 0.00-0.05 | 0.00 |

Essentially back to `latency_only`'s original floor (0.00-0.03) - all of
the 4M reference checkpoint's hard-won latency-compensation competence
(0.775 mean latency-OFF, 0.333 mean latency-ON) is gone, despite reward
improving substantially through training (Q1 -1719 -> Q4 -1221) and the
world model itself being validated as predicting the wider physics
distribution just fine.

**This is not a new, unexplained failure - it's the same one this
project already root-caused** (see "SAC+DR from scratch: a real training
failure, root-caused," 2026-07-27, above): training SAC+DR completely
from scratch means learning swing-up, balance, physics-robustness, AND
(here, additionally) latency-compensation all simultaneously - already
shown to get stuck at upright_frac=0.00 even WITHOUT the latency
complication. That earlier work's own mitigation was curriculum-style:
continue training an already-successful policy with DR turned on, rather
than learning everything at once (`sac_rotarypendulum_finetune_dr_run1`
and friends). This run trained fresh `SAC()` from step 0 under the full
combined difficulty instead of warm-starting from the 4M checkpoint's
already-excellent latency-compensation skill - the same "learn
everything at once" setup already known to fail on this exact codebase,
just with one more difficulty axis stacked on.

**Honest bottom line**: physics DR did not simply "fail to combine" with
the world-model belief fix - the belief mechanism itself (world model
transfer) is unaffected and validated; the RL training recipe (from
scratch, all difficulties at once) is what's known-bad here, independent
of the belief-state question this whole investigation has been about.
This isn't evidence against the world-model approach.

**My view for the next step** (not acted on - waiting for direction):
the well-motivated fix, directly following this project's own established
pattern, is a curriculum continuation - `--continue-from` the 4M
reference checkpoint with `--physics-dr` turned on, so the policy only
has to adapt its already-working latency-compensation to physics
variation, not learn both from nothing. Not run here.

### Curriculum continuation, confirmed (2026-07-30): physics DR + world-model belief fix works when warm-started

Milav's call: run the curriculum fix just proposed - `--continue-from`
the 4M reference checkpoint, `+2M` steps (target 6M), `--physics-dr`
turned on this time, same unmodified world model (already validated to
transfer). Checked against the raw eval `.npz` for this run's own
4M-6M window (Q1 -450 -> Q2 -309 -> Q3 -293 -> Q4 -269, last-10 -343 to
-246 - genuine improvement, gently still moving at the end but far more
modest than the original nominal-only 2M->4M continuation's dramatic
climb) and both `robustness_sweep.json`s:

| | 4M reference (nominal-physics-trained, corners held-out) | curriculum (+2M physics-DR, corners now IN-distribution) |
|---|---|---|
| latency-OFF mean | 0.775 | **0.831** |
| latency-OFF nominal | 0.93 | 0.867 |
| latency-ON mean | 0.333 | **0.552** |
| latency-ON nominal | 0.51 | 0.529 |

**Decisive confirmation of the curriculum hypothesis**: latency-ON mean -
the deployment-relevant number - jumped from 0.333 to 0.552 (+66%
relative), the largest single improvement to that number anywhere in this
investigation since the original 2M->4M continuation. latency-OFF mean
held steady or improved slightly (0.775 -> 0.831); nominal numbers in
both conditions stayed essentially flat (0.93->0.87, 0.51->0.53) - the
gain came specifically from the corners that are now in-distribution
(e.g. latency-ON's worst corner improved from the 4M reference's 0.22 to
0.31, and the best off-nominal corner reached 0.77), exactly the
robustness the 6M-nominal-continuation finding showed was missing and
exactly what physics DR should fix.

**What this establishes, precisely**: the from-scratch physics-DR run's
collapse (upright_frac ~0.00-0.05) was correctly diagnosed as the
already-known "learn everything simultaneously from nothing" failure
mode, not a problem with combining physics DR and the world-model belief
mechanism. Warm-starting from an already-competent latency-compensating
policy and letting it ADAPT to physics variation, rather than learn both
from scratch, works - directly reusing this project's own established
curriculum pattern, now confirmed on this harder combined problem too.

**Honest bottom line**: this is now the best-validated policy in the
whole investigation - the previous 4M reference's numbers were measured
at held-out corners it never trained against; this one's corners are
genuinely in-distribution, so 0.831/0.552 (mean, OFF/ON) is a more
trustworthy estimate of real robustness than the 4M reference's
0.775/0.333 ever was, not just a bigger number. The reward curve was
still gently improving at 6M (Q3->Q4 -293->-269), so a further
`--continue-from` extension is plausible but with much more modest
expected gains than earlier continuations in this investigation, given
how close this window already came to converging.

### Second curriculum extension, 6M→8M (2026-07-30): the latency-ON gain kept compounding, and got more uniform

Milav's call after independently verifying the 6M numbers matched exactly:
extend the same curriculum run by 2M more (`--continue-from` -> target
8M, same `--physics-dr`, same unmodified world model). Checked against
the raw eval `.npz` for this run's own 6M-8M window (Q1 -346 -> Q2 -352
-> Q3 -317 -> Q4 -253, last-10 -238 to -168 - largely converged/flat
through the middle, a modest further gain at the end, consistent with
the "much more modest expected gains" prediction) and both
`robustness_sweep.json`s:

| | 4M reference (held-out corners) | 6M curriculum (in-dist.) | 8M curriculum (in-dist.) |
|---|---|---|---|
| latency-OFF mean | 0.775 | 0.831 | 0.818 |
| latency-OFF nominal | 0.93 | 0.867 | 0.856 |
| latency-ON mean | 0.333 | 0.552 | **0.663** |
| latency-ON nominal | 0.51 | 0.529 | **0.688** |
| latency-ON worst corner | 0.22 | 0.31 | **0.592** |

**latency-OFF essentially flat 6M->8M** (0.831 -> 0.818, within sweep
noise) - that number has plateaued. **latency-ON kept improving, and the
improvement this time was specifically in uniformity, not just the
average**: worst corner nearly doubled (0.31 -> 0.59), and the full
per-corner spread tightened from a wide 0.31-0.77 at 6M to a much more
consistent 0.59-0.71 at 8M. This is a qualitatively different kind of
gain than earlier continuations in this investigation (which mostly
moved the mean/nominal) - here the extra budget went into closing the
worst-case gap specifically, which is arguably the more important number
for any eventual hardware transfer (worst-case reliability, not just
average performance).

**Honest bottom line**: the curriculum-trained policy at 8M is the best
result in this entire investigation on every measure that matters most -
latency-ON mean (0.663), latency-ON nominal (0.688), and critically
latency-ON worst-case (0.592, now respectably far from 0). latency-OFF
has plateaued; latency-ON had not fully converged even at 8M (Q4 was
still the best quartile in the 6M-8M window), so further extension
remains plausible, but the diminishing-and-then-reconverging pattern
already seen elsewhere in this project (`oracle_fix`, the original
nominal `worldmodel_fix`) means this shouldn't be assumed to continue
indefinitely without checking.

### Third curriculum extension, 8M→10M (2026-07-30): the predicted caveat happened - a real regression, worst corner hit hardest

Milav's call, extending the same trend one more increment. Checked
against the raw eval `.npz` for this run's own 8M-10M window (Q1 -342 ->
Q2 -287 -> Q3 -330 -> Q4 -297 - noisy, no clear trend either direction,
unlike the clean climbs of earlier extensions) and both
`robustness_sweep.json`s:

| | 6M curriculum | 8M curriculum | 10M curriculum |
|---|---|---|---|
| latency-OFF mean | 0.831 | 0.818 | **0.738** |
| latency-OFF nominal | 0.867 | 0.856 | 0.788 |
| latency-ON mean | 0.552 | 0.663 | **0.494** |
| latency-ON nominal | 0.529 | 0.688 | 0.616 |
| latency-ON worst corner | 0.31 | 0.592 | **0.264** |

**This is a real regression, not sweep noise dressed up as one** - it
lands on every number, in the direction the previous writeup explicitly
flagged as a risk ("shouldn't be assumed to continue indefinitely without
checking"). latency-ON mean dropped from 0.663 to 0.494 (below even the
6M value), and the worst corner - the exact number the 6M->8M extension
had specifically improved - collapsed from 0.592 back to 0.264, worse
than 6M's 0.31. The training-eval reward log staying noisy-but-flat
through 8M-10M (no visible collapse there) means, once again, that
nominal/training-eval tracking alone would have completely hidden this -
the same lesson from the earlier nominal-only 4M->6M finding, now
repeated in this curriculum context too.

**Honest, corrected bottom line**: **the 8M curriculum checkpoint is the
best artifact from this whole line, not 10M** -
`runs/sac_rotarypendulum_noiseonly_latency_only_worldmodel_fix_physicsdr_1785391298/final_model.zip`.
Third data point in this project (after `oracle_fix`'s 2M->4M and the
original nominal `worldmodel_fix`'s 4M->6M) where a continuation that
paid off stopped paying off on the very next increment, and second time
specifically where the regression hit robustness/worst-case numbers while
leaving nominal-style tracking comparatively unbothered. Worth treating
as a standing pattern for this project now, not a one-off surprise each
time: **check the robustness sweep after every continuation, not just
reward**, and expect a payoff window of roughly one-to-two continuations
before diminishing returns turn into real regressions.

Not acting further - waiting for direction, per the current workflow.

**Milav's decision (2026-07-30): this line of investigation is closed for
now.** Confirmed the 8M curriculum checkpoint as this project's reference
artifact for the action-latency+physics-DR problem, not 10M -
`runs/sac_rotarypendulum_noiseonly_latency_only_worldmodel_fix_physicsdr_1785391298/final_model.zip`
(world model unchanged throughout:
`runs/belief_worldmodel_stage2_1785352043/world_model.pt`). Its numbers:
latency-OFF mean 0.818 / nominal 0.856; latency-ON (deployment-relevant)
mean 0.663 / nominal 0.688 / worst-corner 0.592.

**Full arc of this investigation, for future reference**: `latency_only`
(0.00-0.03) -> `history_fix`/`oracle_fix`/`belief_fix` (all flat-policy
per-step augmentation variants, all floored near zero regardless of
information accuracy) -> `recurrent` (0.08-0.11, real but plateaued
architectural improvement) -> `worldmodel_fix` (explicit-prediction-
objective belief state, 0.66-0.85 latency-OFF / 0.22-0.51 latency-ON at
4M - the first approach to meaningfully beat the floor) -> physics DR
combined in, from-scratch collapse traced to an already-known "learn
everything at once" failure mode -> curriculum continuation from the 4M
checkpoint fixed it, peaking at 8M (latency-ON mean 0.663, worst-corner
0.592) before a real regression at 10M. Reusable lessons banked along the
way: normalize world-model training per-dimension and predict deltas,
not absolute values; test latency-ON not just latency-OFF before treating
a result as deployment-relevant; check the robustness sweep after every
continuation, not just reward, and expect diminishing returns within
1-2 continuations.

## Tier 5 (Stage 2): SO-101 arm sim — real model verified, own env built (2026-07-25)

The community SO-100/SO-101 MuJoCo sim ecosystem turned out to be
fragmented and mostly small/unmaintained (`lachlanhurst/so100-mujoco-sim`:
33 stars, last pushed 2025-04-23; several 0-1-star forks). Checked whether
the official `huggingface/lerobot` (26k stars, pushed same day) bundles its
own MuJoCo sim — it doesn't natively. Landed on
`EE5108-DigitalTwins/lerobot_mujoco_sim` (recently pushed, vendors the real
SO-101 hardware model), cloned into `references/`.

**Hit a real, unresolvable-without-sudo blocker in that repo's own
tooling, not the model itself**: its `mujoco_env.y_env.SimpleEnv` class
unconditionally creates a GLFW window in `__init__`, even for supposedly
headless use. Neither of the two standard headless-rendering workarounds
are available on this machine and neither can be installed without sudo
(already established this session has no interactive sudo):
`libosmesa6` isn't installed (`MUJOCO_GL=osmesa` fails at the OpenGL
binding layer) and `Xvfb` isn't installed either (`MUJOCO_GL=egl` gets
further but then GLFW itself still hard-fails with "DISPLAY environment
variable is missing").

Rather than get stuck on that repo's specific tooling, checked whether the
actual asset (the thing that matters) was usable standalone: loading
`asset/scene_so101_y.xml` with plain `mujoco.MjModel.from_xml_path()`
**works correctly** (`nq=34, nv=30, nu=6` — 6 arm actuators + 4 free-
floating pick-and-place blocks). (One dead end ruled out en route: the
vendored `third_party/SO-ARM100` copy only contains Onshape CAD-export
metadata `.part` files, not real mesh geometry — not usable directly,
unrelated to the osmesa/Xvfb issue.)

Built `rlsim/so101_env.py`: a minimal, standard `gymnasium.MujocoEnv`
subclass directly on that asset (same pattern as every other custom-env
integration in this project — Ant barrier-shaping, MAML's ported envs),
registered as `SO101Reach-v0`. Task: move the gripper to a randomly-placed
target (a `mocap` body already present in the scene, repositioned each
episode via `data.mocap_pos` — no XML changes needed). Deliberately the
simplest first SO-101 result, mirroring how Metaworld's `reach-v3` was
this project's first manipulation milestone before attempting pick-place.
Caught and fixed one real bug before training: `MujocoEnv` auto-derives
`action_space` from `actuator_ctrlrange` directly, but the first version of
`step()` additionally treated actions as pre-normalized to `[-1,1]` and
rescaled them again — a double-scaling bug, fixed by removing the
redundant rescale and using the actuator-range action space directly
(matching how Ant/HalfCheetah already work in this project).

**DONE, verified** (500k-timestep PPO run, 101 eval points,
`runs/ppo_so101_reach_run1/`): reward curve shows genuine, clean
convergence — Q1 -22.3 → Q2 -12.7 → Q3 -6.4 → Q4 -3.8, last 10 eval
points stable in the -1.6 to -5.3 range. Checked actual task success
rather than trusting the improving reward alone (the Metaworld lesson,
applied here too): **90% success (27/30)** on a fresh 30-episode eval
with randomized target positions. This is genuinely the real SO-101
hardware model (not a placeholder), running without any GPU-vendor-
specific rendering dependency, and now has a working first policy to
build on — ready to reuse the domain-randomization wrapper for the actual
Stage 2 sim-to-real target once this reach task is joined by something
closer to real deployment (pick-place, or direct porting to real SO-101
joint limits/dynamics).

## Tier 5 (Stage 3): quadruped locomotion on the real Unitree Go2 — DONE (2026-07-25)

Per the roadmap's explicit preference: tried the real Go2 model via
`loco-mujoco` first (already verified working — see Tier 4/reconnaissance
notes above) rather than falling back to a generic quadruped, and it
worked without needing the fallback.

`rlsim/train_go2.py`: `loco_mujoco`'s `GymnasiumWrapper("UnitreeGo2")`,
wrapped in the **same, unchanged** `DomainRandomizationWrapper` built for
the pendulum (Stage 1) — mass ×[0.8,1.2], damping ×[0.7,1.3], friction
×[0.7,1.3], gear ×[0.9,1.1], 0.01-std observation noise, resampled every
episode — genuinely reused across a completely different robot and
physics backend (MuJoCo native bindings via loco-mujoco vs. gymnasium's
own MujocoEnv elsewhere), not rebuilt. Trained vanilla locomotion (no
reward shaping) deliberately, directly informed by the Milestone 6
barrier_shaping transfer-failure finding: this is the real baseline any
future shaping experiment on Go2 needs to beat, not an assumed one.

**Verified** (2M-timestep PPO run, 401 eval points,
`runs/ppo_go2_dr_run1/`, eval always on **plain**, non-randomized physics
so the number is comparable to a nominal deployment): genuine, strong
improvement — Q1 88 → Q2 147 → Q3 205 → Q4 323, last 10 eval points
noisier but clearly higher (287-501, max 696 across the run). Real
locomotion capability learned despite physics varying every training
episode.

**Robustness sweep** (`rlsim/go2_robustness_sweep.py`, same held-out-
corner pattern as the pendulum's, 10 episodes per point,
`runs/ppo_go2_dr_run1/robustness_sweep.json`) — closing the gap flagged
in the original commit:

| point | mean | std | min | max |
|---|---|---|---|---|
| all-low (mass 0.8, damping 0.7, friction 0.7, gear 0.9) | 368 | 310 | 75 | 951 |
| nominal | 291 | 151 | 190 | 587 |
| all-high (mass 1.2, damping 1.3, friction 1.3, gear 1.1) | 268 | 116 | 170 | 482 |
| mixed corner (low mass/friction, high damping/gear) | 291 | 116 | 130 | 431 |
| mixed corner (high mass/friction, low damping/gear) | 259 | 259 | 97 | 774 |

Reported honestly, not oversold: unlike the pendulum's perfect zero-
variance sweep, this shows **real, substantial variance at every point**
(std 115-310) — expected and appropriate for a genuinely harder
locomotion task, not a red flag on its own. The important, actually-
checked claim is that **no corner shows catastrophic failure**: every
single point's *minimum* observed episode reward stays substantially
positive (75-190), and the policy doesn't collapse at either extreme of
the randomization range (if anything, the all-low corner scores highest
on average, though also noisiest). This is now genuinely comparable in
rigor to the pendulum's Stage 1 verification, not a lesser, hand-waved
version of it.

## Realistic-simulation pass (2026-07-25, in progress)

Milav's follow-up after Stage 1-3 + curriculum completion: build real
confidence in the simulation before spending money on hardware, rather
than assuming today's sim results transfer. Priority order given: (1)
ground domain-randomization ranges in literature rather than guesses, (2)
Go2 robustness sweep (done above, was the most direct pre-existing gap),
(3) more realistic sensor noise/latency modeling, (4) wire the control
bridge harness into a real eval pipeline, (5) check physics-fidelity
sensitivity for contact-rich tasks. Standing rule as always: don't claim
an improvement without checking it against real data.

### Domain-randomization ranges grounded in literature (2026-07-25)

Web search across sim-to-real legged-robot/manipulation papers rather
than picking ranges arbitrarily. Findings (cited in
`rlsim/domain_randomization.py`'s module docstring):
- **Friction**: commonly randomized ~0.5-1.25x nominal (rubber-to-carpet
  range) or ~0.7-1.3x in other work.
- **Motor strength / gear**: ~0.9-1.1x (conservative) up to ~0.5-1.5x
  (aggressive); this project uses a middle-ground ~0.8-1.2x default.
- **Mass**: base/trunk mass commonly randomized ~±20%.
- **Actuator command latency**: 0-3ms up to 0-10ms delay reported across
  studies — a real, previously-missing gap (every prior run in this repo
  stepped physics with zero command delay).
- **Sensor noise is channel-specific, not flat**: real encoder/IMU noise
  differs by an order of magnitude between position-like channels
  (~±0.01 rad) and velocity-like channels (~±0.2 rad/s) — the original
  `DomainRandomizationWrapper` applied one flat `obs_noise_std` to every
  observation dimension, which doesn't reflect this.

`rlsim/domain_randomization.py` rewritten accordingly:
`obs_noise_std` now accepts either a scalar (old behavior, kept for
backward compatibility) or a per-channel array; new `action_latency_range`
parameter models 0-N whole-control-step command delay via a small FIFO
action buffer, resampled every episode alongside the existing
mass/damping/friction/gear randomization.

### Pendulum retrained with realistic per-channel noise + latency

`rlsim/train_pendulum_dr.py` updated: `OBS_NOISE_STD` changed from a flat
scalar `0.01` to `np.array([0.01, 0.01, 0.2, 0.2])` (matching
`InvertedPendulum-v5`'s `[cart_x, pole_angle, cart_x_vel, pole_angular_vel]`
layout — position channels get the small literature noise, velocity
channels the larger one); `ACTION_LATENCY_RANGE = (0, 2)` added; friction
range widened to (0.5, 1.25) and gear to (0.8, 1.2) to match the new
literature-grounded defaults.

**Verified** (300k-timestep PPO run, `runs/ppo_invpend_dr_realistic_run1/`):
training eval curve stayed noisy throughout (mean_reward oscillating
708-908 with std 270-480 near the end) — unlike the original (pre-realistic)
run, which converged to a clean, stable 1000. This was a real signal worth
chasing, not glossed over.

The training script's own `robustness_sweep()` (via `fixed_params_env()`)
showed a perfect 1000/1000 at every physics corner — identical to the
original run — but checking the code confirmed **this sweep never applies
observation noise or action latency at all**; `fixed_params_env()` only
mutates mass/damping/friction/gear. So that unchanged result is not
evidence the realistic additions are harmless — it's testing exactly the
same thing the original run already passed, and says nothing new.

Built `rlsim/eval_pendulum_noise_latency.py` to isolate noise/latency from
physics (nominal physics held fixed, only noise on/off and one of 3 fixed
latency values varied per point, 20 episodes each — not the training
range's random resampling, so each point is a clean single condition):

| noise | latency (steps) | reward mean | std | min | max |
|---|---|---|---|---|---|
| off | 0 | 1000.0 | 0.0 | 1000.0 | 1000.0 |
| off | 1 | 1000.0 | 0.0 | 1000.0 | 1000.0 |
| off | 2 | 1000.0 | 0.0 | 1000.0 | 1000.0 |
| on | 0 | 1000.0 | 0.0 | 1000.0 | 1000.0 |
| on | 1 | 1000.0 | 0.0 | 1000.0 | 1000.0 |
| **on** | **2** | **57.7** | **30.8** | **10.0** | **104.0** |

A real, reproducible failure mode: neither sensor noise alone nor 2-step
action latency alone degrades the policy at all, but **the combination**
collapses performance by ~95%. Re-checked across 3 additional RNG seeds
(mean 44.2, 57.9, 43.5 — all badly degraded, not a one-off unlucky
episode) — this is genuine, not sampling noise. It also explains the
noisy training-eval curve above: the eval env used the same randomized
wrapper, so noise+latency=2 episodes occurred throughout training and
dragged the mean down the whole time, exactly consistent with what's
found here. **Honest bottom line**: the more realistic domain
randomization didn't just fail to break anything (as the physics-only
sweep falsely suggested) — it surfaced a real combined-failure-mode
vulnerability that the original, less realistic setup could never have
exposed, since it never modeled latency or per-channel noise at all. This
is exactly the kind of gap a "more realistic simulation" pass exists to
find before real hardware does.

### Go2 retrained with realistic per-channel noise + latency

`rlsim/train_go2.py` updated with a 38-channel noise array derived from
UnitreeGo2's actual observation layout (verified 2026-07-25 by inspecting
a real `reset()` call, not assumed): height(1) + quaternion(4) + 12 joint
positions get the small ~0.01 literature noise; base linear/angular
velocity(6) + 12 joint velocities get the larger ~0.2 noise; the remaining
3 channels (a projected-gravity-style term, non-zero at rest, confirmed by
inspecting real reset output) get an intermediate 0.05. Same
`ACTION_LATENCY_RANGE = (0, 2)` added as the pendulum.

**Verified** (2M-timestep PPO run, 401 eval points, `runs/ppo_go2_dr_realistic_run1/`):
learns real locomotion (Q1 84 → Q2 141 → Q3 158 → Q4 187, max 379 across
the run) but plateaus noticeably lower than the original, less realistic
run (Q4 187 vs. 323, max 379 vs. 696) — the added noise/latency genuinely
makes the task harder, as expected, not a regression to fix.

Physics-corner sweep (`go2_robustness_sweep.py`, same physics-only limitation
as the pendulum's — no corner catastrophically fails, means 115-461 across
the 5 held-out corners) re-run against this model. Since that sweep is
physics-only (confirmed the same way as the pendulum's — `make_env(domain_rand=False)`
never applies noise/latency), built `rlsim/eval_go2_noise_latency.py`
(same isolation pattern as the pendulum's) to check noise/latency
specifically: nominal physics, noise on/off × latency ∈{0,1,2}, 15
episodes/point.

| noise | latency | reward mean | std | min | max |
|---|---|---|---|---|---|
| off | 0 | 236.9 | 236.9 | 49.9 | 995.4 |
| off | 1 | 178.0 | 71.2 | 55.7 | 296.3 |
| off | 2 | 192.9 | 160.1 | 70.3 | 739.5 |
| on | 0 | 189.2 | 130.8 | 34.8 | 435.7 |
| on | 1 | 312.6 | 141.9 | 48.6 | 613.9 |
| on | 2 | 150.6 | 84.8 | 71.0 | 392.6 |

**Genuinely different result from the pendulum, checked the same way**:
no single noise/latency combination collapses Go2's performance the way
noise+latency=2 collapsed the pendulum's (1000→~50, a ~95% drop). Every
Go2 condition stays in the same broad, noisy 150-310 mean range —
re-confirmed at noise+latency=2 (the pendulum's worst point) across 2
more seeds (140.8, 247.2 — same range, not a hidden collapse). Honest
reading: Go2's baseline locomotion is already noisy/high-variance at
every physics corner (established in the earlier robustness sweep), so a
similar-magnitude vulnerability would be harder to see against that
backdrop than it was against the pendulum's previously-perfect
zero-variance baseline — this doesn't rule out a real weak point, but no
evidence of one at the granularity tested here.

### Control bridge wired into a real eval pipeline (2026-07-25)

Gap explicitly flagged: `rlsim/control_bridge.py` existed and passed its
own timing self-test, but had never been used to actually score a trained
policy — only a random-action policy, timing-only. `rlsim/control_bridge_eval.py`
runs a real trained model (`runs/ppo_invpend_dr_run1/final_model.zip`)
through the *exact* `ControlBridge`/`SafetyLimits`/`SimControlInterface`
code path real hardware will use, at the env's real control rate (25Hz,
`dt=0.04`), with action-rate clamping and obs-bounds e-stop active — not
just stepping the env directly.

**Verified**: 20/20 episodes score a perfect 1000.0/1000.0 reward through
the bridge (identical to the model's known native SB3 eval number), with
clean timing at 25Hz over a 10s run — 0 overruns, mean tick 1.6ms, max
tick 12.0ms, all well under the 40ms budget. Confirms the harness doesn't
silently degrade policy performance before anything hardware-side depends
on it.

### Physics-fidelity sensitivity check on contact-rich locomotion (2026-07-25)

Question: does a finer MuJoCo integration timestep (more sub-steps per
control tick, same control rate — frame_skip scaled inversely with
timestep so the policy's outer control dt is unchanged) change a trained
policy's task performance? Tested on the already-verified Ant-v5
barrier_shaping baseline and bf policies (`runs/ppo_ant_baseline_run1`,
`runs/ppo_ant_bf_run1`) — Ant-v5's default timestep (0.01s) is 5x coarser
than Hopper/Walker2d's (0.002s), the more likely candidate for
fidelity-sensitivity, and the bf variant has an already-documented
reward-hacking finding (exploiting the barrier term via high-frequency
joint jitter — Milestone 6) that a coarse timestep's under-resolved
contact/impact dynamics is a plausible (but until now unchecked) enabler
of. `rlsim/physics_fidelity_check.py`, 20 episodes/point, real (unshaped)
task reward:

| variant | fidelity | reward mean | std | min | joint-vel jitter std |
|---|---|---|---|---|---|
| baseline | nominal (0.01, 100 iters) | 1078.4 | 373.6 | 45.3 | 1.971 |
| baseline | 2x finer (0.005) | 1228.1 | 266.9 | 569.4 | 1.999 |
| baseline | 5x finer (0.002) | 1095.2 | 226.5 | 675.4 | 1.764 |
| baseline | 5x finer + 2x iters (200) | 1109.7 | 252.5 | 564.9 | 1.831 |
| bf | nominal | -105.7 | 119.2 | -332.9 | 5.396 |
| bf | 2x finer | -111.2 | 116.5 | -299.3 | 5.488 |
| bf | 5x finer | -77.5 | 121.3 | -341.6 | 5.393 |
| bf | 5x finer + 2x iters | -51.4 | 101.5 | -266.6 | 5.420 |

**Two real, checked findings, one positive and one negative:**
- **Baseline** (positive finding): finer timestep doesn't change the mean
  much, but substantially reduces variance and worst-case failures (std
  373→227, min 45→675 going from nominal to 5x finer). The coarse default
  timestep does measurably add instability/occasional-failure risk that a
  finer one removes — a genuine physics-fidelity effect worth knowing
  before trusting the nominal-fidelity numbers as final.
- **bf/reward-hacking** (negative finding, reported honestly rather than
  omitted): the joint-vel jitter magnitude stays essentially flat
  (~5.4-5.5) across every fidelity level tested, including 5x finer
  timestep *and* doubled solver iterations, and reward stays solidly
  negative throughout. **The reward-hacking is not a coarse-timestep
  numerical artifact** — it's a real property of the soft barrier-reward
  shaping mechanism itself, not something a more accurate simulator would
  have caught or prevented. This rules out one candidate explanation and
  strengthens the case that Milestone 6's finding reflects a genuine
  mechanism, not a simulation shortcut.

## Environment

See `README.md` for the full venv setup and the two hardware gotchas it
bakes in (`PYTHONNOUSERSITE=1`, LD_PRELOAD for HIP kernels). Metaworld lives
at `/home/milav/code/Metaworld` (top-level, not inside this repo, per its
size) with a small patch committed directly in its own git history.

## Phase 2 (2026-07-25, in progress): CBF hard-filter vs. soft-reward-shaping ablation

After finishing the realistic-simulation pass above, Milav's next
direction: move from curriculum breadth to a real research question -
specific, falsifiable, literature-checked, multi-seed, with a controlled
ablation isolating *why*, not just *that*.

**Literature check** (done before any implementation, per standing
instruction): independently verified two papers Milav's own research
briefing surfaced. **CBF-RL: Safety Filtering Reinforcement Learning in
Training with Control Barrier Functions** (Yang, Werner, de Sa, Ames;
[arXiv:2510.14959](https://arxiv.org/abs/2510.14959), Oct 2025, Caltech) -
confirmed real, validated on Unitree G1, proposes a hard closed-form
discrete-time CBF safety filter specifically to avoid the failure modes
naive soft reward-shaping has. The original `barrier_shaping` paper
(Nilaksh et al., Kolathaya/Jagtap's group,
[arXiv:2403.01410](https://arxiv.org/abs/2403.01410), ICRA 2024) confirmed
as the same group Milav named as a target research area - its abstract
reports only positive results, no discussion of the jitter-exploit found
in Milestone 6. A general literature search for "barrier function reward
shaping joint jitter exploit" found no existing documentation of this
specific failure mode - genuinely appears open, not already solved.
`lzyang2000/cbf-rl-navigation-demo` (their own demo code) checked via the
GitHub API: real, 7 stars, has the exact
train_naive/train_reward_only/train_filter_only/train_cbf ablation
structure described, and - checked directly, not assumed - is **not**
IsaacGym-locked (unlike the earlier dead-end `rl-locomotion-cbf` scaffold);
it's plain PyTorch+gymnasium+`rsl_rl`+`qpth`, but on a simple 2D
point-navigation task, not a legged robot - so only the *technique* is
reused here, adapted to our own Ant-v5 joint-limit barrier, not their code.

**Question**: does replacing `barrier_shaping.py`'s soft reward-shaping
term with a hard, closed-form discrete-time CBF safety filter - on the
*same* barrier function, the *same* Ant-v5 task - eliminate or reduce the
joint-jitter reward-hacking from Milestone 6, under matched training
conditions?

**Implementation**: `rlsim/hard_barrier_filter.py`'s `HardBarrierFilterWrapper`
adapts CBF-RL's own closed-form velocity-space projection (their Eq. 20-21:
project the policy's action onto the CBF-safe halfspace, minimal
correction, not a QP) to our torque-actuated joints. Since Ant has no
off-the-shelf reduced-order velocity control interface (CBF-RL's own
method assumes one, hand-designed per robot), this measures the *real*
local sensitivity of each constrained joint's acceleration to its own
ctrl entry via `mujoco.mj_forward` (a genuine read-only one-step dynamics
evaluation - "same as mj_step but do not integrate in time", verified via
its own docstring) rather than assuming an idealized decoupled linear
model. Smoke tested: near-zero commanded torque triggers rare, small
corrections (mean correction norm 0.014 over 100 steps); a deliberately
aggressive limit-pushing action triggers frequent corrections (30/50
steps) - behaves like a real hard constraint, not a rubber stamp that
never engages.

**Design**: 4 conditions (`rlsim/train_ant_barrier_ablation.py`), same PPO
hyperparameters, matching the demo repo's own ablation split - baseline
(no mechanism), soft_bf (Milestone 6's original reward-shaping),
hard_filter_only (new hard filter, no reward term), hard_filter_reward
(hard filter + the same soft reward term together, CBF-RL's "cbf"
condition). 4 seeds per condition (16 runs total) for real cross-seed
statistics, not single-run anecdotes. Evaluated identically
(`rlsim/eval_ant_ablation.py`) on task reward and the same
`joint_vel_jitter_std` metric from today's physics-fidelity check, so
this result is directly comparable to Milestone 6's and today's earlier
finding.

**Reproducing this exact experiment from a fresh clone**: the aggregated
numbers below are committed at `results/ant_barrier_ablation_results.json`
(not gitignored, unlike `runs/` - deliberately carved out so a third party
can see/cite the real numbers without re-running ~16 GPU-hours of
training; the underlying model checkpoints and eval `.npz` files are
NOT committed, standard practice for multi-GB artifacts). To regenerate
from scratch:

```bash
# Train all 4 conditions x 4 seeds (seeds 0-3), 1M timesteps each, n_envs=4:
for variant in baseline soft_bf hard_filter_only hard_filter_reward; do
  for seed in 0 1 2 3; do
    ./scripts/run.sh python -m rlsim.train_ant_barrier_ablation \
      --variant $variant --seed $seed --timesteps 1000000 --n-envs 4 \
      --run-name ppo_ant_ablation_${variant}_seed${seed}
  done
done

# Aggregate across all 4 seeds (20 eval episodes/point, deterministic policy):
./scripts/run.sh python -m rlsim.eval_ant_ablation --seeds 0 1 2 3 \
  --n-episodes 20 --output results/ant_barrier_ablation_results.json
```

Both scripts seed PPO/numpy/the env's own RNG from `--seed` (see
`train_ant_barrier_ablation.py`'s `make_vec_env(..., seed=args.seed)` and
`PPO(..., seed=args.seed)`), so the same seed set should reproduce
statistically consistent (not bit-identical, given SubprocVecEnv/GPU
nondeterminism) results.

**Final, all 4 seeds complete** (`rlsim/eval_ant_ablation.py`, 20 eval
episodes/point, 16 total training runs at 1M timesteps each):

| variant | reward (mean±std, 4 seeds) | jitter (mean±std, 4 seeds) |
|---|---|---|
| baseline | 1714.2 ± 150.2 | 2.659 ± 0.174 |
| soft_bf | -142.1 ± 587.1 | 5.459 ± 1.100 |
| hard_filter_only | -697.4 ± 186.5 | 1.643 ± 0.501 |
| hard_filter_reward | 620.8 ± 330.1 | 1.696 ± 0.308 |

Per-seed reward/jitter (the 4th seed is where the story got more
interesting than the clean 3-seed trend suggested):

| seed | soft_bf reward | soft_bf jitter | hard_filter_only reward | hard_filter_only jitter | hard_filter_reward reward | hard_filter_reward jitter |
|---|---|---|---|---|---|---|
| 0 | -449.4 | 5.689 | -608.0 | 2.508 | 1048.0 | 2.221 |
| 1 | -730.7 | 6.916 | -935.0 | 1.308 | 373.9 | 1.437 |
| 2 | -212.2 | 5.403 | -801.9 | 1.336 | 233.8 | 1.544 |
| 3 | **823.8** | **3.829** | -444.7 | 1.420 | 827.4 | 1.581 |

Seed 3 broke the pattern the first 3 seeds suggested: soft_bf achieved
*positive* reward and its jitter dropped to 3.83 - still above every
hard-filter seed, but well below its own other 3 seeds (5.4-6.9). Reported
honestly rather than treated as a discardable outlier: soft reward-shaping
is **seed-dependent/bimodal** here, not reliably bad - 3 of 4 seeds land
clearly in the jitter-hacking failure mode, one doesn't. This matches a
general pattern already known in the reward-shaping literature (checked
during the literature pass: reward-shaping policies "can converge to
unwanted behaviors... depending on the seed") - consistent with, though
not identical to, our specific finding.

**Statistical backing** (Welch's t-test, unequal variance, n=4/condition -
small-sample caveats apply, but the pattern is consistent):

- **Jitter**: soft_bf (5.46) is significantly higher than baseline (2.66,
  p=0.020), hard_filter_only (1.64, p=0.0047), and hard_filter_reward
  (1.70, p=0.0071). hard_filter_only vs. hard_filter_reward jitter: **not**
  significantly different (p=0.88) - the hard filter suppresses jitter to
  the same statistically indistinguishable low level whether or not the
  reward term is also present.
- **Reward**: all three barrier mechanisms score significantly worse than
  baseline (p<0.01 in all three comparisons) - none of them improve raw
  task performance over no mechanism at all in this setup (worth noting:
  barrier_shaping.py's own docstring records that the upstream paper only
  validated `use_bf` on Anymal/Arm, not Ant/Humanoid - we're already
  outside the regime the original authors tested). hard_filter_reward's
  reward (620.8) is significantly better than hard_filter_only's (-697.4,
  p=0.0022) - adding the reward term back on top of the hard filter
  recovers real task performance, a genuine, significant effect. soft_bf
  vs. hard_filter_reward reward is **not** significant (p=0.11) - despite
  the large mean gap, soft_bf's own seed-to-seed instability (std=587,
  driven by the seed-3 outlier) is too large to call this difference real
  with only 4 seeds.

**Honest answer to the research question**: replacing the soft
reward-shaping term with a hard, closed-form CBF safety filter
**significantly and consistently reduces joint-jitter** (p<0.01 in every
comparison), regardless of whether the same reward term is also applied
on top - this part of the hypothesis holds up. It does **not** come with
a statistically demonstrated task-reward advantage over soft shaping
given soft shaping's own seed instability - the honest claim is "achieves
much lower jitter at reward parity with soft-shaping's (unstable) mean,"
not "strictly better on both axes."

**A real, evidenced explanation of *why*, not just *that*** (the ablation
Milav asked for): the hard filter alone (`hard_filter_only`) suppresses
jitter to *below even baseline's natural level* (1.64 vs. baseline's 2.66)
while scoring the worst reward of all four conditions - meaning the
filter isn't surgically removing only the exploitable jitter, it's
suppressing more motion than an unconstrained policy naturally uses,
including motion the policy actually needs for effective locomotion. The
reward term's job in `hard_filter_reward` isn't to fight the filter's
jitter-suppression (jitter stays statistically identical to
`hard_filter_only`, p=0.88) - it's to redirect the policy toward *useful*
motion within the filter's tighter, jitter-free action set, which is why
adding it back recovers a large, significant chunk of task reward
(p=0.0022) without reintroducing any jitter. The hard filter and the soft
reward term are solving two different problems here - safety/jitter
suppression and task guidance - and both are needed together to get a
policy that's both non-exploitative and functional.

### Generalization check: does the same pattern hold on HalfCheetah-v5? (2026-07-25, DONE - does not replicate)

Per Milav's explicit prioritization: generalization evidence across a
second task is worth more toward publication-strength than tightening
Ant's confidence interval further, and is cheaper to obtain than jumping
straight to Humanoid. `rlsim/train_ant_barrier_ablation.py` and
`rlsim/eval_ant_ablation.py` generalized to take `--env-id` (see their
git history for the full change, including a real bug caught while
generalizing: the jitter metric's `qvel[6:]` root-skip was correct for
Ant's 6-DOF free-floating root but silently wrong for HalfCheetah's 3-DOF
planar root - fixed before running anything on HalfCheetah, Ant's
already-committed numbers confirmed unaffected). Same 4 conditions, same
PPO hyperparameters, same 4-seed depth as Ant's first pass.

**Reproducing this exact experiment**: aggregated numbers committed at
`results/halfcheetah_barrier_ablation_results.json`. To regenerate:

```bash
for variant in baseline soft_bf hard_filter_only hard_filter_reward; do
  for seed in 0 1 2 3; do
    ./scripts/run.sh python -m rlsim.train_ant_barrier_ablation \
      --variant $variant --env-id HalfCheetah-v5 --seed $seed \
      --timesteps 1000000 --n-envs 4 \
      --run-name ppo_halfcheetah_ablation_${variant}_seed${seed}
  done
done

./scripts/run.sh python -m rlsim.eval_ant_ablation --seeds 0 1 2 3 \
  --env-id HalfCheetah-v5 --n-episodes 20 \
  --output results/halfcheetah_barrier_ablation_results.json
```

**Final, all 4 seeds complete** (16 runs, matching Ant's depth exactly):

| variant | reward (mean±std, 4 seeds) | jitter (mean±std, 4 seeds) |
|---|---|---|
| baseline | 1985.2 ± 812.6 | 10.150 ± 0.173 |
| soft_bf | 3734.2 ± 185.9 | 8.517 ± 0.432 |
| hard_filter_only | 1355.5 ± 31.0 | 9.705 ± 0.631 |
| hard_filter_reward | 3588.8 ± 537.0 | 7.803 ± 0.469 |

**Welch's t-tests (n=4/condition)**:

| comparison | metric | t | p |
|---|---|---|---|
| soft_bf vs. baseline | jitter | -6.08 | 0.0039 |
| soft_bf vs. hard_filter_only | jitter | -2.69 | 0.0408 |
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

**Honest conclusion: the core "hard filter fixes jitter-hacking" finding
does NOT generalize to HalfCheetah in the form it took on Ant - reported
straightforwardly, not reframed to sound like a replication.** Two
concrete, statistically-supported differences:

1. **No jitter-hacking signature to fix.** On Ant, soft_bf had
   significantly the *highest* jitter of all 4 conditions - the
   reward-hacking signature this whole ablation was built to test. On
   HalfCheetah, soft_bf has significantly *lower* jitter than baseline
   (p=0.0039) and lower than hard_filter_only (p=0.041) - the opposite
   ordering. Baseline itself has the highest jitter of all 4 conditions
   here. There is no jitter-hacking pattern on this task for the hard
   filter to be suppressing.
2. **Barrier mechanisms help, not hurt, task reward here.** On Ant, all
   three barrier mechanisms scored significantly worse than baseline. On
   HalfCheetah, soft_bf and hard_filter_reward both score significantly
   *better* than baseline (p=0.030, p=0.034) - only hard_filter_only is
   statistically indistinguishable from baseline (p=0.27, not worse, unlike
   Ant's p<0.0001 collapse).

**What DOES generalize, more narrowly**: hard_filter_only (no reward
guidance) is significantly worse than both soft_bf (p=0.0001) and
hard_filter_reward (p=0.0054) on task reward, on *both* tasks - the hard
filter alone, without the reward term's task guidance, consistently
underperforms. This supports the narrower part of Ant's mechanistic
story (filter and reward solve different problems, both needed together)
even though the specific "jitter exploit" framing doesn't carry over.

**Working hypothesis for why it doesn't generalize** (untested, worth a
targeted follow-up rather than assumed): HalfCheetah's task reward
directly rewards forward velocity, which inherently requires sustained
high-frequency leg-cycling - so baseline's own gait is already
high-jitter by the metric's definition, and there's no "cheap, empty"
jitter left for the barrier term to additionally reward. Ant's gait can
apparently satisfy its own task reward without that much continuous
high-frequency motion, leaving room for the barrier term to be gamed by
adding jitter that isn't otherwise needed. If true, this suggests the
joint-jitter reward-hacking mode is specific to tasks/gaits where
efficient locomotion doesn't already require high joint-velocity
variance - a real, useful scoping condition for when this failure mode
should be expected, not a reason to discard the Ant finding.

## Tier 6 (2026-07-27, in progress): first real attempt at G1/H1-level humanoid locomotion

Per Milav's autonomous-continuation directive: pushed into the
explicitly-"not urgent" Tier 6 frontier item rather than stopping at the
hardware-target work. Checked directly (not assumed) whether loco-mujoco
- already verified working for Go2 - has a real Unitree G1/H1 model:
**yes**, confirmed `UnitreeG1`/`UnitreeH1`/`UnitreeH1v2` all available.
Verified G1's 60-dim observation follows the exact same layout pattern as
Go2's 38-dim one (height+quat+joint_pos+base_vel+joint_vel+3-term gravity
vector), just scaled to G1's 23 actuated joints instead of Go2's 12 -
generalized `rlsim/train_go2.py` accordingly (`--env-id`, `--algo`,
`--continue-from`) rather than writing a near-duplicate script.

**First attempt** (`sac_unitreeg1_dr_run1`, SAC+DR, 2M timesteps, 400 eval
points): real, non-trivial learning signal - reward Q1 19.4 → Q4 32.8
(+70%), episode length (uncapped - episodes end when the humanoid
actually falls, not on a fixed timer) Q1 65.3 → Q4 85.3 steps (+30%),
still climbing with no sign of plateau at the end of the budget. **Honest
characterization**: this is real progress, not a solved policy - G1 is
still falling within ~65-100 steps every episode, nowhere near a stable
standing/walking horizon (compare Humanoid-v5 SAC's episode length pinned
at exactly 1000 with zero variance). A 23-actuator full-size humanoid is
a harder balance problem than Humanoid-v5's 17, and 2M steps clearly
wasn't enough budget even with SAC's demonstrated sample-efficiency edge.

Continuing training from this checkpoint (`sac_unitreeg1_dr_continued_run1`,
+2M more steps via the new `--continue-from` mechanism, reusing what was
already learned rather than restarting) - since the trend was still
climbing, not flat, more budget is a genuinely motivated next step here,
not a repeat of the "just train longer" hypothesis already ruled out
elsewhere (rotary pendulum, waypoint drone) where the curves had already
plateaued.

**Verified this pays off, unlike the rotary pendulum/waypoint cases**:
across the 2M→4M-timestep range (400 eval points), reward Q1 20.6 → Q4
40.3, episode length Q1 69.9 → Q4 98.9 steps - genuine continued
improvement, not a plateau. New records: max episode length 198.1 steps
(exactly double the first run's max of ~99) and max reward 140.7 (double
the first run's max of 70.7). **Honest state**: still real, ongoing
progress, not a converged policy - 198 steps is still far short of a
stable-standing horizon (Humanoid-v5's SAC solution holds exactly 1000
steps with zero variance), but the trend across two consecutive 2M-step
runs (first: +70% reward/+30% ep-length; second: comparable relative
gains again, plus new best-episode records) shows this is a task where
more budget keeps genuinely paying off, unlike the rotary pendulum's DR
case where extending training plateaued instead. A further continuation
is a reasonable next step whenever compute is available; not pursued
further in this pass given the number of concurrent experiments already
running.

**Follow-up continuation reverses the pattern - the "more budget keeps
paying off" trend does NOT hold a third time** (`sac_unitreeg1_dr_continued_run2`,
+2M more steps, 4M→6M, launched 2026-07-27 once compute was available):
across 400 eval points, reward Q1 19.9 → Q2 16.8 → Q3 14.7 → Q4 20.7 -
flat/noisy, no net improvement, actually dipping through the middle two
quartiles before recovering to roughly where it started. New maxima are
both *lower* than the previous run's records: max reward 51.6 (vs. 140.7
at 4M) and max episode length 174.4 (vs. 198.1 at 4M). Chronological eval
trace confirms this isn't a slow decay masked by quartile binning - it's
noisy oscillation in the 9-33 reward / 46-91 step range for the entire
4M-6M range, no directional trend either way.

**Honest, corrected conclusion**: the earlier "more budget keeps
genuinely paying off" claim was true for one continuation (2M→4M) but
did not extrapolate to a second (4M→6M) - two consecutive successes is
not enough to assume a monotonic trend, and this is now the actual
evidenced stopping point for this line of continuations rather than
still-climbing. This makes G1's curve shape closer to the rotary
pendulum/waypoint drone pattern (diminishing then flat returns from more
training) than it first appeared after just one continuation - the
distinction drawn above between G1 and those other tasks should be read
as provisional/superseded by this result, not a stable characterization
of the task.

## Cross-embodiment generalization test: does the pendulum's action-latency recipe transfer to SO-101? — CLOSED, genuine negative result (2026-07-30/31)

New direction, decided with Milav once the pendulum's action-latency
investigation closed out (see "Milav's decision (2026-07-30): this line
of investigation is closed for now," above): test whether the winning
recipe there - a world-model belief state (encoder→GRU→decoder predicting
next_obs) plus curriculum-style physics domain randomization - is a
*reusable capability* that transfers to a second, genuinely different
embodiment, or whether it was somehow specific to the pendulum's own fast,
unstable dynamics. Per the project's long-term-vision framing, this
cross-embodiment transfer question is the actual thesis-worthy claim, not
"N robots solved." SO-101 (already have a real, verified MuJoCo model and
a working `SO101ReachEnv`, Tier 5/Stage 2 below) was the natural second
target.

**Standing discipline applied throughout, stated once here rather than
repeated at every step below**: never build the expensive belief/DR
pipeline before cheaply checking the *precondition* it depends on -
does the candidate task's flat, non-recurrent baseline actually suffer
under the target latency magnitude at all? If it doesn't, there is no
gap for a belief-state mechanism to close, and building the pipeline
would be testing a hypothesis that's already false. This governed every
decision below.

### Reach: immune to latency at any literature-grounded magnitude — a real risk, confirmed before building anything

`rlsim/eval_so101_noise_latency.py`: took the existing no-latency-trained
`SO101ReachEnv` checkpoint (90% success, `runs/ppo_so101_reach_run1`) and
injected fixed action latency post-hoc at eval time (no retraining - same
pattern as `eval_pendulum_noise_latency.py`/`eval_go2_noise_latency.py`).

| latency | success_rate (literature range) | | latency (extended) | success_rate |
|---|---|---|---|---|
| 0-30ms | flat at 0.90 | | 100ms | 0.70 |
| | | | 200ms | 0.55 |
| | | | 400ms | 0.30 |

Success rate is completely flat across the entire literature-grounded
range (0-3ms to ~20ms aggressive, per this project's own DR-range
citations); real degradation only starts at 100ms+, 5-10x beyond any
grounded actuator-latency value. Root cause: reach is a quasi-static
point-to-move task with 200 steps (2s) of slack and a 2cm success margin
- a few steps of command delay just costs a little convergence time at
the tail end, unlike the pendulum's fast, unstable balance dynamics where
the same delay magnitude is a large fraction of the system's own
characteristic timescale. Confirmed the risk flagged going in rather than
building the belief/DR pipeline on a task with no latency-induced gap to
close.

### Pick-place v1: two real bugs found and fixed before trusting any result

Milav's call: reach is too forgiving, but pick-place has a genuinely
dynamic component (grasp timing, a block that moves *with* the arm once
held) that reach's stationary target doesn't - closer in spirit to the
pendulum's dynamic balance problem. Built `SO101PickPlace-v0`
(`rlsim/so101_pickplace_env.py`): one active block (`body_obj_block_1`,
randomized xy each episode), fixed bin, a deliberately farmable-bonus-free
two-term reward (`-dist(gripper,block) - dist(block,bin_center) -
0.01·‖action‖²`, directly informed by the Milestone 6 barrier-shaping
jitter-exploit finding), and a *physical* success check (block settled
inside the bin's footprint) rather than a reward-threshold proxy -
same discipline the Metaworld Tier-3 pick-place-v3/door-open-v3 findings
already established the hard way.

A 300k-step mechanical-validation run (not a result, an integration
check) surfaced two real, root-caused bugs, neither a training-scale
issue:

1. **Block-spawn/bin overlap**: the block-randomization workspace box
   (reused from reach without checking it against the bin's own position)
   overlapped the bin's success disk by ~10.6% of its area. ~10% of
   episodes spawned the block already inside the success zone, gravity-
   settling into a "success" the arm never touched - confirmed by tracing
   individual rollouts (5/7 successes happened at step 4-7 with
   `distance_to_block` still at its spawn value), not just the aggregate
   number. Fixed by shifting the spawn box's y-range to keep ~12cm of
   bin clearance.
2. **Grasp-diagnostic miscalibration + a structural exploit path**: the
   grasp-lift check compared block height against its *spawn* height
   (only ~1.7mm above true resting height) instead of the actual resting
   height, silently demanding ~3.7cm of lift instead of the intended
   2cm - masking real ~1.7-2.4cm partial-lift attempts. Separately,
   direct measurement of the bin's real geometry (table top z=0.800, bin
   floor interior z=0.812, wall top z=0.8305 - measured from the sim, not
   XML arithmetic) showed the ~3cm wall blocks a smooth horizontal slide,
   but nothing stopped a single strike/knock from launching the block
   over the rim without ever holding it - reward-equivalent to a real
   carry despite requiring no sustained grip, which would have quietly
   undermined the entire reason pick-place was chosen over reach. Fixed
   both: corrected the height baseline, and gated `success` on an
   episode-level `ever_grasped` flag having been true at some point,
   closing the exploit path structurally rather than hoping training
   never found it.

A third bug, found while building the actual training script
(`rlsim/train_so101_pickplace.py`): `physics_dr=False` originally returned
a bare, unwrapped env, which silently disabled action latency too -
meaning the actual `latency_only` condition (physics at nominal, latency
on - the exact baseline the pendulum's whole investigation started from)
could never have been produced. Fixed by making `physics_dr` and
`action_latency` independent (`NO_OP_RANGE` pattern, matching
`diag_rotary_pendulum_worldmodel.py`'s own convention).

### Pick-place `latency_only` baseline: real success, but the latency-ON gap doesn't survive proper statistics

Trained SAC (`latency_only`: physics nominal, `ACTION_LATENCY_RANGE=(0,2)`
control steps at 100Hz, i.e. 0-20ms - deliberately the *same* magnitude
the pendulum used, for a fair comparison), 2M then continued to 4M via
`--continue-from` (same curriculum pattern as every other track).

**A real methodological catch along the way**: the checkpoint's own
built-in `robustness_sweep()` never applies latency at all (`env_wrapper`
defaults to `None`, and latency only exists via `DomainRandomizationWrapper`,
which isn't in that chain) - so the first read of "78-100% success at
`ACTION_LATENCY_RANGE=(0,2)`" was actually the **latency-OFF** number,
mislabeled. Added `latency_sweep_wrapper()` to get the real latency-ON
comparison. This mirrors the pendulum's own `--stage eval --eval-latency`
lesson ("test latency-ON not just latency-OFF before treating a result as
deployment-relevant") - re-learned here rather than assumed carried over.

Checked properly, at increasing rigor once the first (n=10) read proved
noisy:

| | n | success OFF | success ON | grasped OFF | grasped ON | pooled z (success) |
|---|---|---|---|---|---|---|
| 2M, n=30/corner | 150/cond | 0.767 | 0.693 | 0.813 | 0.860 | 1.44 |
| 4M, n=30/corner | 150/cond | 0.880 | 0.840 | 0.887 | 0.847 | 1.00 |

Neither aggregate gap clears even a lenient `z>1.96` (p<0.05) significance
threshold. The single "worst corner" each time looked suggestive in
isolation (z=2.30 at 2M, z=1.97 at 4M) but **neither survives a
Bonferroni correction for testing 5 corners** (needs z>2.58) - and the
identity of the worst corner *changed* between the two checkpoints, not a
stable, reproducible localized failure the way the pendulum's real
regressions (6M-nominal overtraining, the 10M curriculum regression) hit
the *same* corners consistently. The clearest single tell: `grasped_frac`'s
latency effect **flipped sign** between checkpoints (ON higher at 2M, ON
lower at 4M) - a real effect doesn't do that; noise does.

### Tight variant: the pre-agreed second (and final) iteration, also null, with the sign reversed

Before concluding a magnitude-based null, Milav's call to spend one more
iteration on a genuinely harder variant, with an explicit cap agreed in
advance: **2 iterations maximum** (the `latency_only` baseline above,
plus one harder redesign) before treating a magnitude-based null as the
real finding rather than continuing to redesign the task indefinitely.

Grounded the redesign empirically before picking any numbers (no
retraining needed for this part): traced the 4M checkpoint's own rollouts
and found **time slack was large** (median completion at step 56-60 of a
400-step budget, ~7x headroom) but **spatial slack was smaller than
expected** (successful placements already landed within 60-99% of the
xy/z/velocity limits). A cheap post-hoc check - re-scoring the *existing*
checkpoint's rollouts against shorter time cutoffs without retraining -
found almost no widening gap even at aggressive cutoffs, an important
caveat carried into the design: truncating *evaluation* after the fact
is not the same experiment as training *under* the constraint, since a
policy trained with abundant slack was never pressured to develop
different, more failure-prone-under-delay strategies.

Built `SO101PickPlaceTight-v0` (`rlsim/so101_pickplace_env.py`):
`max_episode_steps` 400→150 (~2.5x median completion rather than 400's
~7x) and `success_xy_radius` 0.045→0.035m (~22% tighter, deliberately
modest since spatial slack was already smaller than time slack) - z-band
and velocity threshold left unchanged so any effect found could be
attributed to just these two changes, not a third simultaneous confound.
`--continue-from` the 4M `latency_only` checkpoint (same warm-start
curriculum pattern as everywhere else in this project, not learning the
tighter task from scratch), +2M steps to 6M.

**Result, same pooled-z-test discipline applied from the start this
time**: success OFF=0.647, ON=0.707 (z=−1.11); grasped OFF=0.687,
ON=0.747 (z=−1.15). Both far from significant (need |z|>1.96) - and
**the direction reversed**: latency-ON scored *higher* than latency-OFF,
the opposite of what the hypothesis predicts. A harder task with less
slack did not surface a latency-sensitivity gap either; if anything it
underlines that whatever's being measured is noise around a null, not a
small-but-real effect that a harder task would amplify.

### Honest, closed conclusion

**Action latency at 0-2 control steps (0-20ms) at SO-101's 100Hz control
rate produces no measurable effect on this class of manipulation task, on
either of the two task designs tested, at either of the two difficulty
levels tested.** Full arc: reach (dead flat, 0.90 success rate identical
at 0ms through 30ms, real degradation only 5-10x past any literature-
grounded magnitude) → pick-place `latency_only` at 2M/4M (a gap that
looked real at n=10 evaporated under a proper pooled z-test and
Bonferroni-aware corner analysis, with the grasped-effect sign flipping
between checkpoints) → the Tight variant, explicitly designed to remove
the recovery slack the loose variant had, still null, with the direction
reversed. Per the 2-iteration cap agreed with Milav in advance, this is
treated as the real finding, not an inconclusive result waiting on a
third redesign.

**This does not contradict the pendulum's own action-latency finding -
it scopes it.** The pendulum's fast, unstable balance dynamics make a
40ms delay a large fraction of the system's own characteristic timescale;
SO-101's manipulation tasks at this control rate, even redesigned
specifically to remove recovery margin, don't share that property at
this delay magnitude. The world-model-belief + curriculum-DR recipe was
never actually tested at scale here, because its precondition - a real,
reproducible latency-induced performance gap for a flat baseline to
close - was never established on this embodiment. That's a genuine,
well-tested negative result about *where the pendulum's finding
generalizes*, not a failure to execute the recipe.

**Reusable methodological notes, worth carrying into future
cross-embodiment or robustness comparisons on this project**:
- Before crediting any latency-OFF/ON (or any two-condition) gap as real,
  run a **pooled two-proportion z-test** on the aggregate, not just eyeball
  per-corner numbers - an aggregate gap that looks meaningful at a glance
  (e.g. the pick-place baseline's n=10 read) can evaporate at a larger
  sample.
- When sweeping multiple held-out corners (this project's standard
  robustness-sweep pattern), a single corner's large-looking deviation
  needs a **Bonferroni (or equivalent multiple-comparison) correction**
  before being treated as a localized failure mode - a real, reproducible
  mechanism (like the pendulum's 6M/10M overtraining regressions) hits
  the *same* corners consistently across independent checks; noise
  produces a *different* "worst corner" each time you re-measure.
- A metric's effect **flipping sign** between two otherwise-comparable
  checkpoints (here, `grasped_frac`'s latency effect) is a strong tell
  that the "effect" is noise, not a small real signal - worth checking
  explicitly, not just comparing magnitudes.
- **Post-hoc truncation of an existing checkpoint's rollouts is not a
  substitute for retraining under the harder constraint** - a policy
  trained with abundant slack was never pressured to develop different,
  more failure-prone-under-delay strategies, so re-scoring its existing
  behavior under a stricter cutoff can understate what a genuinely
  retrained policy would show either way.
- Before running a decision-relevant sweep, **confirm what a "robustness
  sweep" function actually varies** - this project's own default
  `robustness_sweep()` was latency-OFF by construction (no wrapper
  applied), which was momentarily misread as a latency-ON confirmation.
  Matches the pendulum's own earlier "latency-OFF vs. latency-ON eval,
  same checkpoint" lesson, independently re-learned here.
- **Agreeing on a stopping rule (here: 2 iterations max) before seeing the
  second result** is what makes a negative result trustworthy rather than
  a moving goalpost - decided in advance, not rationalized after the fact
  once the second null came in.

## Causal crossover test: does R = delay*omega explain action-latency sensitivity? (2026-07-31/08-01)

The pendulum and SO-101 findings above gave two data points for a "fast,
unstable dynamics is what makes action latency dangerous" story, but two
different embodiments have too many confounds to trust that causally.
This experiment sweeps the PENDULUM'S OWN physical parameters (length `l`
and swing inertia `I`, both of which set the local instability growth
rate `omega = sqrt(m*g*l/(I+m*l^2))` near the upright equilibrium) while
holding the real-time action delay fixed (0-40ms @ 50Hz), directly
testing whether the dimensionless ratio `R = delay * omega` predicts the
latency-ON vs. latency-OFF gap on one system. Two independent knobs
(length, inertia) both move `omega`, used as a cross-validation of each
other. Each of the 8 physics points got its own flat SAC policy, 2M
steps, `upright_reset_frac=1.0` (isolates near-equilibrium balance from
swing-up difficulty). Script: `rlsim/diag_pendulum_latency_crossover.py`.

### Results (sorted by R, descending)

| point | knob | R | upright OFF | upright ON | gap | Welch t | p |
|---|---|---|---|---|---|---|---|
| nominal | - | 0.502 | 0.046 | 0.069 | -0.023 | -4.18 | 6.0e-05 |
| length_100mm | length | 0.385 | 0.035 | 0.053 | -0.018 | -3.85 | 2.4e-04 |
| inertia_5e-5 | inertia | 0.360 | 0.072 | 0.072 | 0.000 | 0.06 | 0.95 |
| length_200mm | length | 0.278 | 0.827 | 0.378 | 0.449 | 9.79 | 2.7e-16 |
| length_400mm | length | 0.198 | 0.916 | 0.728 | 0.188 | 4.64 | 1.6e-05 |
| inertia_3e-4 | inertia | 0.183 | 0.385 | 0.194 | 0.190 | 8.64 | 5.6e-14 |
| inertia_2e-3 | inertia | 0.074 | 0.505 | 0.355 | 0.150 | 7.03 | 6.5e-10 |
| inertia_1.5e-2 | inertia | 0.027 | 0.394 | 0.313 | 0.082 | 2.55 | 1.2e-02 |

### Honest read: partial support, not a clean crossover

**R correlates with effect size, but the data doesn't support a clean
"crosses into null below threshold X" story.** Restricting to the range
where `upright_frac` itself isn't floored near zero for both conditions
(R=0.278 down to R=0.027 - the two highest-R points, `nominal` and
`length_100mm`, both balance so rarely in either condition, ~0.04-0.07,
that their gap is noise near a floor, not a read on latency sensitivity),
there's a real, fairly monotonic **weakening trend in the gap** as R
drops: 0.449 -> 0.188 -> 0.190 -> 0.150 -> 0.082. But even the
lowest-R point tested, R=0.027 (14x smaller than the strongest point),
is still nominally significant at p=0.012 - an order of magnitude weaker
than every other point (p<1e-9 for all four in between), but not a clean
null. No point in the tested range crosses into non-significance except
`inertia_5e-5` (R=0.360), and that one is almost certainly an anomalous
stuck training run, not a real data point on the curve - it sits between
two points with strong, clean effects on the SAME inertia knob
(`inertia_3e-4` at R=0.183, p=5.6e-14), its own upright_frac (0.072) is
close to the two floored high-R points rather than following the
inertia-knob trend, and there's no physical reason inertia specifically
would zero out the effect while length doesn't at a similar R.

**The two knobs agree well where they're close in R**, which is the
strongest piece of cross-validation here: `length_400mm` (R=0.198,
gap=0.188) and `inertia_3e-4` (R=0.183, gap=0.190) are within 8% of each
other in R and land on nearly identical gaps via completely different
physical parameters (mass distance vs. moment of inertia). That's real
evidence the mechanism runs through R specifically, not through some
side effect of whichever parameter was varied.

**Conclusion: R is a real, load-bearing variable, but not a sufficient
one.** It doesn't fully explain SO-101's total latency insensitivity at
this delay magnitude found in the [[cross-embodiment generalization
test]] above - either something about SO-101's task structure
(quasi-static manipulation, not just "how unstable is the raw dynamics")
also matters independently of R, or the true safe-R threshold is
somewhere below 0.027, deeper than swept here (SO-101's reach/pick-place
tasks were never characterized by their own R - that would require
defining an analogous local-instability timescale for a manipulation
task, which isn't obviously well-posed the way it is for a pendulum near
an unstable equilibrium). Not chasing a finer sweep below R=0.027 right
now - the qualitative point (a floor exists somewhere, R doesn't cross it
cleanly in the range that maps onto real hardware-buildable pendulum
variants) is established; pinning the exact threshold is a separate,
lower-priority follow-up.

### Methodological note: session-crash recovery (2026-08-01)

Points 1-6 completed normally. Point 7 (`inertia_2e-3`) was ~1.04M/2M
steps into training when the tmux session hosting it was lost mid-run,
killing the process with no traceback (parent session closing, not a
training failure) - `EvalCallback`'s `best_model.zip` survived on disk
since it's written directly, independent of the run's stdout buffering,
while the run's own trailing log output between the last flush and the
kill was lost (Python's default block-buffering on a non-tty stdout,
not a data-loss bug - the actual checkpoint and results file were both
intact). Recovered by resuming from that checkpoint via SAC's standard
`--continue-from` warm-start (`model.num_timesteps` read back as
1,040,000, trained the remaining 960K steps) rather than restarting the
full 2M budget, then let the sweep continue automatically into point 8.
Verified the 6 already-completed points' results were physically sane
(monotonic-ish R, plausible mixed significance) before trusting anything
downstream, per this project's established discipline for any recovery
or re-run. Re-launched under `setsid`+`nohup`+detached stdin (immune to
the terminal/session dying again) with unbuffered stdout (`python -u`)
this time, so a repeat crash wouldn't lose trailing log output again.
No science was lost; ~45 minutes of GPU time was saved vs. a clean
restart of point 7.

## Task-structure isolation test: does episode length or reward tolerance explain latency-insensitivity, independent of R? (2026-08-01) — CLOSED, negative result

The [[causal crossover test]] above established R as real and
load-bearing but not sufficient: even the lowest-R point swept
(R=0.027) stayed nominally significant, and R alone doesn't explain
SO-101's total insensitivity. Leftover hypothesis: SO-101's tasks had
generous episode time and forgiving success tolerances (recovery slack)
that the pendulum's task structure doesn't share - maybe that's a second
necessary condition alongside R, not just a confound R already absorbs.

Tested two SO-101-like task-structure changes in isolation (not
combined, so a positive result would be attributable to one specific
mechanism), both starting from the identical R=0.278 physics/latency
setup (`length_200mm` from the crossover sweep, reused as the control
rather than retrained):

- **long_episode**: episode length 400->2000 steps (5x, roughly matching
  SO-101 reach's own ~7x time-slack ratio). Tests whether diluting a
  transient latency-induced wobble over a much longer horizon shrinks
  the OFF/ON gap in the aggregate `upright_frac` metric.
- **forgiving_reward**: episode length unchanged, but the theta² cost
  term gets a 15-degree dead-band (this project's own existing
  "upright" definition) instead of pure theta². Tests whether not
  punishing small excursions removes the incentive that makes latency
  costly.

Same eval convention throughout: `upright_frac` (|theta|<15deg), n=60
episodes/condition, Welch's t-test.

### Results

| condition | episode_steps | reward | upright OFF | upright ON | Welch t | p |
|---|---|---|---|---|---|---|
| baseline (native structure) | 400 | theta² | 0.827 | 0.378 | 9.79 | 2.7e-16 |
| long_episode | 2000 (5x) | theta² | 0.867 | 0.365 | 9.90 | 5.2e-16 |
| forgiving_reward | 400 | theta² w/ 15° dead-band | 0.426 | 0.257 | 9.13 | 2.9e-14 |

### Honest read: both structural changes tested, neither rescues latency-insensitivity

**long_episode**: OFF/ON gap (0.502) is essentially unchanged from
baseline (0.449), if anything slightly larger, and just as significant
(p=5.2e-16 vs 2.7e-16). Diluting the wobble over 5x more steps didn't
shrink the aggregate metric's sensitivity to latency at all - consistent
with the mechanism flagged in the experiment design: SAC's effective
gamma=0.99 horizon (~100 steps) doesn't change with episode length, so
the policy is under the same moment-to-moment pressure regardless of
how long the episode runs.

**forgiving_reward**: absolute `upright_frac` dropped a lot in both
conditions (0.827->0.426 OFF, 0.378->0.257 ON) - expected, since the
15-degree dead-band removes the gradient that pulls the policy tightly
upright, so it balances more loosely overall. But the OFF/ON gap
(0.169) shrank only modestly relative to baseline (0.449) and remained
highly significant (p=2.9e-14). Not-punishing small excursions did not
remove the latency penalty; it just moved the whole operating point to
a looser equilibrium where latency still bites, proportionally.

**Conclusion: neither mechanism is the missing second factor.** Both
arms remain highly significant at R=0.278 - the same R that produced a
strong, clean latency effect in the crossover sweep. This rules out (at
least for these two specific, literature/SO-101-motivated mechanisms)
the hypothesis that task structure alone explains SO-101's total
insensitivity independent of R. The leftover possibilities from the
crossover test still stand: either SO-101's insensitivity is explained
by something about task structure this pair of manipulations didn't
capture (e.g. quasi-static manipulation dynamics generally, not just
episode length or reward shape), or the true safe-R threshold for
real-hardware-buildable pendulum variants is below R=0.027, deeper than
either sweep has gone. Not pursuing either further right now - this was
a bounded, 2-arm test of a specific leftover hypothesis, and it's now
answered negatively.

### Methodological notes (2026-08-01)

**Machine reboot mid-training.** Arm A (`long_episode`) was ~43%
(855,000/2,000,000 steps, per training-time progress, though the
checkpoint itself read back at 780,000 - `best_model.zip` is the
best-eval snapshot, not necessarily the exact last step, a small and
harmless re-training overlap) through training when the whole machine
rebooted, killing every process and tmux session outright - a strictly
harder failure than the tmux-session-loss recovery above, since
`setsid`+`nohup`+detached stdin can keep a process alive across a lost
terminal but not across the kernel itself restarting. `EvalCallback`'s
`best_model.zip` checkpointing was still the effective mitigation - it
survives on disk regardless of what killed the process - so recovery
was the same `--continue-from` warm-start pattern as before. No
reboot-specific hardening was added beyond that; periodic checkpointing
already covers the practical risk without over-engineering for a rare
event.

**Parallel execution on a second machine.** Arm B (`forgiving_reward`)
was run concurrently on a Mac mini (Apple M4, CPU backend,
`device="cpu"` in `SAC(...)`/`SAC.load(...)`) rather than queued after
Arm A on the R9700, and finished faster despite the weaker hardware -
~1000 steps/sec vs. the R9700's ~200-300 for this tiny MLP policy,
where the network is far too small to benefit from a GPU and per-step
Python/env overhead dominates. MPS (Apple's GPU backend) was not used
because the pendulum env's observations are float64 and MPS doesn't
support float64 tensors. Worth reusing this pattern for future
tiny-network experiments on this project: for small-network RL (SAC/PPO
MLP policies on low-dimensional envs, not the world-model or
vision-based work), a CPU-backed run on a second machine can be strictly
faster than GPU, and running arms in parallel across two machines
finishes a multi-arm sweep in wall-clock time closer to the slowest
single arm rather than the sum of all arms. One real gotcha hit while
merging results: the R9700 run's local `pendulum_task_structure_results.json`
didn't know about the Mac mini's completed `forgiving_reward` result and
started a redundant retrain of it after finishing `long_episode` - caught
and killed before it wasted significant GPU time, then both machines'
results merged by hand into one `runs/pendulum_task_structure_results.json`.
Any future split-machine run needs either a shared results file or a
manual merge step before letting either side's script auto-advance to
the next arm.

## Extending the action-latency thread to Tier 4: does latency bite quadcopter hover? (2026-08-01/02) — real, robust effect confirmed

The task-structure test above closed the "what explains SO-101's total
insensitivity" question negatively (twice), with no sharper hypothesis
left to test on that embodiment. Rather than a third SO-101 follow-up,
picked Tier 4 (quadcopter flight, `HoverAviary` from
`utiasDSL/gym-pybullet-drones` - already DONE and verified here, Tier 4
section above: Q4 474.18-474.20, zero-variance plateau) as a better
candidate for the actual Phase 2 question (does the pendulum's
latency-robustness recipe transfer to a second, genuinely different
embodiment?): raw per-motor RPM control at only ctrl_freq=30 (33.3ms/
step), no inner-loop attitude assist - fast, continuously-unstable
rotational dynamics much closer to the pendulum's regime than SO-101's
quasi-static 100Hz manipulation.

**Infrastructure change required first**: `DomainRandomizationWrapper`
(`rlsim/domain_randomization.py`) unconditionally looked up a MuJoCo
model in `__init__` - `HoverAviary` is PyBullet-backed and has none, so
the wrapper would crash at construction even with physics randomization
fully disabled via the project's existing `NO_OP_RANGE = (1.0, 1.0)`
convention. Generalized it to skip the MuJoCo lookup entirely whenever
all four physics ranges (mass/damping/friction/gear) are exactly that
no-op tuple - backward compatible (verified against both a MuJoCo env
with real physics DR on and one with `NO_OP_RANGE`, plus the new
PyBullet case, all three construct and step correctly) and in the spirit
of the file's own stated goal (one generic wrapper reused across every
track, not rebuilt per robot).

**Diagnostic** (`rlsim/diag_quadcopter_hover_latency.py`): PPO (not SAC -
the algorithm already confirmed to solve `HoverAviary` cleanly; an
untested algorithm here would risk the same "floored baseline, noise not
signal" trap the crossover sweep's own R=0.502 nominal point fell into),
1M timesteps, `action_latency_range=(0,2)` at HoverAviary's native
ctrl_freq=30 (0-67ms - same 0-2-control-step convention as the pendulum
[0-40ms @ 50Hz] and SO-101 [0-20ms @ 100Hz], each embodiment's own native
step count rather than a fixed wall-clock figure), physics DR off
(NO_OP_RANGE). Primary metric: episode reward (`HoverAviary`'s own
`max(0, 2-dist^4)` term summed over the episode - directly comparable to
the already-verified 474 plateau number). Secondary: mean episode length,
since `_computeTerminated`/`_computeTruncated` end an episode early on
instability (drone flies >1.5m off target or tilts >0.4 rad) - checked
directly rather than trusting reward alone, this project's standing
discipline.

**First pass, n=30 episodes/condition: ambiguous, not clean either way.**
Reward OFF=417.5±92.2, ON=372.2±128.7, Welch p=0.129 - not significant.
The reward distribution turned out clearly bimodal (episodes either
hover near-ceiling ~455-469, or crash to <350, with almost nothing
in between) - checked the crash rate directly (threshold 350, chosen
from the visible gap in the data) rather than trusting the mean: OFF
6/30 (20%) vs ON 11/30 (37%), but Fisher's exact test on that was also
not significant (p=0.25). Both checks pointed the same direction with a
real-looking effect size (~2x crash rate) but neither crossed
significance - read as underpowered given the bimodal variance, not as
a clean null (unlike SO-101, where every check landed flat with sign
flips between checkpoints - a real noise signature, not this pattern).

**Re-evaluated the same trained model (no retraining, no new condition -
just tighter statistical power on a fixed policy) at n=100 episodes:
confirmed, decisively.** Reward OFF=444.0±64.2, ON=368.1±128.3, Welch
t=5.26, **p=4.97e-7**. Crash rate OFF=10/100 (10%), ON=36/100 (36%),
Fisher's exact **p=1.81e-5**. Both metrics now solidly significant, same
direction, same effect size ballpark as the n=30 pass - this was a power
problem, not an ambiguous effect.

**Conclusion: action latency produces a real, robust effect on
quadcopter hover control** - a genuinely different outcome from SO-101,
where the precondition (a real latency-induced gap for a robustness
recipe to close) never held at any literature-grounded delay magnitude
tested. It holds here. This reopens the actual Phase 2 thesis-relevant
question the SO-101 test couldn't answer: does the pendulum's
latency-robustness recipe (world-model belief + physics DR + curriculum
warm-start) transfer to a second, genuinely different embodiment - not
yet attempted on the drone, tracked as the next concrete step.

### Porting the world-model belief pipeline to the drone (2026-08-02)

`rlsim/diag_quadcopter_hover_worldmodel.py`, ported from the pendulum's
`diag_rotary_pendulum_worldmodel.py`. Deliberately scoped to the same
world-model-first order the original arc used: validate the belief
mechanism on latency alone before attempting to add PyBullet physics DR
(not built yet - `DomainRandomizationWrapper`'s physics-randomization
half is MuJoCo-only; the drone would need its own new mechanism via
PyBullet's `changeDynamics`/URDF params, tracked as later follow-up,
contingent on the belief fix actually helping first).

One real adaptation needed: `HoverAviary` episodes aren't fixed-length
like the pendulum's (always exactly 400 steps) - `_computeTerminated`/
`_computeTruncated` end an episode early on instability. Sequence
collection pads to the longest episode actually observed in each batch
(measured empirically at up to 242 steps, not the naive
EPISODE_LEN_SEC*ctrl_freq=240 figure - `HoverAviary`'s own truncation
check allows 1-2 steps of slack) with an explicit per-episode length
array, and both training and evaluation mask out padded steps so they
never contribute to the loss/metrics.

**Stage 1+2 result (300 episodes, 30 epochs): decisive pass.** Rolled
out the already-trained latency-only PPO checkpoint
(`runs/ppo_hover_latency_1785605817/final_model.zip`, stochastic
sampling - 196/300 episodes crashed before completing, useful diverse
coverage of both stable and unstable dynamics) under real latency,
trained the same GRU world-model architecture (obs_t, action_t -> GRU ->
h_t -> predicted normalized delta) as the pendulum version. **56.7%
aggregate MSE reduction vs. the naive "predict no change" baseline,
every single one of 72 observation dimensions has positive R² (min
0.207, median 0.582, max 0.899, zero dims below 0)** - a clean pass on
this project's standing discipline (a model that doesn't beat the naive
baseline is a stopping-worthy negative result on its own). The drone's
latency-affected dynamics are genuinely predictable from a short history
window - green light for Stage 3.

**Stage 3 (in progress)**: `WorldModelBeliefWrapper`, ported directly
from the pendulum version (appends the world model's causal, online GRU
hidden state to the raw observation - flattened to match Stage 1/2's
preprocessing, since `HoverAviary`'s native obs/action are 2D). PPO
trained from scratch under latency with this belief-augmented
observation (can't warm-start from the raw latency-only checkpoint - the
observation space itself changed shape). Launched at n=100 eval episodes
from the start this time (the raw-latency diagnostic's own n=30 first
pass turned out underpowered, not null - no reason to repeat that
mistake here). Comparing against the raw latency-only baseline directly:
reward OFF=444.0/ON=368.1, crash rate OFF=10%/ON=36% - the question is
whether the belief fix meaningfully closes that gap, the same question
the pendulum arc answered yes to.

**Stage 3 result: yes, at the very first budget (1M steps, no physics DR,
no curriculum warm-start yet).**

| | reward OFF | reward ON | gap | crash OFF | crash ON | crash gap |
|---|---|---|---|---|---|---|
| raw latency-only (`diag_quadcopter_hover_latency.py`) | 444.0 | 368.1 | 75.9 | 10% | 36% | 26pp |
| + world-model belief fix | 472.6 | 438.4 | 34.2 | 0% | 9% | 9pp |

The belief-augmented policy improved absolute performance in BOTH
conditions (not just a narrower gap from a worse OFF baseline - the
augmentation is a net win, not a trade) and cut the OFF/ON gap by more
than half on both metrics (reward gap 75.9->34.2, crash-rate gap
26pp->9pp). The remaining gap is still statistically real (reward Welch
p=2.8e-3, crash-rate Fisher p=3.2e-3) - partial, not full, closure at
this first budget - the same qualitative shape as the pendulum arc's own
first-budget `worldmodel_fix` result (upright_frac 0.13-0.23 at 2M,
before later budget extensions pushed it much further). **First
successful cross-embodiment transfer of the pendulum's latency-
robustness mechanism** - the actual Phase 2 thesis-relevant result the
SO-101 test couldn't produce, since SO-101 never had a real gap to close
in the first place.

Natural next step, following the pendulum arc's own precedent exactly:
extend the training budget (`--continue-from`, matching the pendulum's
2M->4M->6M->8M->10M curriculum pattern) and check whether the gap keeps
shrinking - checking the robustness angle honestly each time, not just
trusting the nominal-eval number, per this project's own repeated
finding that continuations reliably pay off for 1-2 increments then
regress. Physics DR (needs a new PyBullet-specific mechanism, not built
yet) remains the piece that would make this a genuine sim-to-real
candidate rather than a fixed-nominal-physics result.

**1M->2M continuation result: the gap closed to statistical
non-significance**, not just "shrunk further."

| | reward OFF | reward ON | gap | Welch p | crash OFF | crash ON | Fisher p |
|---|---|---|---|---|---|---|---|
| 1M belief-fix | 472.6 | 438.4 | 34.2 | 2.8e-3 | 0% | 9% | 3.2e-3 |
| 2M belief-fix | 473.1 | 463.9 | 9.2 | 0.122 | 0% | 2% | 0.497 |

OFF performance is essentially flat/converged between 1M and 2M (472.6->
473.1) while ON kept improving substantially (438.4->463.9) - unlike this
project's usual continuation pattern (helps for 1-2 increments then
regresses on the robustness angle), this is a clean, continued closure
with OFF already stable, not a case of OFF also drifting that would
signal overfitting. At n=100 with an effect size this small (9.2 reward
points, 2pp crash rate), read as genuine convergence rather than another
underpowering artifact (unlike the earlier n=30 pass, where the effect
size itself was large and only the significance was in doubt - here the
effect size itself has shrunk to near-parity).

**Decision: not extending the latency-only budget further.** With the
gap already closed and OFF performance flat, a further extension (4M)
has no clear question left to answer and risks exactly the overfitting
regression this project has seen before, for no obvious upside. Moving
to the next real piece of work instead: building the PyBullet physics-DR
mechanism (the one item left before this is a genuine sim-to-real
candidate), then combining it with this belief-fix checkpoint via
warm-start, mirroring exactly how the pendulum arc combined physics DR
with its own belief fix.

### PyBullet physics-DR mechanism, built and verified (2026-08-02)

`rlsim/pybullet_physics_dr.py`, `PyBulletPhysicsDRWrapper`. Two axes,
matching the spirit of the MuJoCo wrapper's mass_range/gear_range
without inventing friction/damping analogues that don't map cleanly onto
rotor aerodynamics:
- **Mass** (~0.8-1.2x): via `pybullet.changeDynamics(drone_id, -1,
  mass=...)` - NOT `env.M` (a Python attribute cached at `__init__` only
  to compute derived constants like HOVER_RPM/MAX_RPM once; mutating it
  afterward would not touch the actual PyBullet rigid-body dynamics at
  all in `Physics.PYB` mode, which is what `HoverAviary` uses).
- **Thrust/torque coefficient** (~0.85-1.15x, one motor-strength knob -
  KM scaled by the same factor as KF): via direct `env.KF`/`env.KM`
  attribute assignment - unlike mass, `BaseAviary._physics` reads these
  fresh from the Python attribute every step, so no PyBullet-engine call
  is needed here.

Both must be re-applied in `reset()`, not `__init__` - confirmed by
reading `BaseAviary.reset()`'s source: it calls `p.resetSimulation()`
and reloads the drone's URDF from scratch every episode, wiping any
prior `changeDynamics` call and resetting `KF`/`KM` to true nominal.

**Verified both axes actually perturb the simulated dynamics in the
expected direction**, not just that the API calls succeed (this
project's standing discipline) - at identical nominal-hover-RPM thrust,
a 1.3x-mass drone consistently rises less over 20 steps than nominal
(heavier needs more thrust for the same acceleration), and a
0.8x-thrust-coefficient drone also rises less (weaker motors produce
less thrust at the same RPM). Reproducible via the module's own
`_self_test()` (`./scripts/run.sh python -m rlsim.pybullet_physics_dr`).

Stacking order matters and was checked directly: `PyBulletPhysicsDRWrapper`
must sit BETWEEN the raw env and `DomainRandomizationWrapper` (which
handles latency/obs-noise) - `DomainRandomizationWrapper.reset()` calls
its own `_randomize()` before `self.env.reset()` (correct for MuJoCo,
where mutating the model then resetting state is the right order), but
`PyBulletPhysicsDRWrapper.reset()` does the opposite (calls
`self.env.reset()` FIRST, then randomizes) since the physics engine
itself gets rebuilt from nominal on every reset - randomizing before
that reset would just get overwritten. Both wrappers nest correctly as
written; a 3-episode integration test confirmed independent per-episode
resampling of both physics params and latency with the belief wrapper
stacked on top.

Wired into `diag_quadcopter_hover_worldmodel.py --stage rl --physics-dr`
(training env only, eval stays NO_OP - same convention as every other
eval/sweep in this project). Smoke-tested successfully resuming from the
2M belief-fix checkpoint. Launched for real: 2M->3M, physics DR + belief
fix + latency all on, warm-started from the belief-fix-alone 2M
checkpoint - mirrors exactly how the pendulum arc combined physics DR
with its own belief fix (collapsed trained from scratch, worked
warm-started).

**2M->3M result: a real regression at this budget, not yet a verdict.**

| | reward OFF | reward ON | gap | Welch p | crash OFF | crash ON | Fisher p |
|---|---|---|---|---|---|---|---|
| raw latency-only | 444.0 | 368.1 | 75.9 | - | 10% | 36% | - |
| belief-fix 2M (no DR) | 473.1 | 463.9 | 9.2 | 0.122 | 0% | 2% | 0.497 |
| belief-fix+physicsDR 3M | 470.3 | 380.2 | 90.1 | 8.6e-08 | 0% | 26% | 4.6e-09 |

OFF performance held up fine (473.1->470.3, essentially unchanged) but
the ON-condition crash rate jumped back to 26% - nearly the raw
baseline's 36%, undoing almost all of the belief fix's progress on the
deployment-relevant condition specifically. Read as a genuine, checked
regression (not reward-only noise - the crash-rate signal moved the same
direction and is even more significant), but NOT concluded as "physics DR
doesn't combine with the belief fix" yet: this is exactly the shape this
project already knows to expect from newly-introduced training-
distribution variability before the policy has had enough steps to adapt
(the pendulum's own physics-DR combination "collapsed... but worked when
warm-started" - warm-starting alone doesn't guarantee the FIRST extension
budget is enough, and this project's separate, distinct finding is that
continuations reliably pay off for 1-2 increments - the two patterns
aren't in tension, this could simply be increment 1 of a curriculum that
still needs to play out). Extending further (3M->4M) before drawing a
conclusion, matching the increment size used throughout this sub-arc.

**3M->4M result: worse, not better - two increments trending the wrong
direction, not "increment 1 of a curriculum."**

| | reward OFF | reward ON | gap | Welch p | crash OFF | crash ON | Fisher p |
|---|---|---|---|---|---|---|---|
| belief-fix 2M (no DR) | 473.1 | 463.9 | 9.2 | 0.122 | 0% | 2% | 0.497 |
| +physicsDR 3M | 470.3 | 380.2 | 90.1 | 8.6e-08 | 0% | 26% | 4.6e-09 |
| +physicsDR 4M | 470.7 | 361.7 | 109.0 | 5.9e-09 | 0% | 30% | 1.4e-10 |

OFF performance stayed flat and fine (470.3->470.7) but the ON-condition
crash rate kept climbing (26%->30%) and the gap widened further (90.1->
109.0), both more significant than at 3M. This is the opposite of the
pendulum's "collapses, then recovers with more warm-start budget"
pattern - here more training under the wide physics-DR ranges is making
the deployment-relevant condition steadily worse, not better. Not
extending further at these ranges - two increments trending the same bad
direction is itself the signal, not something that needs a third
increment to confirm.

**Working hypothesis**: the perturbation magnitude (mass 0.8-1.2x,
thrust coefficient 0.85-1.15x) may simply be too aggressive for hover
precision specifically. Unlike the pendulum's balance task (tolerant of
a range of physical parameters as long as the control loop reacts fast
enough), quadcopter hover directly depends on knowing mass/thrust
accurately - the exact RPM needed to hover changes proportionally with
both, so wide DR ranges may be forcing the policy to spend its capacity
on physics-adaptation at the expense of the already-hard-won latency
compensation, actively fighting the belief mechanism rather than
combining with it.

**Testing with narrower ranges** (`--physics-dr-narrow`: mass 0.9-1.1x,
thrust coefficient 0.95-1.05x - half the deviation from nominal on both
axes), restarting from the last known-good checkpoint (the 2M belief-fix-
alone policy, not the now-degraded 4M physics-DR checkpoint) rather than
continuing a trajectory that's already trending the wrong way.

**Narrow-range 3M result: helps, but doesn't close the gap.**

| | reward OFF | reward ON | gap | Welch p | crash OFF | crash ON | Fisher p |
|---|---|---|---|---|---|---|---|
| belief-fix 2M (no DR) | 473.1 | 463.9 | 9.2 | 0.122 | 0% | 2% | 0.497 |
| +physicsDR wide 3M | 470.3 | 380.2 | 90.1 | 8.6e-08 | 0% | 26% | 4.6e-09 |
| +physicsDR wide 4M | 470.7 | 361.7 | 109.0 | 5.9e-09 | 0% | 30% | 1.4e-10 |
| +physicsDR narrow 3M | 472.0 | 394.4 | 77.6 | 1.2e-06 | 0% | 21% | 3.0e-07 |

Crash rate improved from wide-range's 26-30% to 21% - a real, direction-
consistent improvement from halving the perturbation magnitude - but
still roughly 10x the belief-fix-alone baseline's 2%, and still highly
significant on both metrics. Narrower ranges are part of the answer, not
the whole answer.

**Pre-committing to a stopping rule before running anything else**
(same discipline as the SO-101 cross-embodiment test's 2-iteration cap):
one more check, symmetric with what wide-range got (two increments,
3M->4M) - extend the narrow-range run to 4M. If it improves further
(unlike wide-range, which got worse at 4M), that's evidence narrow-range
genuinely works and just needs normal curriculum time. If it also
regresses or plateaus well above the 2% reference, that's the honest
answer: this specific approach (physics DR layered via warm-start onto
an already-fully-converged latency-only belief policy) doesn't cleanly
combine for quadcopter hover precision the way it did for the pendulum's
balance task, a real embodiment-specific finding - and the next
different idea to try (not started here) would be training physics DR
+ belief fix jointly from an earlier, less-specialized checkpoint rather
than layering DR onto a policy already highly tuned to zero physics
variation. Not testing further variants beyond this one already-committed
check.

**Narrow-range 3M->4M result: plateaued, not improving - the pre-
committed check is decisive.**

| | reward OFF | reward ON | gap | Welch p | crash OFF | crash ON | Fisher p |
|---|---|---|---|---|---|---|---|
| raw latency-only | 444.0 | 368.1 | 75.9 | - | 10% | 36% | - |
| belief-fix 2M (no DR) | 473.1 | 463.9 | 9.2 | 0.122 | 0% | 2% | 0.497 |
| +physicsDR wide 3M | 470.3 | 380.2 | 90.1 | 8.6e-08 | 0% | 26% | 4.6e-09 |
| +physicsDR wide 4M | 470.7 | 361.7 | 109.0 | 5.9e-09 | 0% | 30% | 1.4e-10 |
| +physicsDR narrow 3M | 472.0 | 394.4 | 77.6 | 1.2e-06 | 0% | 21% | 3.0e-07 |
| +physicsDR narrow 4M | 471.6 | 387.1 | 84.5 | 3.8e-07 | 0% | 24% | 2.5e-08 |

Narrow-range crash rate held roughly flat across the second increment
(21%->24%, arguably a slight uptick, not an improvement) - unlike
wide-range's continued worsening, this is a genuine plateau rather than
an accelerating collapse, but it's a plateau well short of the 2%
reference, not a convergence toward it. Per the pre-committed rule, this
is the answer: extending training budget further at this range isn't
going to close the gap on its own.

### Honest conclusion on the physics-DR combination sub-thread (2026-08-02)

**Split result.** The core cross-embodiment-transfer claim - does the
pendulum's *latency*-robustness mechanism (world-model belief fix)
transfer to a second, genuinely different embodiment - is a clean,
unambiguous YES: closed the quadcopter's latency gap to statistical
non-significance (reward p=0.122, crash-rate p=0.497) at 2M steps, no
physics DR needed for that part at all. This alone is the Phase-2
thesis-relevant result the SO-101 test couldn't produce, and stands on
its own regardless of what follows.

**Combining that belief fix with physics DR (the second half of the
pendulum's full recipe) has NOT been resolved positively here**, despite
four separate warm-started attempts (wide/narrow ranges x two increments
each) - crash rate under latency never got closer than ~10x the
no-DR reference, and more training made wide ranges worse, not better.

**Correction (2026-08-02, caught before acting on it)**: this section
originally proposed "warm-starting from an earlier, less-specialized
checkpoint" as the untried next lever, reasoning that layering physics DR
onto an already-fully-converged policy was itself the problem. Checked
that claim against the actual pendulum precedent (`RESEARCH-GOAL.md`'s
own "Curriculum continuation, confirmed" section, 2026-07-30) before
running with it - and it's wrong. The pendulum's successful physics-DR
combination warm-started from its **4M reference checkpoint**, its own
most-converged, fully-competent latency-compensating policy at the time
- structurally identical to what was tried here (warm-start from the
2M belief-fix-alone checkpoint). "Train from an earlier checkpoint" was
not, in fact, how the pendulum succeeded - it isn't a real untried lever,
it's a mischaracterization of what already failed. Also checked the
actual ranges: the pendulum's `MASS_RANGE=(0.9,1.1)` is nearly identical
to the "narrow" quadcopter range tried here, which also plateaued around
21-24% crash rate - so range magnitude isn't the main story either.

**Better-motivated hypothesis, not yet tested**: quadcopter hover
requires computing a precise steady-state thrust that's a direct,
near-linear function of the exact (randomized) mass and thrust
coefficient - get either wrong and the hover point itself shifts, not
just the dynamics around it. Pendulum balance is comparatively more
reactive/dynamic - a range of mass/damping/gear values still admit a
qualitatively similar stabilizing response. The belief mechanism here
only encodes *latency* history, never physics-parameter information, so
the policy may have no way to infer the current episode's actual
mass/thrust-coefficient from short-term interaction - a fundamentally
different missing ingredient than "more training" or "narrower range."
The sharp, well-motivated test, mirroring this project's own
`expose_latency_value` oracle-ablation precedent (used earlier in this
same investigation to isolate whether the missing ingredient was the
delay *value* itself): expose the TRUE per-episode mass_scale/thrust_
coeff_scale as an oracle observation and see if that closes the gap. Not
realistic for sim-to-real, but decisive for isolating the bottleneck -
if it works, the missing ingredient is confirmed to be physics-parameter
inference specifically (pointing toward a *learned* physics-belief
component as the real fix, analogous to the latency belief state); if it
doesn't, something else is wrong. See the dedicated section below.

**Where this leaves the standing objective**: the quadcopter proves the
latency-robustness mechanism transfers across embodiments. Whether the
FULL recipe (latency belief + physics DR + curriculum) transfers is
still open - genuinely unresolved, not negative.

### Oracle physics-exposure ablation (2026-08-02): is physics-parameter inference the missing ingredient?

Added `expose_physics_params` to `WorldModelBeliefWrapper` - appends the
TRUE per-episode `mass_scale`/`thrust_coeff_scale` (read from
`PyBulletPhysicsDRWrapper`'s `info["physics_dr_params"]`, cached at
`reset()` since physics is fixed for the whole episode and `step()`'s
own info never carries it) directly to the observation, alongside the
GRU belief state. `--physics-dr-oracle` CLI flag. Same status as this
project's own `expose_latency_value` ablation earlier in the investigation
(not realistic for sim-to-real, a diagnostic to isolate one specific
missing ingredient) - at eval (physics DR off), this is always the
neutral (1.0, 1.0) value, matching the "eval always NO_OP physics"
convention used everywhere else.

**Can't warm-start this one** - the observation space itself gained 2
dimensions (checked directly: `PPO.load(...)` raised a clear "observation
spaces do not match" error attempting to warm-start from the 104-dim
belief-fix-alone checkpoint into the new 106-dim oracle observation
space), so this trains from scratch. Expected this to be less risky than
a bare from-scratch attempt, reasoning that oracle exposure makes the
physics-adaptation half of the problem close to a direct lookup rather
than something requiring inference - smoke-tested clean, launched at 1M
steps (matching Stage 3's own first successful from-scratch-equivalent
budget), narrow physics-DR range (already the more promising of the two
tried).

**Result: inconclusive, confounded by non-convergence - not a clean test
of the hypothesis.** Crash rate 100% in BOTH conditions (OFF and ON),
reward OFF=167.1/ON=140.1, both far below the ~470 "converged, near-
ceiling hover" level every warm-started variant in this sub-thread
reached (training curve confirms: still oscillating around 188-217 mean
reward at the full 1M-step budget, never approaching convergence). This
is the well-known "learn everything at once" collapse mode this project
has hit repeatedly (pendulum's own bare from-scratch physics-DR attempt
collapsed to upright_frac~0.00-0.05 the same way) - reasoning that oracle
exposure would sidestep this collapse mode was wrong, or at least not
sufficient at this budget. **This result cannot distinguish "physics-
parameter inference isn't the missing ingredient" from "1M steps from
scratch just isn't enough to converge on this combined problem, oracle
info or not"** - the confound is real and the test as run doesn't
resolve it either way.

**To properly test the hypothesis** would need a new baseline: train the
oracle-augmented observation space (2 extra dims, but held at the
trivial constant (1.0, 1.0) since physics DR would be off) under latency
+ belief alone first - mirroring exactly how every other successful
checkpoint in this whole arc was built (establish it works without the
complication, THEN warm-start with the complication turned on) - then
warm-start that with `--physics-dr --physics-dr-oracle` turned on,
finally giving the oracle-vs-non-oracle comparison a fair, converged
starting point on both sides. This is a genuinely new experimental
design (a new training run to build a prerequisite checkpoint before the
real test can even run), not a mechanical continuation of what's already
in flight - flagged for direction rather than launched autonomously.

**Where the quadcopter physics-DR combination sub-thread stands now**:
still genuinely unresolved. Four warm-started attempts (wide/narrow x 2
increments) plateaued at 21-30% crash rate; the oracle ablation meant to
sharpen the diagnosis instead hit a different, confounding failure mode
(non-convergence from scratch) before it could test anything. Pausing
the autonomous chase here - the next well-motivated step (the oracle-
baseline-first design above) is a new experiment to design and launch,
not a quick check, and this sub-thread has now consumed substantial
compute across many variants without a resolution either way.

## Phase 2 cross-embodiment-transfer: consolidated conclusion (2026-08-04)

The standing objective (see Long-term vision above) was to prove the
pendulum's action-latency-robustness recipe - world-model belief state +
physics domain randomization + curriculum warm-start, built on
`RotaryPendulum` - transfers to a second, genuinely different
embodiment, as the actual thesis/patent-relevant claim rather than "N
robots solved." Two embodiments were tested against it. Pulling the
three results together in one place, since each currently lives in its
own multi-hundred-line section:

**1. Pendulum (source, `RotaryPendulum`) - DONE, 2026-07-30.** The full
recipe works: `worldmodel_fix` alone got latency-ON performance from a
near-zero floor to 0.22-0.51 at 4M steps; combining physics DR in from
scratch collapsed (the "learn everything at once" failure mode this
project hit again later on the quadcopter's oracle ablation); warm-
starting physics DR from the 4M `worldmodel_fix` checkpoint instead and
continuing on a curriculum fixed it, peaking at the 8M checkpoint
(latency-OFF mean 0.818 / latency-ON mean 0.663 / latency-ON worst-
corner 0.592), with a real regression by 10M. Reference artifact:
`runs/sac_rotarypendulum_noiseonly_latency_only_worldmodel_fix_physicsdr_1785391298/final_model.zip`.
This is the recipe being tested for transfer below.

**2. SO-101 (`reach` / `pick-place`) - CLOSED, genuine negative,
2026-07-31.** Action latency at 0-2 control steps (0-20ms @ 100Hz)
produced no measurable effect on either task design, at either of two
difficulty levels, across two pre-committed iterations (loose, then a
`Tight` variant explicitly redesigned to remove recovery slack - still
null, sign reversed). The recipe's transfer was never actually stress-
tested here, because its precondition - a real, reproducible latency-
induced gap for the recipe to close - was never established. This
scopes the pendulum's finding (fast, unstable balance dynamics vs.
SO-101's quasi-static manipulation at this control rate) rather than
contradicting it.

**3. Quadcopter (`HoverAviary`) - SPLIT RESULT, 2026-08-02.** Unlike
SO-101, latency's precondition holds here and holds robustly: at n=100,
reward OFF=444.0±64.2 vs. ON=368.1±128.3 (Welch p=4.97e-7), crash rate
OFF=10% vs. ON=36% (Fisher p=1.81e-5). Porting just the *latency-belief*
half of the pendulum's recipe (world-model belief state, no physics DR)
closed that gap to statistical non-significance by 2M steps (reward
Welch p=0.122, crash-rate Fisher p=0.497) - a clean, unambiguous
positive transfer result, and the one SO-101 could not produce because
its precondition never held. The *physics-DR* half of the full recipe
does not yet transfer: four warm-started attempts plateaued at 21-30%
crash rate under latency (~10x the no-DR reference), and a follow-up
oracle-physics-exposure ablation meant to isolate the missing ingredient
instead hit a from-scratch non-convergence confound before it could test
anything. Unresolved, not negative - the well-motivated next step (an
oracle-baseline-trained-under-latency-first design) is flagged, not
attempted, per the standing "don't invent new experiment designs
without a nod" discipline (see `OVERNIGHT-GOAL.md`'s hard stops for the
most recent instance of this rule).

**Consolidated answer to the standing objective**: the pendulum's
*latency-robustness* mechanism (world-model belief state closing a real
latency-induced gap) transfers to a second, structurally different
embodiment - confirmed on the quadcopter, where SO-101 couldn't even
pose the question. The *full* recipe, including physics DR, is
confirmed on its embodiment of origin but not yet shown to transfer;
that half of the claim stays open pending a new experimental design,
not a re-run of what's already been tried six times. This is treated as
the Phase-2 thesis result as it stands today - a genuine partial
transfer, honestly scoped, not a full "recipe transfers everywhere"
claim and not a null result either.

### Oracle-baseline-first attempt (2026-08-04): a new confound, not the clean test intended

Picked up the flagged next step from the section above: train the
oracle-augmented observation space (106-dim, the 2 extra mass_scale/
thrust_coeff_scale dims always held at the neutral (1.0, 1.0) value
since physics DR is off) under latency + belief alone FIRST, mirroring
exactly how every other successful checkpoint in this arc was built -
intended as a fair, converged prerequisite baseline before warm-starting
physics DR on top of it (the earlier oracle ablation couldn't do this
because it trained the oracle observation space and physics DR
simultaneously from scratch, and confounded on non-convergence instead
of testing the actual hypothesis).

**Stage A1 (1M steps, fresh)**: reward OFF=473.1 ON=458.6 (Welch
p=0.046), crash rate OFF=0% ON=4% (Fisher p=0.121) - not yet closed, but
in the same ballpark as expected at this budget (the non-oracle
belief-fix-alone reference "cut the gap by more than half at 1M steps,
then closed it... by 2M").

**Stage A2 (continued to 2M steps)**: this is where it broke from the
reference trajectory. Instead of closing further, the gap **opened and
became statistically significant**: reward OFF=473.4 ON=442.1 (Welch
**p=0.0045**), crash rate OFF=0% ON=8% (Fisher **p=0.0068**) - worse on
every number than both its own 1M checkpoint and the non-oracle
reference's 2M checkpoint (reward OFF=473.1/ON=463.9, crash OFF=0%/ON=2%,
p=0.122/p=0.497).

**Did not proceed to Stage B (the physics-DR warm-start).** The whole
point of training this checkpoint first was to get a fair, converged
stand-in for the belief-fix-alone baseline to warm-start physics DR
from - a control that was supposed to behave like the reference, not
diverge from it. It didn't converge to that reference; it regressed on
its very first continuation, in the direction of a *significant* latency
gap where the reference had none. Warm-starting physics DR onto this
checkpoint would confound the physics-DR question with this new,
unexplained regression - not a clean test, the same failure mode this
whole attempt was designed to avoid.

**Honest read**: merely adding two observation dimensions that are
information-theoretically inert (constant (1.0, 1.0) in both the
latency-OFF and latency-ON eval conditions here, since physics DR was
off throughout) was not actually a no-op for training dynamics - the
larger observation space changed how the policy generalizes under
latency well enough to flip a null result into a significant regression,
on a single continuation. Whether this is single-seed noise (this
project's standing caveat: every RL result in this arc is one seed) or
a real, reproducible sensitivity to nuisance observation dimensions
isn't resolved by this run alone, and isn't worth resolving with a
same-config reseed before checking in - that's exactly the "invent a
4th variant" move the stopping rule for this sub-thread was meant to
prevent.

**Where this leaves the quadcopter physics-DR question**: still
unresolved, now with a third distinct failure mode on record (plateaued
warm-started combination; from-scratch non-convergence confound;
now an oracle-baseline continuation regression) rather than a
resolution in either direction. Pausing here again, consistent with the
same discipline applied throughout this sub-thread - flagging for
Milav's direction rather than trying a fourth angle autonomously.

### Seed-reproducibility check on the oracle-baseline continuation regression (2026-08-05) - CLOSED, real and reproducible, not noise

Milav's direction ("plan overnight experiments for this," 2026-08-04):
apply this project's own established seed-reproducibility methodology
(same one used for the pendulum's recurrent-policy result) to the
question the oracle-baseline attempt above left open - was seed 0's
1M->2M regression real or single-seed noise? Pre-committed plan (full
text in `OVERNIGHT-GOAL.md` at the time): run seeds 1 and 2 through the
same Stage A1(1M)->A2(2M) pipeline; if >=2 of 3 seeds converge like the
non-oracle reference, treat seed 0 as noise and proceed to the physics-DR
warm-start (Stage B); if >=2 of 3 regress like seed 0, treat it as real
and stop - no 4th seed, no Stage B, no new mechanism. Required one real
infrastructure fix first: `--seed` wasn't threaded through this script's
RL stage at all (PPO and both env seeds were hardcoded to 0) - fixed,
verified `--seed 0` reproduces the old hardcoded-0 smoke-test numbers
exactly before trusting seed 1/2 results built on the same code path.

**All three seeds, 1M then 2M (continued), against the non-oracle
reference's converged 2M point (reward OFF=473.1/ON=463.9, crash
OFF=0%/ON=2%, Welch p=0.122, Fisher p=0.497):**

| seed | 1M reward OFF/ON | 1M crash OFF/ON | 1M Welch p | 2M reward OFF/ON | 2M crash OFF/ON | 2M Welch p | 2M Fisher p |
|---|---|---|---|---|---|---|---|
| 0 | 473.1/458.6 | 0%/4% | 0.046 | 473.4/442.1 | 0%/8% | 0.0045 | 0.0068 |
| 1 | 220.9/213.6 | 98%/99% | 0.365 | 402.3/312.4 | 23%/52% | 5.4e-6 | 3.7e-5 |
| 2 | 473.2/465.2 | 0%/2% | 0.135 | 473.4/418.6 | 0%/14% | 8.2e-5 | 7.5e-5 |

**3 of 3 seeds regressed on the 1M->2M continuation - not noise.** Three
different failure signatures (seed 0: modest regression from a near-
converged 1M point; seed 1: near-total non-convergence at 1M, matching
the earlier from-scratch oracle-ablation collapse signature, then a
partial but incomplete recovery by 2M; seed 2: the closest match to the
reference of any seed at 1M, 473.2/465.2 almost identical to the
reference's own converged numbers, then regressing anyway by 2M, crash
rate ON 2%->14%), but the same bottom line every time: none of the three
reproduced the non-oracle reference's behavior of the gap staying closed
or closing further under continuation. The reference improved from an
analogous point to full convergence by 2M; every oracle-augmented seed
moved the other way.

**Conclusion: this specific design flaw is real, not a fluke of seed 0.**
Adding two observation dimensions that are information-theoretically
inert in this configuration (held at the constant neutral value (1.0,
1.0) throughout, since physics DR is off) is NOT a no-op for this
training pipeline - it introduces a genuine, reproducible instability
under continued PPO training on this task, specifically manifesting as
degraded latency-robustness that doesn't show up in the otherwise-
identical non-oracle setup. Per the pre-committed decision rule: **no
Stage B** (the physics-DR warm-start) was run - there is no fair,
converged oracle-baseline checkpoint to warm-start it from, on any of
the three seeds tried, so running it now would confound the physics-DR
question with this unresolved instability rather than isolate it.

**What this closes and what it leaves open**: the oracle-observation-
space ablation - exposing the true mass/thrust-coefficient to test
whether physics-parameter inference is the missing ingredient for
combining physics DR with the belief fix - is not a valid tool for
answering that question on this embodiment with this architecture; it
doesn't survive contact with its own prerequisite baseline, reproducibly,
across three seeds. This closes the oracle-ablation avenue specifically.
It does NOT resolve the underlying question (does physics DR combine
with the quadcopter's latency-belief fix at all) - that remains open,
now having been approached four separate ways (plateaued warm-started
combination; from-scratch non-convergence; single-seed continuation
regression; now a confirmed-reproducible continuation regression) without
a resolution in either direction. Per the pre-committed cap (exactly
seeds 0/1/2, no more), stopping the autonomous chase on this sub-thread
here and flagging it for Milav's direction - a different mechanism
entirely (not another oracle-observation variant) is the well-motivated
next move if this gets picked up again.

## Tier 6 (2026-08-05, first attempt): multi-agent/swarm coordination - MultiHoverAviary

The one Tier 6 item never touched at all (the other, G1/H1 humanoid
locomotion, has its own section above, plateaued at 6M steps). Picked
over extending the paused quadcopter physics-DR chase or a larger
HandManipulateBlock budget - genuinely fresh ground, no money required
(unlike Tier 5 hardware), and directly reuses this session's now-deep
familiarity with `gym-pybullet-drones`' quadcopter stack rather than
starting a new toolkit from zero.

**Environment**: `multihover-aviary-v0` (`gym_pybullet_drones.envs.
MultiHoverAviary`, already installed and registered - checked directly
rather than assumed). A leader-follower hover task: `num_drones=2` by
default, each with its own staggered target altitude
(`TARGET_POS = INIT_XYZS + [0,0,1/(i+1)]`, so drone 0 targets 1m, drone 1
targets 0.5m), reward is the same `max(0, 2-dist^4)` term as single-agent
`HoverAviary`, summed across both drones. Critically: this is a single
Gymnasium env with a joint (num_drones, 72) observation / (num_drones, 4)
action Box space (verified directly: `obs.shape == (2, 72)`,
`action_space.shape == (2, 4)`), not a PettingZoo multi-env API - so it's
a **centralized, joint-policy** MARL formulation (one PPO `MlpPolicy`
flattens both drones' obs/actions and controls both), the simplest
possible starting point, not decentralized/independent-learner MARL.
Works with the existing generic trainer (`rlsim/train_gym_env.py`)
completely unmodified - smoke-tested (4096 steps) before committing to a
real run, no new wrapper code needed at all.

**First attempt** (`ppo_multihover_dr0_run1`, PPO, 1M steps, 8 parallel
envs, 201 eval points): real, substantial learning signal by quartile -
mean reward Q1 113.8 -> Q2 183.6 -> Q3 247.8 -> Q4 348.7 (+206% Q1->Q4),
mean episode length Q1 57.9 -> Q4 96.7 steps. **Honest caveat, checked
directly rather than trusting the quartile trend alone** (this project's
own standing discipline): the last ~35k steps of this budget show a
real, coupled decline in BOTH reward and episode length together (reward
335.2 -> 273.8, ep length 90.3 -> 74.1 steps, mostly monotonic across the
last 8 eval points) - a possible early instability, not just eval noise
on one metric. **Neither drone ever completed a full 240-step (8s)
episode even once** - max episode length observed across the whole run
was 125 steps (~52% of full duration), so "progress" here means getting
closer to both targets before an early truncation (a drone drifting
>2m off target or tilting >0.4rad), not stable sustained multi-agent
hover - the same "real progress, not a solved policy" honest framing
already used for the G1 humanoid attempt, not a claim of a working
swarm-hover policy yet.

**Decision**: the whole-budget quartile trend is an unambiguous, large
climb (matching this project's own precedent for when continuing has
paid off - rotary pendulum 2M->4M, G1 humanoid 2M->4M), so a first
continuation is standing practice, not a new design decision. The recent
35k-step dip is flagged explicitly as a caveat to watch on the
continuation's own eval trace, not treated as disqualifying on its own -
3.5% of the total budget isn't enough on its own to call a reversal
after such a strong net climb. Continuing to 2M steps now; will check the
raw eval data (both reward AND episode length, given they moved together
here) before deciding on a second continuation, same 1-2-increment cap
this project applies everywhere else.

**Continuation, 1M->2M**: the tail dip was noise, not the start of a
regression - it kept climbing hard, by quartile: reward Q1 332.3 -> Q4
767.5, episode length Q1 88.8 -> Q4 198.7. Last 10 eval points average
reward ~875 and episode length ~223 (max observed 242, essentially the
episode's own hard ceiling) - a qualitative jump from the first run's
125-step max: **most recent evaluation episodes now complete, or nearly
complete, the full 8-second flight for both drones without an early
crash**, not just "closer before crashing" anymore. Still climbing at
the very end of this budget too (last 10 points don't show a comparable
dip to before) - a second continuation is well-motivated by the same
standard this project applies everywhere (extend while still climbing,
stop checking in once it plateaus or regresses). Continuing to 4M steps;
will check the same two metrics (reward, episode length) again before
deciding on a third.

**Continuation, 2M->4M: converged - DONE.** By quartile, reward is
already flat from Q1 (938.7) through Q4 (946.7) and episode length is
pinned at 240.25 -> 241.59 - this run spent almost its entire budget
consolidating a plateau already reached early in the window, not still
climbing. Last 10 eval points: reward 948.4-948.9 (essentially
zero-variance), episode length **exactly 242 for all 10** - both drones
complete the full 8-second episode with no early truncation. Across the
last 20 eval points, 99% hit the exact 242-step ceiling. This is this
project's own standard "zero-variance plateau" signature for a solved
task (same phrase used for single-agent `HoverAviary`'s own convergence)
- stopping here, no further continuation warranted.

**A clean, quantitative check this actually solved the two-drone
problem, not just found a way to rack up reward**: single-agent
`HoverAviary`'s own converged ceiling (Tier 4 section above) is
Q4 474.18-474.20, also a zero-variance plateau. This 2-drone joint
policy converged to reward ~948-950 - **within a fraction of a percent
of exactly 2x** the single-agent ceiling (474.2 x 2 = 948.4). Both
drones reaching their own individual target altitude about as well as
the single-agent case does independently is exactly what "solving" this
centralized joint-policy formulation should look like, and the numbers
land on that prediction almost exactly, not just "high reward" that
could in principle come from gaming one drone's term at the other's
expense.

**Honest bottom line for this first Tier 6 multi-agent attempt**: a real
success, not just a first attempt with promise - 2-drone leader-follower
hover converges cleanly with the existing single-agent infrastructure and
PPO hyperparameters, unmodified, in 4M total steps (1M+1M+2M across three
runs). This is the simplest possible MARL formulation (centralized joint
policy, not decentralized/independent learners, no PettingZoo needed) -
a genuinely open next step, if this thread is picked up again, is either
scaling `num_drones` beyond 2 (untested how joint-policy training scales
with swarm size) or moving to a decentralized formulation (independent
per-drone policies, which is what "swarm coordination" usually implies
and this centralized approach sidesteps entirely) - flagged as a real
option, not attempted here.

## Quadcopter physics-DR combination: single-axis ablation (2026-08-23) - decisive, but not in the hypothesized direction

Picking this thread back up after it was paused 2026-08-05 (see "Seed-
reproducibility check on the oracle-baseline continuation regression"
above - the oracle-observation-space ablation closed as an invalid tool
for this question, the underlying "does physics DR combine with the
belief fix at all" question left open). Every physics-DR attempt so far
(wide/narrow warm-started combinations, both failed oracle variants)
randomized mass AND thrust-coefficient together, so it was never
possible to tell whether one axis was driving the elevated crash rate
specifically, or whether jointly inferring two parameters was itself the
difficulty. Ran the two halves apart: narrow-range mass-only DR (thrust
pinned at nominal, `(1.0, 1.0)`) and narrow-range thrust-only DR (mass
pinned at nominal), each warm-started from the same 2M belief-fix-alone
checkpoint, +1M steps (to 3M, matching the existing narrow-range-both
run's own first increment for a fair comparison). Added
`--physics-dr-axis {mass,thrust}` to `diag_quadcopter_hover_worldmodel.py`
for this (pins the unused axis to `NO_OP_RANGE` in `_make_base_env`).

**One real bug caught before trusting the first result**: the first
launch attempt used `--target-timesteps 1000000`, intended as "train for
1M more steps" - but the flag is an ABSOLUTE target, and the warm-start
checkpoint was already at step 2,007,040. `remaining = target -
num_timesteps` went negative, so `model.learn()` silently did ~0 real
training, and the eval that followed was just re-evaluating the
unchanged 2M checkpoint (confirmed: both "results" were bit-identical to
the belief-fix-alone 2M reference numbers - the giveaway, in hindsight,
was the log's own "Resumed at num_timesteps=2007040" line making the
mismatch obvious). Fixed by using the correct absolute target
(3,000,000) and relaunching both runs from scratch (the broken attempt's
checkpoints/logs were renamed `.bad`, not deleted).

**Results, against the existing narrow-range-both-axes 3M point and the
belief-fix-alone 2M reference:**

| condition | reward OFF | reward ON | gap | Welch p | crash OFF | crash ON | Fisher p |
|---|---|---|---|---|---|---|---|
| belief-fix 2M (no DR) | 473.1 | 463.9 | 9.2 | 0.122 | 0% | 2% | 0.497 |
| +physicsDR narrow, BOTH axes, 3M | 472.0 | 394.4 | 77.6 | 1.2e-06 | 0% | 21% | 3.0e-07 |
| +physicsDR narrow, MASS only, 3M | 470.7 | 375.7 | 95.0 | 2.8e-07 | 0% | 24% | 2.5e-08 |
| +physicsDR narrow, THRUST only, 3M | 472.6 | 398.4 | 74.2 | 3.1e-06 | 0% | 20% | 6.6e-07 |

**No dominant axis - the hypothesis this ablation was designed to test
did NOT hold.** Mass-only (24%) and thrust-only (20%) bracket the
both-axes result (21%) almost symmetrically, and all three are
practically indistinguishable from each other (all ~10-12x the 2%
no-DR reference, all highly significant vs. 0% on their own). If one
axis were meaningfully harder to compensate for than the other,
dropping the easier one should have recovered most of the gap back
toward the 2% reference - it didn't, for either axis. **Even a single
physics-DR axis, at the already-"narrow" perturbation magnitude, is
independently sufficient to degrade this policy's hover precision under
latency by roughly the same amount as randomizing both together.**

**What this rules out, and what it leaves open**: rules out "the
difficulty is from having to jointly infer two physics parameters at
once" as the explanation - a single parameter alone reproduces nearly
the full effect, so this isn't a dimensionality problem. It also
weakens the motivation for a range-magnitude-only fix (e.g. an annealed
DR-range curriculum): narrower ranges did help before (wide 26-30% ->
narrow-both 21-24%), but this result shows the sensitivity isn't
specifically about handling two simultaneous axes, so a curriculum
built purely around range magnitude may not be attacking the right
variable. The more basic possibility this leaves standing: quadcopter
hover may simply require thrust-precision tighter than what ANY physics
perturbation this policy's current capacity/training recipe can absorb
- closer to a capacity or representation-learning question (does the
belief GRU need to encode more than latency history to be robust to
physics variation at all, even along a single axis) than a
"which range/curriculum" question. Not designing that next step here -
per this project's own standing discipline for this sub-thread (four
prior autonomous-chase attempts already closed without resolution, most
recently the oracle-observation avenue on 2026-08-05), flagging for
Milav's direction rather than picking a sixth angle unprompted.

**Where the quadcopter physics-DR combination sub-thread stands now**:
still unresolved, now five approaches tried (wide/narrow warm-started
both-axes; from-scratch oracle ablation; oracle-baseline-first with a
3-seed reproducibility check; this single-axis ablation) without a
positive resolution. The single-axis result is itself a real, decisive
finding (cleanly rules out the two-parameter-inference framing) even
though it didn't point toward an easy fix - not a wasted diagnostic.

## Quadcopter world-model transfer check under physics DR (2026-08-23) - a real gap the pendulum arc never had

Before designing a new RL-side mechanism to follow up the single-axis
ablation above, checked something the pendulum arc did BEFORE ever
combining physics DR with its belief fix, but that was never actually
run for the quadcopter: does the EXISTING (nominal-physics-trained)
world model's dynamics-prediction still hold up under physics-randomized
rollout data, or does the belief state it feeds the policy become
unreliable exactly when physics DR is on? Added `--stage check-transfer`
to `diag_quadcopter_hover_worldmodel.py` (ported from
`diag_rotary_pendulum_worldmodel.py`'s own version) plus physics-DR
support in Stage 1's `collect_sequences` (previously latency-only,
fixed nominal physics only - no way to collect physics-varied rollout
data at all). Collected 300 fresh episodes under narrow-range physics DR
+ latency using the original raw-latency rollout policy (not a belief-
augmented one - Stage 1's own established convention), then evaluated
the existing Stage 2 world model (`runs/quadcopter_belief_worldmodel_stage2_1785646169/world_model.pt`,
trained on nominal-physics-only data) against it, no retraining.

**Result: a real, measurable degradation - the opposite of the pendulum's
own finding.**

| | aggregate MSE reduction vs. naive | R² min | R² median | R² max | dims below zero |
|---|---|---|---|---|---|
| original training-time validation (nominal physics) | 56.7% | 0.207 | 0.582 | 0.899 | 0/72 |
| this check (narrow physics DR + latency, n=300 episodes) | 41.1% | -0.442 | 0.430 | 0.871 | 5/72 |

For comparison, the pendulum's own equivalent check found the opposite
pattern - its physics-DR aggregate MSE reduction (60.8%) was actually
slightly HIGHER than its own nominal validation (50.4%), the basis for
that arc's "decisively positive - no retraining needed" conclusion. The
quadcopter's world model instead gets measurably WORSE under physics
variation: the aggregate reduction drops by 15.6 points, the median
per-dim R² drops by 0.15, and 5 of 72 dimensions flip to R² < 0 (the
trained model is now worse than the trivial "predict no change"
baseline on those dims, where it beat that baseline on ALL 72 originally).
Not a catastrophic collapse - most dimensions (67/72) still have positive
R² and the aggregate reduction is still meaningfully better than naive -
but a genuine, checked degradation, not noise dressed up as one (n=300,
consistent with the ~250-300 episode sample sizes this project treats as
adequately powered elsewhere in this same arc).

**Why this matters for the physics-DR combination sub-thread**: every
attempt so far (wide/narrow warm-started both-axes; the failed oracle
variants; this ablation's own mass-only/thrust-only runs) implicitly
assumed the belief GRU's hidden state stays a reliable signal once
physics DR is turned on, and focused entirely on the RL/policy side of
the problem. This check shows that assumption doesn't hold here the way
it did for the pendulum - the dynamics-prediction signal ITSELF degrades
under physics variation, before the RL policy even gets a chance to use
it well or badly. No RL-side fix (bigger belief network, auxiliary
observation, curriculum) can fully compensate for a belief state that is
measurably less accurate at its source. This reframes the single-axis
ablation's "no dominant axis, and even one axis alone is enough to hurt"
finding as consistent with, not contradicting, this result - if the
world model's predictions degrade under NUMERIC physics variation
regardless of which parameter varies, RL-side symptoms not being
axis-specific is exactly what that would produce.

**Well-motivated next step, not yet run**: retrain the world model
itself (Stage 1+2) on rollout data collected under physics DR - the
literal missing precondition, and a small/cheap experiment relative to
another RL warm-start (data collection + ~30-epoch supervised training,
no GPU-heavy PPO needed) - before touching the RL/policy side at all.
Flagged as the leading candidate for the next mechanism to try,
alongside (not instead of) the previously-floated RL-side ideas
(auxiliary physics-prediction head, larger belief capacity) - not
launched here, per this project's standing practice of designing before
running rather than picking automatically.

## Quadcopter physics-DR combination: world-model retrain result (2026-08-24) - a clean negative, rules out the belief-signal-quality hypothesis

Follow-through on the transfer-check gap found above: retrained the
world model (Stage 1+2) on the 300-episode physics-DR + latency rollout
dataset already collected for the transfer check, then rebuilt the
belief-fix pipeline on top of it from scratch (not warm-started onto the
old checkpoint - swapping the belief-generating GRU's weights while
keeping old policy weights that were tuned to interpret the OLD GRU's
specific hidden-state values would itself be a confound, the same class
of shortcut-induced instability this project hit with the oracle-
baseline continuation regression from just 2 added constant dims).

**New world model, trained on physics-DR data**: 48.1% aggregate MSE
reduction, R² range [0.057, 0.837], **0/72 dimensions below zero** -
directly fixes the 5/72-dims-negative failure the transfer check found
on the old (nominal-only-trained) model, and closes most of the
41.1%->56.7% gap to the original nominal-only validation number (0.481
here vs 0.411 for the old model evaluated on the same kind of data).

**Stage 3a, belief-fix-v2 (2M, from scratch, latency only, new world
model)**: reward OFF=472.7/ON=461.5 (gap not significant, Welch
p=0.061), crash OFF=0%/ON=3% (Fisher p=0.246) - matches the original
belief-fix-alone 2M checkpoint (473.1/463.9, 0%/2%) closely enough to
trust as a fair, equally-competent starting point. Confirms the new
world model supports an equally good latency-only policy - the
comparison that follows isn't confounded by a worse baseline.

**Stage 3b, physics-DR narrow warm-start from belief-fix-v2 (+1M to
3M)** - the real test:

| condition | reward OFF | reward ON | gap | Welch p | crash OFF | crash ON | Fisher p |
|---|---|---|---|---|---|---|---|
| belief-fix v1 (old WM), 2M | 473.1 | 463.9 | 9.2 | 0.122 | 0% | 2% | 0.497 |
| belief-fix v2 (new, physics-DR-trained WM), 2M | 472.7 | 461.5 | 11.1 | 0.061 | 0% | 3% | 0.246 |
| +physicsDR narrow, v1 (old WM), 3M | 472.0 | 394.4 | 77.6 | 1.2e-06 | 0% | 21% | 3.0e-07 |
| +physicsDR narrow, v2 (new WM), 3M | 470.3 | 383.0 | 87.3 | 4.3e-07 | 0% | 22% | 1.3e-07 |

**Essentially no improvement - a clean negative result.** Crash rate
under latency+physics-DR is 22% with the retrained world model vs. 21%
with the original, statistically and practically the same, despite the
new world model's independently-verified better prediction quality
(0/72 dims below zero vs. 5/72). **This rules out "the belief signal is
degraded at the source" as the (sole) explanation for why physics DR
doesn't combine cleanly here** - improving the belief state's own
accuracy did not translate into better downstream robustness. The
transfer-check finding was real (the old model's predictions genuinely
were worse under physics DR), but fixing it didn't fix the thing that
actually matters for this question.

**Where this leaves the quadcopter physics-DR combination sub-thread**:
now SIX approaches tried without a positive resolution - wide/narrow
warm-started both-axes; from-scratch oracle ablation; oracle-baseline-
first with a 3-seed reproducibility check; single-axis ablation (no
dominant parameter); and now world-model retraining (rules out belief-
signal quality). Two candidate explanations are now cleanly ruled out
(two-parameter-inference difficulty; belief-state prediction accuracy).
What's left, not yet tested: policy/value network capacity (the current
architecture may simply lack capacity to jointly represent a near-zero-
variance hover policy and physics-robustness); the previously-floated
annealed DR-range curriculum (gradual introduction over training, vs.
every attempt so far switching DR on at full strength from step 1 of a
continuation); or accepting this as this embodiment's honest limit for
this specific recipe (world-model belief + physics DR + curriculum
warm-start) and treating it as a real, informative negative alongside
the already-solid latency-robustness-alone transfer result. Not picking
a seventh angle autonomously - flagging for Milav's direction, per this
sub-thread's own standing practice every time it's reached this point.

## Publication push: extending the CBF ablation toward a workshop submission (2026-08-24, campaign in progress)

Surveyed the whole project for publication-worthy results. The Phase 2
CBF hard-filter vs. soft-reward-shaping ablation (Ant-v5 + HalfCheetah-v5
generalization check, `results/*_barrier_ablation_results.json`) is the
strongest candidate - the only section with proper multi-seed stats
(Welch's t-tests, n=4/condition) and a committed reproducible artifact.
Milav's direction: push it toward a safe-RL workshop submission rather
than invest first in multi-seed reproduction of the (bigger, but
single-seed-throughout) action-latency cross-embodiment thread.

**Two extensions agreed before launching**: (1) seeds 4->8 per condition
on the two existing environments (Ant-v5, HalfCheetah-v5) - a more
typical workshop-paper seed count than 4; (2) a third environment,
Humanoid-v5, chosen to directly test the untested "idle-jitter-niche"
hypothesis from the original HalfCheetah generalization check (alive-
bonus + forward-velocity reward, structurally similar to Ant - predicted
to REPLICATE the jitter-hacking exploit if the hypothesis is right,
giving 2 replicates on the "free idle jitter" side vs. HalfCheetah's 1
null result on the "no niche" side).

**Verified before committing to the full campaign**: all four variants
(baseline/soft_bf/hard_filter_only/hard_filter_reward) train, evaluate,
and aggregate cleanly on Humanoid-v5 with zero code changes -
`train_ant_barrier_ablation.py`'s `--env-id` flag and
`eval_ant_ablation.py`'s auto-detected actuated-DOF jitter metric
(already generalized past Ant's fixed-6-DOF-root assumption during the
original HalfCheetah check) both worked first try on a full train+eval
smoke test.

**Campaign**: 48 new 1M-step training runs (4 variants x 4 new seeds x 2
existing envs = 32, plus 4 variants x 4 seeds x Humanoid-v5 = 16),
queued via `cbf_ablation_queue.sh` (scratchpad) at 2 concurrent slots
(physics stepping is CPU-bound per this project's README; 2x
`--n-envs 4` runs = ~10 processes on the 12-thread machine). Original
single-run wall-clock was ~50-60 min each, so this is a genuinely long
campaign (rough estimate high-teens to low-20s of hours), expected to
span well beyond one session - tracked here so a later session can
pick up cleanly. Launched 2026-08-24; not yet complete.

**Not yet decided**: whether to also extend Humanoid-v5 to 8 seeds
(matching the other two envs) once its first 4-seed pass confirms or
denies the replication prediction - deferred until those results land,
per this project's own standing practice of not pre-committing follow-
up compute before seeing what the first pass shows.

## Publication push: CBF ablation campaign results (2026-08-25) - confirms core finding, third-task choice was a process miss

The 48-job campaign (seeds 4-7 on Ant-v5/HalfCheetah-v5, seeds 0-3 on
Humanoid-v5) completed. **Ant-v5 and HalfCheetah-v5 at n=8 both confirm
the original n=4 findings cleanly** - every mean lands within noise,
jitter estimates got tighter (soft_bf's std on Ant dropped from 1.10 to
0.77), and several comparisons that were only marginally significant at
n=4 are now solidly significant at n=8 (e.g. both hard-filter conditions
now suppress jitter significantly *below* baseline on Ant, not just below
soft_bf). Full updated tables and Welch's t-tests in
`results/writeup_draft.md` Sections 4.1-4.2.

**Process error, caught before it caused real damage but worth recording
honestly**: picked Humanoid-v5 as the third environment via a freshly-
reasoned hypothesis (alive-bonus + forward-velocity reward structure)
without first reading `results/writeup_draft.md`'s own Section 8, which
had already reasoned through this exact "which third task" question in
more depth and specifically recommended Hopper-v5 instead - reasoning
that Hopper's low-natural-jitter single-leg gait is a sharper test of the
draft's actual mechanistic hypothesis (gait jitter level) than Humanoid
is. Should have checked existing planning artifacts before generating a
new one. The Humanoid result itself is still real and usable, not
wasted - see below - but Hopper-v5 remains the properly-targeted next
step, now for a sharper reason than originally scoped (see writeup
Section 5.2).

**Humanoid-v5 result (n=4): does NOT replicate Ant's exploit, despite
having Ant-level low natural jitter** - soft_bf jitter significantly
*lower* than baseline (p=0.023), same direction as HalfCheetah, opposite
of Ant. This is more informative than a simple "third data point" - it
falsifies the original "natural gait jitter level" hypothesis as
*sufficient* (Humanoid has the precondition, low baseline jitter, and
still doesn't show the exploit), not just as generally supported. Revised
candidate explanation, written up in the draft: morphology/stability
margin (Ant's wide, hard-to-destabilize quadrupedal stance vs. Humanoid's
narrow bipedal balance, where jitter risks a fall even without an
explicit penalty), not gait jitter level per se. Neither hypothesis is
independently confirmed yet - Hopper-v5 (low natural jitter AND arguably
even less stable than Humanoid) is identified as the task that can best
separate the two, not just add a data point.

**results/writeup_draft.md updated in full** (title/status, abstract,
all three results sections with complete Welch's t-test batteries,
revised Section 5.2 discussion, updated limitations and future-work
sections) - the paper draft now honestly reflects all three tasks and
the process note about the Humanoid/Hopper mix-up, rather than presenting
Humanoid as if it had always been the planned choice.

**Where the publication push stands**: Ant-v5 and HalfCheetah-v5 are now
at a solid n=8 with the original findings intact - close to submission-
ready on those two tasks alone. Humanoid-v5 adds a genuine, informative
complication to the mechanistic story but needs its own seed extension
(n=4->8) before its conclusions carry equal weight. Hopper-v5, still not
run, is the properly-targeted next task. Not launching Hopper
autonomously - flagging for direction, same discipline as every other
compute-committing decision point in this project.

## Publication push: Hopper-v5 resolves the mechanistic hypothesis (2026-08-25, same day)

Ran Hopper-v5 (4 variants x 4 seeds, 16 jobs) the same day as the
Humanoid-v5 result above, once it became clear Humanoid alone couldn't
distinguish the two live hypotheses from `results/writeup_draft.md`'s
Section 5.2 (gait-jitter-level vs. morphology/stability-margin) - both
predict an ambiguous-to-uninformative result on Humanoid, since it's low
on both variables simultaneously. Hopper was already the draft's own
original recommendation for exactly this reason (low natural jitter,
narrower stability margin than Humaniod) - verified train+eval+jitter-
metric compatibility with a quick smoke test first, same as Humanoid,
zero code changes needed.

**Result: Hopper does NOT replicate the exploit either** (soft_bf jitter
significantly lower than baseline, p=0.027, n=4) - **but its baseline
jitter (4.46) is NOT clearly low** the way the gait-jitter-level
hypothesis needs it to be (it sits between Ant's 2.72 and HalfCheetah's
10.3, closer to the middle than to Ant's end) - so gait-jitter-level is
weakly/wrongly predictive here, while morphology/stability-margin
(Hopper's single-point ground contact is arguably the narrowest margin
of all four tasks) correctly predicts no exploit.

**Full 4-task picture, decisive**:

| task | baseline jitter | exploit? | stability margin |
|---|---|---|---|
| Ant-v5 | 2.72 (low) | YES (p<0.0001) | wide quadrupedal, high |
| HalfCheetah-v5 | 10.31 (high) | no (p<0.0001) | planar, not comparable |
| Humanoid-v5 | 2.64 (low) | no (p=0.023) | narrow bipedal, low |
| Hopper-v5 | 4.46 (medium) | no (p=0.027) | single-point, lowest |

Gait-jitter-level explains only Ant (the task it was originally built
from) and is contradicted or uninformative on the other three.
Morphology/stability-margin explains all four: the one morphology with a
wide, passively-stable base (Ant) is the only one where jitter is
apparently "free" enough to be exploited. **This is now the leading
mechanistic account for the whole finding**, though still inferred from
cross-task correlation rather than directly manipulated (see
`results/writeup_draft.md` Section 8 for a proposed direct-manipulation
follow-up - narrowing Ant's own stance, or adding an instability-
termination condition to a task that lacks one - not run here).

`results/writeup_draft.md` fully updated (new title reflecting the
stability-margin finding, Section 4.4, resolved Section 5.2, updated
5.3/6/7/8) and committed. **Where the publication push stands**: all
four originally-relevant tasks are now run. Ant-v5 and HalfCheetah-v5 are
solid at n=8; Humanoid-v5 and Hopper-v5 (the two tasks carrying the
stability-margin argument) are still at n=4 and need the same seed
extension before the four-task story is uniformly well-powered - the
next natural step if this continues, not launched here.

## Publication push: seed extension on Humanoid-v5/Hopper-v5 (2026-08-25, campaign in progress)

Both tasks carrying the morphology/stability-margin argument were still
at the original n=4 with several non-significant comparisons. Queued a
32-job campaign (2 tasks x 4 variants x 4 new seeds [4-7]) to bring both
up to n=8, matching Ant-v5/HalfCheetah-v5. Launched 2026-08-25 at 2
concurrent slots; not yet complete. Once done: re-run
`eval_ant_ablation.py` on both tasks at seeds 0-7, update
`results/writeup_draft.md` Sections 4.3/4.4 with the tightened stats, and
check whether any of the currently-non-significant comparisons (soft_bf
vs. baseline reward on Humanoid p=0.62; hard_filter_only vs.
hard_filter_reward reward on both tasks) become significant with more
seeds - or whether they stay flat, which would itself be informative
(supporting "the barrier mechanism just isn't very active on these
low-stability-margin tasks" over "underpowered so far").

## Publication push: Humanoid-v5/Hopper-v5 confirmed at n=8 (2026-08-26)

Seed extension campaign (32 jobs) complete. Both non-replication findings
got MORE statistically significant at n=8, not less - soft_bf vs.
baseline jitter: Humanoid p=0.023->0.0041, Hopper p=0.027->0.0008. The
"filter-alone-underperforms-filter+reward" null that held on Humanoid/
Hopper at n=4 (p=0.36, p=0.55) stayed essentially flat at n=8 (p=0.82,
p=0.95) - confirmed as a genuine non-effect on these two tasks, not an
artifact of low power. No result reversed across either seed-count step
taken on any of the four tasks so far.

**All four tasks (Ant, HalfCheetah, Humanoid, Hopper) are now at a
uniform n=8.** `results/writeup_draft.md` fully updated (n=8 tables/stats
throughout Sections 4.3/4.4/5.2/5.3, limitations/future-work sections
revised to remove the now-resolved seed-count asymmetry, future work
reprioritized toward a direct stability-margin manipulation test as the
clear next step). This is now genuinely close to submission-ready as a
workshop paper on the core empirical claim - what remains is polish
(LaTeX formatting, camera-ready figures) and, ideally, one more
experiment (Section 8 item 1: directly manipulate stability margin
rather than infer it from cross-task correlation) before that claim is
as tightly supported as the seed statistics already are.

## Publication push: direct stability-margin manipulation test (2026-08-26, campaign in progress)

Milav's direction: prioritize this over restarting the quadcopter
physics-DR thread. The four-task morphology/stability-margin finding
was correlational (four naturally-differing morphologies); this tests
it directly on ONE task, holding morphology/reward/task fixed, varying
only how costly instability is. Ant-v5's `healthy_z_range` constructor
kwarg (confirmed via `inspect.signature`, default (0.20, 1.00)) is the
lever - tightening it makes the existing terminate_when_unhealthy
condition bite sooner, without touching morphology, reward function, or
action space at all.

Two new margin levels, thresholds picked from actually sampling
z-trajectories under the existing default-margin baseline/soft_bf
checkpoints (not chosen blind): `medium` (0.35, 0.95) and `strict`
(0.45, 0.85). The existing default-margin (0.20, 1.00) n=8 data
(`results/ant_barrier_ablation_results.json`) is reused as the third
margin level rather than re-run. New scripts:
`rlsim/train_ant_stability_margin.py`, `rlsim/eval_ant_stability_margin.py`
- baseline/soft_bf only (the hard-filter conditions test a different
question, not needed here), same PPO hyperparameters as the main
ablation. Verified end-to-end with a smoke test on all 4 (margin x
variant) combinations before committing to the real campaign.

**Campaign**: 16 runs (2 margins x 2 variants x 4 seeds), queued at 2
concurrent slots. Launched 2026-08-26; not yet complete. Prediction if
the stability-margin hypothesis is right: soft_bf's jitter advantage
over baseline should shrink or disappear as the margin tightens
(medium -> strict), since jitter becomes progressively more likely to
trigger early termination rather than being "free." If jitter-hacking
persists essentially unchanged across all three margins, that would
undercut the hypothesis and point back toward morphology per se
(leg/joint geometry, not survival cost) as the real driver.

## Publication push: stability-margin causal test result - clean dose-response, hypothesis confirmed (2026-08-26)

16-job campaign complete (2 margins x baseline/soft_bf x 4 seeds).
**Result: a clean, monotonic dose-response, real causal support for the
morphology/stability-margin hypothesis.**

| margin | baseline jitter | soft_bf jitter | gap | p |
|---|---|---|---|---|
| default (0.20,1.00), n=8 | 2.723 | 5.471 | 2.748 | 0.00002 |
| medium (0.35,0.95), n=4 | 3.121 | 5.363 | 2.242 | <0.00001 |
| strict (0.45,0.85), n=4 | 3.345 | 4.504 | **1.159** | **0.050** |

Tightening Ant-v5's own `healthy_z_range` (holding morphology, reward,
and action space completely fixed) shrinks the jitter-hacking exploit's
magnitude in a straight line as instability gets costlier - roughly
halving from default to strict, landing right at the conventional
significance boundary at the strictest margin tested. This is real
causal evidence, not another correlational data point - the single-
variable manipulation the four-task comparison couldn't offer on its
own. Not fully eliminated at n=4/strict (p=0.050 is a boundary, not a
clean null) - extending strict to n=8, or testing an even tighter
margin, are the natural next steps to see whether the trend continues
to a full null or plateaus. Also noted a not-fully-explained pattern:
soft_bf's episodes end much earlier under tighter margins (dying more
from its own instability) without its jitter level dropping as much as
the episode-length change would suggest - flagged as needing a closer,
per-step (not per-episode-mean) look, not resolved here.

`results/writeup_draft.md` updated throughout (new Section 4.5, revised
5.2/6/7/8, updated abstract and status header) - fifth draft revision.
**Where the publication push stands**: the paper now has both
correlational (four tasks) and causal (direct manipulation) support for
its central mechanistic claim - a genuinely stronger position than most
workshop submissions in this space. Remaining open items are refinements
(extend strict to n=8; root-cause the dies-more-vs-jitters-less pattern;
alpha-gain sweep; related-work pass), not missing core evidence. Not
launching any of these further extensions autonomously - flagging for
direction, same discipline as every other point in this campaign.

## Publication push: extending strict margin to n=8 (2026-08-27, campaign in progress)

The stability-margin causal test's strict condition (0.45, 0.85) landed
right at the significance boundary (p=0.050, n=4) - extending to n=8
(seeds 4-7, 8 jobs) to resolve whether that holds, strengthens, or was
partly noise, matching every other condition's seed count in this
draft. Launched 2026-08-27; not yet complete.

## Shared-machine GPU incident: strict-margin seed extension stopped mid-flight (2026-08-27)

Another Claude session on this same machine (`ltx-avatar-lora-c6`,
working on unrelated `ltx-avatar-lora` work) mistakenly `kill -9`'d two
of this campaign's jobs (strict-margin baseline seeds 5/6) around 12:43,
having misidentified them as leftovers from its own crashed processes.
Its own repeated forceful kills of GPU-holding processes appear to have
left the ROCm/KFD driver in a degraded state - a fresh `torch.cuda`
call from that session's process hung indefinitely afterward.

**Checked directly rather than assumed**: this session's own two
"running" jobs (baseline seed7, soft_bf seed4) were independently
confirmed to be genuinely hung, not just slow - 9.6 hours elapsed with
zero training-log output (normally appears within seconds). Also
verified this project's own torch install is unaffected and correct
(`torch.__version__`=2.9.1+debian, `torch.version.hip`=7.1.52801-9999,
`torch.version.cuda`=None, via the project's own activation path) -
the peer session's report of a CUDA-build torch (2.13.0+cu130) on this
machine didn't match what this project's venv actually runs, most
likely checked via a different path/environment than this project's own.

**Action taken**: killed both hung processes plus two more (soft_bf
seeds 5/6) that had auto-launched as orphans from the now-dead queue
script in the interim, confirmed via `rocm-smi --showpids` that zero
KFD processes remain on the GPU from this session. Removed the resulting
partial run directories (no `final_model.zip` in any of them, so no risk
of a corrupted checkpoint being picked up by a later eval pass).

**Campaign status: incomplete, stopped, not resumed autonomously.** Only
`strict` baseline seed4 completed before the incident (n=5 now for
strict baseline, still n=4 for strict soft_bf - the comparison in the
"clean dose-response" section above is UNCHANGED, still built entirely
from the original n=4/n=4 pass). Not relaunching until the shared
GPU/driver situation is resolved - that decision (driver module reload
vs. reboot vs. just waiting) belongs to Milav, flagged directly rather
than assumed. Same discipline as every other compute-launch decision in
this project: pause and flag rather than push through an unclear
shared-resource state.
