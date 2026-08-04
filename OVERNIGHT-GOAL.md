# Overnight goal (rewritten 2026-08-05, supersedes the 2026-08-03 version)

Short, operational charter for autonomous work while Milav is away -
distinct from `RESEARCH-GOAL.md`, which is the full research log and
remains the source of truth for project state (see its "Current status
snapshot" section for the up-to-date picture). This file is scoped to
tonight's session only; it's fine for it to go stale by morning.

## What's running right now

Seed-reproducibility check on the quadcopter oracle-baseline-first
design (`rlsim/diag_quadcopter_hover_worldmodel.py --physics-dr-oracle`,
no `--physics-dr`). Explicitly scoped and launched with a nod from Milav
tonight ("plan overnight experiments for this," directly following the
oracle-baseline-first writeup in RESEARCH-GOAL.md's "Oracle-baseline-
first attempt (2026-08-04)" section) - this is NOT a from-scratch design
invented autonomously, it's this project's own established
seed-reproducibility methodology (same one used for the pendulum's
recurrent-policy result) applied to a specific open question. Full
context and the exact reasoning below.

## Why this run exists (see RESEARCH-GOAL.md for the full arc)

The oracle-baseline-first attempt (2026-08-04) trained a 106-dim
oracle-observation-space checkpoint under latency+belief alone (physics
DR off, the 2 extra dims held at the neutral (1.0,1.0) constant) as a
prerequisite before warm-starting physics DR on top of it. At 1M steps
it tracked the non-oracle reference fine (Welch p=0.046, in the same
ballpark as expected). At 2M (one continuation) it broke from the
reference instead of converging further: **reward ON dropped from 458.6
to 442.1, crash rate rose to 8%, gap went from non-significant to Fisher
p=0.0068** - worse than both its own 1M point and the non-oracle
reference's 2M point. Never reached Stage B (the physics-DR warm-start)
because the prerequisite baseline itself never stabilized.

Single seed (seed=0, this arc's standing default). Whether that
regression is real (the 2 always-constant oracle dims genuinely
destabilize continuation on this task) or seed noise (a butterfly-effect
difference from a slightly larger input layer's random init cascading
through training) is not decidable from n=1 - this project's own
precedent (pendulum recurrent-policy seed check, RESEARCH-GOAL.md
2026-07-28) is to check reproducibility before treating a single run as
signal, not chase a new design on top of an unconfirmed result.

## The plan (pre-committed, decide the cap before seeing results)

Each `--stage rl` run at this env/hyperparameters takes ~25-30 min per 1M
steps on this GPU (measured directly from the 2026-08-04 runs) - budget
is not the constraint here, decision discipline is.

1. **Seed 1**: Stage A1 (1M, `--seed 1` via `--physics-dr-oracle`, fresh)
   -> Stage A2 (`--continue-from`, target 2M). Check against the raw
   eval data (reward + crash rate + both p-values), not just the printed
   summary line.
2. **Seed 2**: same, `--seed 2`. (Note: `train_rl()` in this script
   doesn't currently take a `--seed` CLI flag for the RL stage - the PPO
   constructor call hardcodes `seed=0`. This needs a one-line change
   (thread `args.seed` through, default 0 to keep every existing result
   reproducible) before these runs can differ from seed 0 at all. Make
   that change first, smoke-test it changes nothing when seed=0 is
   passed explicitly, then use it.)
3. **Decision rule, fixed in advance:**
   - If **2 of the 3 seeds (0, 1, 2)** converge like the non-oracle
     reference (2M gap non-significant, roughly reward ON >455, crash
     ON <=4%) - treat seed 0's regression as noise. Take the best-
     converged seed's 2M checkpoint and run **Stage B**: warm-start with
     `--physics-dr --physics-dr-narrow --physics-dr-oracle`, +1M
     increment. This is the ONE new thing this plan pre-authorizes
     beyond the seed check itself, because it was already the intended
     next step before the regression interrupted it - not a new design
     invented tonight. Write up whatever Stage B shows (works, plateaus,
     regresses) as the answer.
   - If **2 of the 3 seeds regress/stay significant** like seed 0 did -
     that's a real, reproducible finding on its own: the oracle-
     observation-space approach doesn't reliably reproduce the belief-
     fix-alone baseline on this embodiment, so it isn't a valid tool for
     isolating physics-parameter inference here regardless of what
     physics DR would show layered on top. Write this up honestly in
     RESEARCH-GOAL.md, commit, and **STOP** - do not run a 4th seed, do
     not try Stage B on a checkpoint that failed the reproducibility
     check, do not pivot to a different oracle mechanism. This closes
     the oracle-ablation avenue specifically; the underlying physics-DR
     question stays open for Milav's direction, not a 4th autonomous
     angle.
   - Cap: **exactly 2 additional seeds tonight, no more**, regardless of
     which way the first one goes. If the read is genuinely ambiguous
     (can't get a 2-of-3 majority either way, or a run crashes and can't
     be cleanly redone within this budget) - report that honestly as
     inconclusive, don't add a tiebreaker seed to force a decision.

## What's safe to do autonomously tonight

- The seed check and its pre-committed follow-through (Stage B only if
  2-of-3 converge) as scoped above.
- Routine git hygiene (commit completed results, keep RESEARCH-GOAL.md's
  snapshot section current) - already standing practice.
- The one-line `--seed` threading fix to `diag_quadcopter_hover_worldmodel.py`
  needed to run seed 1/2 at all - smoke-test it first (confirm seed=0
  behavior is unchanged) before trusting any seed-1/2 result built on it.

## Hard stops - do NOT do these without Milav explicitly present

- Spend any money (hardware purchases - standing rule, restated for
  emphasis).
- Design and launch anything NOT scoped above - a different physics-DR
  range, a different observation-augmentation mechanism, a dense-reward
  variant, a 4th seed, anything not in the decision rule above. Flag it
  and wait.
- Any destructive git operation (force-push, hard reset, branch
  deletion) or `--no-verify`/hook-skipping.
- Anything outside the `rl-sim` repo.

## If something crashes overnight

Standard recovery: `EvalCallback`'s `best_model.zip` and the trainer's
own `final_model.zip` both survive a killed process or a full reboot -
resume via `--continue-from` pointed at whichever exists. If recovery
itself fails twice in a row on the same run, stop and leave a clear note
rather than looping on it indefinitely. If a full crash happens on seed
1 or 2 before it reaches 2M, one clean retry from scratch (not from a
partial checkpoint - these runs are short, ~25-55 min total) is fine;
past that, count it as an inconclusive read for that seed rather than
retrying indefinitely.
