# Overnight goal (drafted 2026-08-03, ~00:15 IST)

Short, operational charter for autonomous work while Milav is away -
distinct from `RESEARCH-GOAL.md`, which is the full research log and
remains the source of truth for project state (see its "Current status
snapshot" section for the up-to-date picture). This file is scoped to
tonight's session only; it's fine for it to go stale by morning.

## What's running right now

`HandManipulateBlock-v1`, SAC + HER (`rlsim/train_gym_env.py --use-her`),
2M-step budget, matching the original failed vanilla-PPO run's budget for
a direct comparison. Launched under `setsid`+`nohup`+detached stdin
(survives a lost session/terminal, not a machine reboot/power cut). Log:
`runs/sac_handblock_her_run1.log`. A Monitor is armed on completion/
failure signals only (not routine eval lines, to avoid flooding
notifications).

## Standing objective (see RESEARCH-GOAL.md for full context)

Two active threads:
1. **Quadcopter physics-DR combination** - paused, not running tonight.
   Six variants tried without resolving whether physics DR combines with
   the world-model belief fix. The next step (an oracle-augmented
   baseline trained under latency alone first) is a new experimental
   design - do NOT design and launch this autonomously overnight; it's
   flagged for Milav's direction, same as it was before this file existed.
2. **HandManipulateBlock + HER** - running now (see above). This one WAS
   explicitly scoped and launched with a nod already - safe to see
   through to its conclusion autonomously.

## What's safe to do autonomously tonight

- Watch the HandManipulateBlock run to completion, check the result
  honestly against the raw eval data and `success_rate` (not just mean
  reward - this project's standing discipline), write it up in
  RESEARCH-GOAL.md, commit.
- If it shows real, non-flat progress (success_rate genuinely above 0,
  not just reward drifting off the -100 floor), a SINGLE `--continue-from`
  extension (same budget increment as the original run, e.g. +2M) is
  fine - checking honestly again before deciding whether a second
  extension is warranted. Cap: no more than 2 autonomous extensions
  total without a check-in, matching this project's own established
  "continuations pay off for 1-2 increments then regress" pattern and
  the stopping-rule discipline already used for SO-101 and the
  quadcopter physics-DR chase.
- If it flatlines the same way the PPO run did (0.0 success rate
  throughout), report that honestly as a real result - HER genuinely not
  fixing it (rather than a bug) is itself informative - and STOP, don't
  reach for a third variant (dense-reward env swap, different
  hyperparameters) without asking, same discipline as the quadcopter
  pause.
- Routine git hygiene (commit completed results, keep RESEARCH-GOAL.md's
  snapshot section current) - already standing practice, not special to
  tonight.

## Hard stops - do NOT do these without Milav explicitly present

- Spend any money (hardware purchases - already an existing, standing
  rule for this project, restated here for emphasis).
- Design and launch a genuinely NEW experiment (the oracle-baseline-first
  quadcopter idea, a dense-reward HandManipulateBlock variant, anything
  not already scoped in this file or RESEARCH-GOAL.md's snapshot) -
  flag it and wait, don't invent and run it.
- Any destructive git operation (force-push, hard reset, branch
  deletion) or `--no-verify`/hook-skipping.
- Anything outside the `rl-sim` repo - the machine has other unrelated
  tmux sessions/projects; don't touch them.

## If something crashes overnight

Standard recovery: `EvalCallback`'s `best_model.zip` and the trainer's
own `final_model.zip` both survive a killed process or even a full
reboot (as already happened once this session) - resume via
`--continue-from` pointed at whichever exists, same as every recovery in
this project so far. If recovery itself fails twice in a row on the same
run, stop and leave a clear note rather than looping on it indefinitely.
