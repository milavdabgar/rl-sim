# AiNex & LeRobot Humanoid — long-horizon skill curriculum

Living plan, updated as we go. Goal: both robots progress through the same
four stages, in order — each stage is a real prerequisite for the next, not
just a checklist item. GPU work should always be advancing the current
open stage for at least one robot; don't leave the RTX 5080 idle without a
next stage-appropriate experiment queued.

## Stage 1 — Stable, smooth walking
- **1a. Doesn't fall** (survival under mass-DR): **DONE, both robots.**
  - AiNex: 98.4-99.5% survival across [0.9,1.1] to [0.5,2.0] mass-DR (results_ainex_dr.tsv)
  - LeRobot: 100% survival across the same range, on stable RAM (results_lerobot_dr.tsv, 2026-09-11 run)
- **1b. Smooth/natural gait** (not just non-falling): **CONFIRMED BAD for LeRobot, GOOD for AiNex** (C000-C005 results, 2026-09-12 00:45-03:38).
  - AiNex: `action_rate_l2` -0.03 to -0.04 across 3 independent runs (2 seeds x wide DR, 1 x narrow DR).
    Small, consistent, reward positive (+26 to +28). Gait is genuinely smooth, not just non-falling.
    **Stage 1b considered done for AiNex.**
  - LeRobot: `action_rate_l2` -1.30 to -1.35 across the same 3-run design -- **~35x worse than AiNex**,
    and just as consistent, meaning this is a stable reward-design problem, not undertraining or
    seed variance. More iterations will not fix this on their own (already tried 3000 iters, no
    improvement in kind vs the earlier 1200-iter runs). Confirms the arm-swing-penalty hypothesis
    is worth testing directly rather than guessing at a specific redesign.
  - **C006 (running) -> C011/C012 (queued)**: C006 zeroes `joint_deviation_arms` entirely as a
    pure diagnostic. C011/C012 bracket -0.05 and -0.1 between that extreme and the original -0.2,
    so once C006 confirms/denies the hypothesis, there's already a next-point-in-the-search
    result coming rather than needing a fresh decision. **Still need to actually look at all
    three results once they land** -- if C006 doesn't move action_rate_l2 much, the cause is
    elsewhere and C011/C012 become moot; note that explicitly next review rather than silently
    let them run as if the hypothesis were already confirmed.

## Stage 2 — Running (higher-velocity locomotion)
**AiNex started** (unblocked once Stage 1b confirmed done for it). LeRobot stays on Stage 1b
until its gait is actually smooth -- widening its velocity range now would compound the
existing jitter, not build on a solid base.

AiNex pace results (3000 iters unless noted, DR 0.5-2.0 except C018/C010 narrow-DR):
| pace | iters | reward | fall rate | action_rate_l2 |
|---|---|---|---|---|
| 0.3 m/s (C000 baseline) | 3000 | 26.6 | 0.17% | -0.041 |
| 0.6 m/s (C015-C018) | 3000 | 16.6-25.0 | 0.1-0.7% | -0.05 to -0.09 |
| 0.9 m/s (C019/C020) | 3000 | 7.5-8.7 | 0.5-1.3% | -0.13 to -0.15 |
| 0.9 m/s (C021) | 5000 | 13.77 | 1.36% | -0.122 |

**0.6 m/s is a confirmed, solid Stage 2 pace** -- modest quality cost, still far smoother than
LeRobot's worst case.

**0.9 m/s verdict: inconsistent, not a clean "needs more training" story -- backing off rather
than chasing it further.** C021 (seed 0) nearly doubled reward going 3000->5000 iters
(7.50->13.77); C022 (seed 1) barely moved (8.66->9.02). Two seeds, two different outcomes from
the same extra training budget means 0.9 m/s training is landing in different quality basins
depending on initialization -- not a stable regime yet. Extrapolating to an even longer run
(e.g. 8000 iters) would be betting on seed 0's trend while ignoring seed 1's, which is exactly
the kind of guess-past-the-evidence this plan is meant to avoid. **Decision: step back to an
intermediate 0.75 m/s probe** (standard 3000 iters, 2-3 seeds) for a more gradual Stage 2
progression, rather than keep investing GPU time in an unstable point.

## Stage 3 — Manipulation (pick and place)
Not started. Needs: object spawning in the scene, a grasp/contact reward, and either a
stand-and-reach task or a walk-then-reach task. Both robots have gripper joints already
(confirmed in ainex_register.py / lerobot's SO-101-derived arms), so hardware capability
isn't the blocker -- task design is. Bhavin's SO-101 reach work (Isaac-Reach-SO101-v0) is the
closest existing building block and should be adapted rather than started from scratch.

## Stage 4 — Dynamic whole-body skills (jump, bend/squat)
Not started. Needs new termination criteria (current base_contact termination will fire
during an intentional crouch) and reward shaping for vertical CoM motion. Furthest out --
don't start design work here until Stage 2 is solid.

## How this runs unattended
`curriculum.sh` is now cron-driven, same proven shape as the original `campaign.sh`:
single-flight (flock), skips its tick if a manually-launched Isaac Lab run is already
using the GPU, auto-commits progress, and picks up the next undone row in
`curriculum_queue.tsv` every 15 minutes and on every reboot (`@reboot sleep 120 && ...`).
**To add work, append a row to `curriculum_queue.tsv` -- don't wait to be asked "what
next."** Results land in `results_curriculum.tsv`; completed ids are tracked in
`state/curriculum_done.txt` so a power cut mid-run just re-runs that one experiment,
nothing is lost or duplicated.

Currently queued (C000-C005): two more seeds each of the Stage 1b smoothness push for
AiNex and LeRobot (seed 0 of each already covered by the earlier manual
`stage1b_smoothness_push.sh` run), then a narrow-DR probe for each robot to separate
"is it smooth" from "is it DR-robust." Once these land, the next queue additions should
be: (1) a decision on the LeRobot arm-swing reward redesign based on what the extra
seeds show, (2) if Stage 1b looks converged, the first real Stage 2 experiment (a modest
velocity-command widening, not yet full running pace).

## Session log
- 2026-09-11 22:4x: Stage 1a confirmed complete both robots (existing DR sweep data).
  Launched 3000-iter extended runs on AiNex (best DR range 0.5-2.0) and LeRobot (0.7-1.5,
  matching validated baseline) to probe Stage 1b convergence ceiling before any reward redesign.
- 2026-09-11 23:5x: Built curriculum.sh/curriculum_run_one.sh/curriculum_queue.tsv as a
  cron-driven, resumable orchestrator (survives reboots/power cuts, GPU-contention-safe
  against manual runs). Queued C000-C005 (more seeds + a narrow-DR probe for both robots).
- 2026-09-12 00:45-03:38: C000-C005 ran unattended end to end (queue correctly held off
  4 cron ticks while the manual run was still active, then ran all 6 back to back, all rc=0).
  Results confirm AiNex Stage 1b done, LeRobot Stage 1b blocked on the arm-swing penalty
  (see Stage 1 section above). Extended curriculum_run_one.sh/curriculum.sh/queue.tsv with
  a generic extra-Hydra-override column (9th field) so reward-weight ablations don't need
  one-off scripts going forward. Queued C006 (arm-penalty-zeroed ablation).
- 2026-09-12 05:3x: First C006-only batch was too short (~90 min) to actually be "long
  horizon" -- caught on direct question, not caught proactively. Expanded to C006-C014
  (~4.5h): AiNex Stage2 at 0.6 m/s (3 seeds + narrow-DR isolation) and 0.9 m/s (2 seeds)
  explored in parallel; LeRobot arm-penalty bracketed at -0.05/-0.1 between C006's 0.0 and
  the original -0.2. Next required action once these land: actually review C006/C011/C012
  together before queuing LeRobot's next step -- do not let C011/C012 run on the assumption
  the hypothesis is already confirmed.
