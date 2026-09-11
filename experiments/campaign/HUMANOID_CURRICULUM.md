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
- **1b. Smooth/natural gait** (not just non-falling): **NOT YET VERIFIED.**
  - LeRobot has a known open issue: `joint_deviation_arms` reward term (-3.48) dominates over
    `joint_deviation_hip` (-1.96) at equal weight -- likely because natural walking needs
    arm counter-swing for balance, and the current penalty fights that rather than shaping it.
    Four prior interventions (damping, action_rate weight x2, mass-DR bugfix) did not resolve it,
    because none touched this term directly. Next real fix is probably scene-specific (e.g. only
    penalize lateral/twist arm deviation, not fore-aft swing) -- needs careful joint-axis
    investigation before changing, not a guess.
  - AiNex: never quality-checked for smoothness specifically, only survival. Unknown status.
  - Current action: longer training runs (3000+ iters, up from the 1200 used in the DR sweeps)
    at each robot's best-known DR range, to see how far the *existing* reward design converges
    before deciding whether a redesign is actually needed.

## Stage 2 — Running (higher-velocity locomotion)
Not started. Current velocity commands are walking-pace only
(LeRobot lin_vel_x 0-0.5 m/s, AiNex 0-0.3 m/s). Blocked on Stage 1b: don't widen velocity
commands until the base gait is smooth, or we'll just be teaching a smooth walk to become a
janky run.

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

## Session log
- 2026-09-11 22:4x: Stage 1a confirmed complete both robots (existing DR sweep data).
  Launched 3000-iter extended runs on AiNex (best DR range 0.5-2.0) and LeRobot (0.7-1.5,
  matching validated baseline) to probe Stage 1b convergence ceiling before any reward redesign.
