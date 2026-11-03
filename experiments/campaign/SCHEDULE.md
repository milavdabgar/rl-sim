# Rolling GPU schedule (RTX 5080)

**Rule (2026-10-17):** the GPU must never idle. From 7 to 17 Oct, 106 of 239 h had no run going, because the queue ran dry while waiting on a session.

- Keep **≥ 5 days** of planned work in `curriculum_queue.tsv` + `backlog_queue.tsv` at all times.
- Extend the plan at every check-in.


**Revision 2026-10-22 (generalist stopped walking):** the robot-side runtime's sim2sim check showed C339 does not walk.
Re-measured in Isaac at a 0.4 m/s command: C312 0.48, C322 0.30, C325 0.21, C330/C335/C339/C342 ~0 m/s. The stage-3 DR
jump (C330: 40 ms = a full control step, push 0.75) made standing still the optimum, and every WARM pick since won on
falls alone (they were only ever filmed and scored at vx=0). Fixes: auto_eval measures walk_speed at vx=0.4 for
CrouchReach runs; WARM scores walk_speed < 0.2 as 1.0; generalist rows C345-C364 moved to stage 2 (delay 6, effort 0.7,
push 0.5) with track_lin_vel_xy_exp 2.0 -> 3.0, warm-started from the walkers C325/C322 (smoke-tested).

## How it works

| Piece | Role |
|---|---|
| `curriculum_queue.tsv` | Rows run in order (cron */15 + @reboot; resumes from the newest checkpoint after a power cut). |
| `backlog_queue.tsv` | The pre-planned rest of the week. When the queue has no pending row, `curriculum.sh` → `refill_queue.py` moves the next backlog row in. |
| AUTO-FILL | If the backlog is empty too, `refill_queue.py` appends "keep training the best of the last 15 runs". This is a safety net, not a plan. |
| `queue_watch.sh` (cron hourly :07) | Logs hours left to `state/queue_watch.log`. Below 48 h, it pastes a reminder into the `rl-sim` tmux session (at most every 12 h). |
| `WARM=Cxxx` / `WARM=Ca\|Cb` | Warm start from that run's final policy, resolved when the row starts. With several runs listed, it picks the one with the lowest fall rate, so rows can be queued days before their sources finish. |
| `python3 refill_queue.py --hours` | Total / queue / backlog hours left. |

Throughput estimates at 4096 envs:
- Touch tasks: about 1.9 s per iteration (12000 iterations ≈ 6.3 h).
- Everything else: about 1.08 s per iteration (≈ 3.6 h).

## Week of 17–23 Oct (projected 17 Oct 14:20; ends about Fri 23 22:00)

**Tracks**
- **A — sim-to-real:** DR stages 1→3 for the generalist (C312 line) and the push specialist (C308 line), then long polishes as ONNX export candidates.
- **B — pick-and-place:**
  - Gentle touch (Touch3).
  - Walk to table + touch: near, then far.
  - The same with DR.

| Start | Run | Task | Envs | h | Source | Purpose |
|---|---|---|---|---|---|---|
| Sat 17 14:46 | C320 | Touch3 | 4096 | 6.3 | queue | gentle touch from C312 |
| Sat 17 21:06 | C322 | CrouchReachPushDR | 4096 | 3.6 | queue | A: generalist DR stage 1 (C312) |
| Sun 18 00:42 | C323 | TouchWalk | 4096 | 6.3 | queue | B: walk-to (near), best of C320/C321 |
| Sun 18 07:02 | C324 | TouchWalk | 4096 | 6.3 | queue | B: same, 30 N force limit (done: 695 N presses, deep squat; dropped, C326 now from C323) |
| Sun 18 13:22 | C325 | CrouchReachPushDR | 4096 | 3.6 | queue | A: generalist DR stage 2 |
| Sun 18 16:58 | C326 | TouchWalk | 4096 | 6.3 | queue | B: walk-to (far) |
| Sun 18 23:18 | C327 | PushDR | 4096 | 3.6 | queue | A: push specialist DR stage 1 (C308) |
| Mon 19 02:54 | C328 | TouchWalk | 4096 | 6.3 | queue | B: far, seed 2 |
| Mon 19 09:14 | C329 | PushDR | 4096 | 3.6 | backlog | A: push DR stage 2 |
| Mon 19 12:50 | C330 | CrouchReachPushDR | 4096 | 3.6 | backlog | A: generalist DR stage 3 (40 ms, 35 % weaker, 0.75 m/s kicks) |
| Mon 19 16:26 | C331 | TouchWalkDR | 4096 | 6.3 | backlog | B: walk-to far + DR stage 1 |
| Mon 19 22:46 | C332 | PushDR | 4096 | 3.6 | backlog | A: push DR stage 3 |
| Tue 20 02:22 | C333 | CrouchReachPushDR | 4096 | 3.6 | backlog | A: stage 3 seed 2 |
| Tue 20 05:58 | C334 | TouchWalkDR | 4096 | 6.3 | backlog | B: gentle DR ramp (10 ms, 10 %) from C328 — C331 at 20 ms/20 % never learned (det falls 56 % vs C328's 38 % untrained) |
| Tue 20 12:18 | C335 | CrouchReachPushDR | 4096 | 6.0 | backlog | A: generalist long polish → **export candidate** |
| Tue 20 18:18 | C336 | TouchWalkDR | 4096 | 6.3 | backlog | B: DR stage 1 after the ramp (from C334/C331) |
| Wed 21 00:38 | C337 | PushDR | 4096 | 6.0 | backlog | A: push long polish at stage 2 from C329 → **export candidate** (stage 3 C332 was worse than C329 even at stage 3: 43 % vs 37 % falls) |
| Wed 21 06:38 | C338 | TouchWalkDR | 4096 | 6.3 | backlog | B: DR stage 2 seed 2 |
| Wed 21 12:58 | C339 | CrouchReachPushDR | 8192 | 7.2 | backlog | A: 8192-env batch test |
| Wed 21 20:10 | C340 | TouchWalkDR | 8192 | 12.7 | backlog | B: 8192 envs |
| Thu 22 08:50 | C341 | PushDR | 8192 | 7.2 | backlog | A: 8192 envs |
| Thu 22 16:02 | C342 | CrouchReachPushDR | 4096 | 3.6 | backlog | A: further seed |
| Thu 22 19:38 | C343 | TouchWalkDR | 4096 | 6.3 | backlog | B: further seed |
| Fri 23 01:58 | C344 | PushDR | 4096 | 3.6 | backlog | A: further seed |
| Fri 23 05:34 | C345 | CrouchReachPushDR | 4096 | 6.0 | backlog | A: final generalist polish |
| Fri 23 11:34 | C346 | TouchWalkDR | 4096 | 10.6 | backlog | B: walk-to + touch polish |
| Sat 24 ~00:00 | C347 | TouchWalkDR | 4096 | 6.3 | backlog | B: DR stage 3 (40 ms, 35 % weaker) |
| Sat 24 ~06:20 | C348 | PushDR | 4096 | 3.6 | backlog | A: push stage 2, another seed |
| Sat 24 ~09:55 | C349 | CrouchReachPushDR | 4096 | 3.6 | backlog | A: generalist stage 3, another seed |
| Sat 24 ~13:30 | C350 | TouchWalkDR | 4096 | 10.6 | backlog | B: DR stage 3 long polish → **export candidate** |
| Sun 25 ~00:10 | C351 | PushDR | 4096 | 6.0 | backlog | A: push stage 2 long polish → **export candidate** |
| Sun 25 ~06:10 | C352 | CrouchReachPushDR | 4096 | 6.0 | backlog | A: generalist stage 3 long polish → **export candidate** |
| Sun 25 ~12:10 | C353 | TouchWalkDR | 4096 | 6.3 | backlog | B: DR stage 3, another seed |
| Sun 25 ~18:30 | C354 | TouchWalkDR | 4096 | 6.3 | backlog | B: DR stage 1, another seed (ramp line works: C334 26 % falls vs C331 56 %) |
| Mon 26 ~00:50 | C355 | CrouchReachPushDR | 4096 | 3.6 | backlog | A: generalist further polish |
| Mon 26 ~04:30 | C356 | TouchWalkDR | 4096 | 6.3 | backlog | B: ramp step 3, another seed |
| Mon 26 ~10:50 | C357 | PushDR | 4096 | 3.6 | backlog | A: push stage 2, another seed |
| Mon 26 ~14:25 | C358 | CrouchReachPushDR | 4096 | 3.6 | backlog | A: generalist stage 3, another seed |
| Mon 26 ~18:00 | C359 | TouchWalkDR | 4096 | 6.3 | backlog | B: ramp step 4, another seed |
| Tue 27 ~00:20 | C360 | TouchWalkDR | 4096 | 6.3 | backlog | B: ramp step 3, another seed |
| Tue 27 ~06:40 | C361 | PushDR | 4096 | 3.6 | backlog | A: push stage 2, another seed |
| Tue 27 ~10:20 | C362 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 3, next seed from best of C358/C355/C339 (added 10-22) |
| Tue 27 ~15:20 | C363 | TouchWalkDR | 4096 | 6.3 | backlog | Touch ramp step 3, next seed from best of C360/C359/C356/C338 (added 10-22) |
| Tue 27 ~21:40 | C364 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C362/C358/C325 (added 10-22) |
| Wed 28 ~02:40 | C365 | PushDR | 8192 | 5.0 | backlog | Push stage 2, next seed from best of C344/C341/C329 (added 10-22) |
| Wed 28 ~07:40 | C366 | TouchWalkDR | 4096 | 3.9 | backlog | Touch at 15 ms / 15% weaker, next seed from C346/C338 (added 10-22) |
| Wed 28 ~11:35 | C367 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C364/C362/C345 (added 10-23) |
| Wed 28 ~16:35 | C368 | PushDR | 8192 | 5.0 | backlog | Push stage 2, next seed from best of C365/C344/C329 (added 10-23) |
| Wed 28 ~21:35 | C369 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C367/C364/C345 (added 10-23) |
| Thu 29 ~02:35 | C370 | TouchWalkDR | 4096 | 3.9 | backlog | Touch at 20 ms / 20% weaker, next seed from the C347 chain (added 10-23) |
| Thu 29 ~06:30 | C371 | PushDR | 8192 | 5.0 | backlog | Push stage 2, next seed from best of C368/C365/C344 (added 10-24) |
| Thu 29 ~11:30 | C372 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C369/C367/C345 (added 10-24) |
| Thu 29 ~16:30 | C373 | TouchWalkDR | 4096 | 3.9 | backlog | Touch at 20 ms / 20% weaker, next seed from the C347 chain (added 10-24) |
| Thu 29 ~20:30 | C374 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C372/C369/C345 (added 10-24) |
| Fri 30 ~01:30 | C375 | PushDR | 8192 | 5.0 | backlog | Push stage 2, next seed from best of C371/C368/C344 (added 10-24) |
| Fri 30 ~06:30 | C376 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C374/C372/C345 (added 10-25) |
| Fri 30 ~11:30 | C377 | TouchWalkDR | 4096 | 3.9 | backlog | Touch at 20 ms / 20% weaker, next seed from the C347 chain (added 10-25) |
| Fri 30 ~15:30 | C378 | PushDR | 8192 | 5.0 | backlog | Push stage 2, next seed from best of C375/C371/C344 (added 10-25) |
| Fri 30 ~20:30 | C379 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C376/C374/C345 (added 10-25) |
| Sat 31 ~01:30 | C380 | TouchWalkDR | 4096 | 3.9 | backlog | Touch at 20 ms / 20% weaker, next seed from the C350 chain (added 10-26) |
| Sat 31 ~05:30 | C381 | PushDR | 8192 | 5.0 | backlog | Push stage 2, next seed from best of C378/C375/C344/C329 (added 10-26) |
| Sat 31 ~10:30 | C382 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C379/C376/C355 (added 10-26) |
| Sat 31 ~15:30 | C383 | TouchWalkDR | 4096 | 3.9 | backlog | Touch at 20 ms / 20% weaker, next seed from the C350 chain (added 10-26) |
| Sat 31 ~19:30 | C384 | PushDR | 8192 | 5.0 | backlog | Push stage 2, next seed from best of C381/C378/C344/C329 (added 10-27) |
| Sun 01 ~00:30 | C385 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C382/C379/C355 (added 10-27) |
| Sun 01 ~05:30 | C386 | PushDR | 8192 | 5.0 | backlog | Push stage 2, next seed from best of C384/C381/C361/C344 (added 10-27) |
| Sun 01 ~10:30 | C387 | TouchWalkDR | 4096 | 3.9 | backlog | Touch at 20 ms / 20% weaker, next seed from the C363/C350 chain (added 10-27) |
| Sun 01 ~14:30 | C388 | CrouchReachPushDR | 8192 | 5.0 | backlog | Generalist stage 2 + tracking 3.0, next seed from best walker of C385/C382/C355 (added 10-27) |


**Revision 20 Oct (walk to table + touch with DR):**
- Training straight at 20 ms latency / 20 % weaker motors failed twice: C331 and C336 ended at 56 % and 50 % noise-free falls.
- The 10 ms / 10 % run C334 does better at the 20 ms test (26 %).
- So every TouchWalkDR row from C338 on now ramps in small steps from C334: 15 ms / 15 % → 20 ms / 20 % → 25 ms / 25 %, with default friction.
- The task column below is unchanged; the backlog file has the per-row levels.

## Non-GPU work this week (inserted at the top of the backlog as each becomes ready)

1. **Gripper:**
   - Add a 1-DOF gripper to the Desi USD/MJCF.
   - Build a grasp-and-lift env and smoke-test it.
   - Then add grasp rows ahead of the remaining backlog (stage 2 of pick-and-place).
2. **Policy export:** ONNX export + latency check of the C312 / C308 policies now, and of the DR polishes (C335, C337) when they finish.
3. **8192 envs:** throughput check (C339–C341). Measured on C339: 1.49 s/iter at 8192 vs 1.08 at 4096, so 1.45x the samples per hour; Decided 21 Oct: C339 (8192 envs, 12000 iterations, about 5 h) fell 1.9 % (noise-free) vs C335 (4096 envs, 20000 iterations, about 6 h) at 2.7 %. **All remaining backlog rows now use 8192 envs** (except walk-to-table + touch, back at 4096 after C340 at 8192 stopped touching: 0 of 4 targets, touch reward 0 from the start, although C338's policy still touches 85 % of the time in an 8192-env eval), and the 20000-iteration polishes are cut to 14000. The plan is now about 152 h, so the per-row start times in the table are later than shown. If samples per hour are clearly better, switch the remaining backlog rows.
4. **Drone RL sim:** CPU only (Mac mini, `gym_pybullet_drones` not installed yet), so it never competes with the 5080.

## Review cadence

- **At each check-in:**
  - Look at finished runs (auto_eval video + metrics).
  - Cut rows that a result made pointless.
  - Re-order the backlog.
  - Append rows so the plan always reaches about 7 days out.
- **Each weekend:** write next week's table here.

**2026-10-22 15:00, C343 result.** The walk-to-table + touch run at 20 ms latency and 20% weaker motors, started from C338, stopped touching. It got 0/4 targets and stood 54 cm from the box; the contact sheet confirms it never walks. It joins C331, C336 and C340 as runs that lost touching. C343 is removed from every TouchWalk WARM list, and C338 (4/4 touches, 22.8% falls) is now the fallback in every list. The WARM gate already scores a non-touching run as 1.0.

**2026-10-23 02:00, C345 result.** The first stage-2 all-skills run with tracking weight 3.0 (from C325) walks again: 0.26 m/s in Isaac at a 0.4 command, 0.36 m/s in MuJoCo, 5.4% det falls, crouch + reach intact. C349's WARM list is now C345|C322 rather than C345|C325, so the chain continues from the stage-2 policy instead of falling back to C325 on a 0.4-point fall-rate difference.

**2026-10-23 08:10, C346 result and two fixes.** C346 (15 ms / 15%, from C338) also stopped touching: 0/4 targets, standing 69 cm from the box.
- Cause: every warm start from C338's final checkpoint (C340, C343, C346, and C347 twice) collapses within the first 3 iterations: falls jump, the action-rate penalty hits -100 to -1500 (C338 at -1.0), and the touch reward never appears. C338 itself, warm-started from C334, did not. C338 ended with its adaptive learning rate at the 1e-5 floor (constant KL overshoot), and its raw actions average |a| = 17 (targets far past the joint limits).
- Ruled out: inherited action std. C338's std is 5-10 per joint, but capping it at 1.0 (WARM_MAX_STD, kept in warm_start_ckpt.py but no longer used) collapsed the same way.
- Fix 1: the touch chain restarts from C334 (4/4 touches, 25.8% det falls). C338 is replaced by C334 in every TouchWalk WARM list. C347 restarted at 08:12 from C334 and learns to touch normally (touch reward 0.97 by iteration 59, action-rate penalty -0.8).
- Fix 2: C347 had first warm-started from C346 because it started before cron's auto_eval scored C346, so the fallback to training falls was used. curriculum_run_one.sh now runs auto_eval and waits until every finished candidate has a row.

**2026-10-23 15:05, C347 result.** The first 20 ms / 20% touch run that kept touching. It started from C334 after warm starts from C338 kept collapsing, and gets 4/4 targets, contact 0.87, but 46.8% det falls (C338: 22.8% at 15 ms). C350, the 20 ms long polish, now warm-starts from C347 directly; its list would have picked C334 on falls and redone C347. Watch C350's first ~60 iterations for the C338-style collapse (action-rate penalty in the hundreds).

**2026-10-23 20:00, C348 result.** Push stage 2 from C344: walks (contact sheet OK) but 1.6% det falls (C344 0.8%) and only 0.24 m/s at a 0.4 command. Speed along the push chain keeps dropping (C329 0.36, C344 0.34, C348 0.24), so the WARM gate now also scores a vx=0.4 run below 0.25 m/s as 1.0. C344 remains the push policy of record.

**2026-10-24 01:00, C349 result.** Generalist stage 2 from C345: crouch + reach still fine, but it slowed to 0.18 m/s at a 0.4 command with 7.2% det falls (C345: 0.26 m/s, 5.4%). The WARM gate scores it 1.0, so C352 will start from C345. C350 (touch 20 ms polish from C347) warm-started cleanly: touch reward 1.48 and action-rate penalty -1.0 at iteration 900, so no C338-style collapse.

**2026-10-24 08:00, C350 result.** The 20 ms touch polish from C347 touches 4/4 (contact 0.87) and is much gentler (max force 48 N vs 232), but det falls barely improved: 44.6% vs 46.8%. C334 (a 10 ms run) is removed from all TouchWalk WARM lists, since it always wins on falls against 20 ms runs and would restart the chain. C347 is now the fallback.

**2026-10-24 14:05, C351 result + queue fixes.**
- C351 (push from C344) slowed to 0.15 m/s at a 0.4 command (1.6% det falls) and is gated out.
- Every push run from C344 slows down (C348 0.24, C351 0.15), so the remaining push rows (C357, C361, C365, C368, C371) now carry env.rewards.track_lin_vel_xy_exp.weight=3.0, the fix that made C345 walk again. This reward key exists in every velocity env, and the override was already used by C345/C349 on the generalist.
- C352 had picked C325 (stage 1, 5.0% det falls) over C345 (stage 2, 5.4%). It was restarted at 14:02 from C345, and C325/C349 are removed from all generalist WARM lists.

**2026-10-24 20:15, C352 result.** Generalist from C345 (restarted after the C325 mis-pick): walks faster, 0.31 m/s at a 0.4 command (C345 0.26), with 6.1% det falls (C345 5.4%); crouch + reach intact. MuJoCo: 0/10, 2/10 (20 ms), 5/10 (30 ms), about the same as C345 (0/10, 1/10, 5/10). Both are kept as robot candidates. C353 (25 ms touch from C350) warm-started cleanly: touch reward 1.33 at iteration 131.

**2026-10-25 02:30, C353 result.** Touch at 25 ms / 25% weaker, from C350: still touches 4/4 (tip 3.2 cm, contact 0.88) in a deep crouch, but det falls rose to 49.9% (C350 44.6% at 20 ms) and peak force to 182 N (C350 48 N). Not an improvement, so C354 warm-started from C350 (WARM gate: lowest det falls). C350 stays the touch candidate at 20 ms.

**2026-10-25 09:00, C354 result.** Touch at 25 ms / 25% weaker, from C350: touches 4/4 with the arm fully stretched and det falls of 43.9%, the best yet at 25 ms (C353 49.9%, C350 44.6% at 20 ms). But it hits harder: peak force 367 N, and it moved the box in half of the episodes (C350: 48 N, no box moved). The -7.2 action-rate value at the end of training is one final-iteration blip; it was about -1.05 for the rest of the run. C355 (generalist) warm-started from C345. Later touch rows will pick C354 by falls; watch the force.

**2026-10-25 13:00, C355 crashed.** At iteration 9557 of 12000 a PhysX CUDA kernel hit the GPU launch timeout and the process was killed (rc=137; the same error hit C169 once). I removed C355 from state/curriculum_done.txt, so the dispatcher will resume it from model_9500 for the remaining iterations after C356 finishes. Part 1 of the log is saved outside the repo.

**2026-10-25 19:30, C356 result + WARM force gate.** Touch at 20 ms / 20% weaker, from C354: 4/4 touched with det falls of 35.7%, the lowest yet at 20 ms. But peak force kept climbing along the chain (C350 48 N, C354 367 N, C356 429 N) and the box visibly tips in the sheet. The falls-only WARM gate was choosing a policy that presses harder each round, which would endanger the arm and table on the robot. curriculum_run_one.sh now scores a touch run peaking above 300 N as 1.0, so the next touch rows start from C350 (44.6%, 48 N). C355 resumed from model_9500 at 19:11 as planned.

**2026-10-25 21:00, C355 result.** Generalist stage 2 + tracking x3, from C345, resumed after the 13:00 crash. rc=1 came from Isaac shutdown; model_11999 was saved. It is the fastest generalist yet: walk_speed 0.41 at a 0.4 command (C352 0.31, C345 0.26), with 5.7% det falls and hand_in_box 0.98. The sheet shows a clean upright gait. MuJoCo: 0/10 falls at 0.36 m/s; 1/10 at 20 ms / 0.8 / 0.5 m/s kicks; 4/10 at 30 ms / 0.7, the best all-skills result so far at the harsh setting. Exported as results/policies/desi_C355, now the lead all-skills robot candidate. C357 (push + tracking x3) warm-started from C344 cleanly.

**2026-10-26 00:05, C357 crashed (second GPU hang today).** Same failure as C355: kernel Xid 8 (GPU watchdog, channel 9) at 23:40 during PhysX. The training log went stale, and curriculum.sh's watchdog killed the run after 19 min, at iteration 8221 of 12000 (rc=137). Re-queued the same way: removed from curriculum_done.txt, so it resumes from model_8200 after C358. Only 2 Xid events in 30 days, both on 10-25, and the driver (595.99) is unchanged since September. If a third hang comes within a day, try fewer envs or check GPU clocks and thermals. GPU at 40 C idle.

**2026-10-26 00:10, C358 re-seeded.** C358 picked C345 (5.4% det falls) over C355 (5.7%), a noise-level gap, despite C355 walking 0.41 vs 0.26 m/s. Killed it 1 min in. C358 is now WARM=C355|C352, and every later generalist list has C345 replaced by C355 as the always-included anchor. On restart the dispatcher took C357 first (earlier in the queue); it resumed from model_8200 for the remaining 3800 iterations. C358 follows.

**2026-10-26 01:50, C357 result.** Push stage 2 + tracking x3, from C344, resumed after the crash. rc=1 came from Isaac shutdown; model_11999 was saved. It walks and turns cleanly under pushes, but at 0.29 m/s for a 0.4 command with 1.2% det falls it is a bit worse than its parent C344 (0.34 m/s, 0.8%). So tracking x3 did not help the push specialist the way it helped the generalist (C355). C361's WARM list lacked C344; it is now C357|C344|C329, so the push chain stays on C344. C358 started from C355 as intended.

**2026-10-26 06:50, C358 result + speed-aware WARM.** Generalist from C355: crouch + reach fine (the sheet shows the arm raised to the target, upright), 5.4% det falls, but slower at 0.345 m/s (C355 0.41). The WARM gate would have chained C358 on a 0.3-point fall gap, so walkers now score det_fall_rate + 0.5 x (0.4 - speed). Current scores: C355 0.057, C358 0.082, C352 0.107, C345 0.125. For push: C329 0.032, C344 0.039, C357 0.065, a near tie that now goes to C329 (0.36 m/s, 1.2%). Touch scores are unchanged. C359 (touch) started from C347, since C354/C356 fail the force gate.

**2026-10-26 13:30, C359 result.** Touch at 20 ms / 20% weaker, from C347 (resumed cleanly from model_4700 after the 09:11 reboot): touches 4/4 with the arm stretched out (164 N peak), but det falls rose to 56.7% (C347 46.8%). C360 started from C347 again, since C350 (44.6%, 48 N), the best gentle touch policy, was not in its list. C350 is now added to C363 and C366.

**2026-10-26 20:15, C360 result.** Touch at 20 ms, from C347: 4/4 in a deep crouch (tilt 19 deg), 112 N peak, 47.7% det falls. Close to C347 (46.8%) and C350 (44.6%) but no better; the 20 ms touch line has plateaued at 45-48% over C347-C360. C361 (push) started from C329 under the new speed-aware scoring.

**2026-10-27 01:30, C361 result.** Push stage 2 + tracking x3, from C329: the best push policy on the speed-aware score (0.019). It walks at 0.399 m/s for a 0.4 command (C344 0.34, C329 0.36) with 1.9% det falls; the sheet shows a clean, straight gait. MuJoCo: 0/10 at 0.45 m/s, 1/10 at 20 ms / 0.8 / 0.5 m/s kicks, 7/10 at 30 ms / 0.7 / 0.75 m/s (same as C329/C344). Exported as results/policies/desi_C361. C362 (generalist) started from C355.

**2026-10-27 06:30, C362 result.** Generalist from C355: walks 0.47 m/s at a 0.4 command (overshoots), crouch + reach fine (hand_in_box 1.0, upright in the sheet), but 6.5% det falls (C355 5.7%). Score 0.065 vs C355 0.057, so C355 stays the generalist anchor; no export. C363 (touch) started from C350, as intended after adding C350 to its list.

**2026-10-27 13:00, C363 result.** Touch at 20 ms / 20% weaker, from C350: 4/4 touched with the hand on top of the box (sheet), 221 N peak (under the 300 N gate; C350 48 N), and 42.1% det falls, the best under the force gate at 20 ms (C350 44.6%). A small step, but the plateau moved. Later touch rows (C366, C370, C373, ...) will pick it up by score. C364 (generalist) started from C355.

**2026-10-27 14:05, C364 crashed (third GPU hang).** Xid 8 again at 13:44, at iteration 2765; the watchdog killed it at 14:00 (rc=137). Re-queued to resume from model_2700 after C365. Pattern: all three hangs (C355, C357, C364) hit 8192-env runs (generalist or push); no 4096-env touch run has hung. But 8192-env runs ran for days before 10-25, and the driver (595.99, 10-08) and kernel (09-04) are unchanged. Thermals are fine (55 C, 163 W of 360 W, fan 33%). Cost so far is ~20 min of watchdog wait per hang, so I'm not cutting env count yet. If hangs become daily, try 6144 envs on those rows.

**2026-10-27 17:35, C365 crashed (fourth GPU hang) -> automatic resume.** Xid 8 at 17:09, at iteration 7544; the watchdog killed it at 17:25. That is two hangs 3.5 h apart, all four on 8192-env runs. The monitor is on the 5080 (DP-3, kwin_wayland), so the 7 s RC watchdog applies to the compute GPU; it may only be what detects the hang. curriculum.sh now leaves a run undone when its newest checkpoint is short of the budget and resumes it, up to 3 retries per ID (state/curriculum_retries.txt), so hangs no longer need a manual re-queue. The dispatcher was restarted at a run boundary to load this (C364 resumed from model_2700 again). C365 was re-queued by hand once and resumes from model_7500 after C364.

**2026-10-27 21:30, C364 result.** Generalist from C355, after resuming from the hang: deep crouch + reach shown in the sheet, hand_in_box 0.98, 0.39 m/s, 6.4% det falls, score 0.068 vs C355 0.057. C355 stays the anchor. C365 resumed from model_7500.

**2026-10-27 22:40, GPU-hang decision (delegated by Milav): keep 8192 envs, cut the detection delay.** Cost per hang is now automatic: watchdog delay + up to 100 iterations since the last checkpoint (~2.5 min) + restart (~1 min). At ~2 hangs a day, with the old 15 min threshold (19 min in practice, since cron runs every 5 min), that was about 45 min a day, ~3% of GPU time. Dropping to 6144 envs would cost every run ~25% of its samples per iteration, more than the hangs cost, with no evidence it stops them (8192 ran hang-free for weeks before 10-25). Driver, power and thermals show nothing (595.99 since 10-08, 163 of 360 W, 55 C) and need sudo to change. So: watchdog_stale_training.sh now kills after 5 min of silence (startup takes ~20 s, iterations log every ~1.5 s), bringing a hang to ~8-12 min total, under 1.5% a day. Revisit if hangs exceed ~4 a day or a run burns its 3 auto-resume retries.

**2026-10-27 23:30, C365 result.** Push at the harsh stage-2 DR (30 ms, 30% weaker, 0.75 m/s kicks), from C361, completed via resume: very stable (0.8% det falls; walks and turns in the sheet) but slowed to 0.28 m/s at a 0.4 command (C361 0.40). Score 0.070 vs C361 0.019, so C361 stays the push lead. C366 (touch at 15 ms) started from C363.

**2026-11-03 00:30, schedule extended with drone rows (humanoid backlog stays empty by the standing rule).** drone_queue.tsv: Q016-Q017 (Q015 recipe, seeds 3-4: the deployed 45-70 ms policy is a single seed so far) and Q018-Q019 (latency trained to 125 ms: a ready fallback for a rig measuring above 95 ms). ~10 min each after C390; the humanoid auto-fill resumes after them.

**2026-11-03 06:30, humanoid filler off (Milav).** No new humanoid runs, no turn/stand-still curriculum. C391 (auto-fill) finishes; after it `state/no_autofill` stops refill_queue.py's AUTO-FILL and silences queue_watch.sh, so the GPU idles unless a drone row is queued. Focus: physical drone and pendulum builds (planning/BUILD_PLAN_DRONE_PENDULUM.md). Delete state/no_autofill to restore the filler.
