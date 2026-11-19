# RTX 5080 plan, November 2026: all four SSIP projects

Asked 2026-11-05: keep the GPU busy with what each project needs before its hardware arrives. Every
candidate is judged on clips (frames or path plots), not only on numbers. This lifted the 2026-11-03
"no new humanoid runs" hold. The owner lifted it entirely on 2026-11-05 ("focus on all 4 in a balanced way, never keep
the GPU idle"; state/no_autofill renamed .lifted); `state/no_autofill` stays, so nothing is added
automatically.

Order: humanoid rows fill the GPU (about 4-5 h each). Drone runs are short (3-10 min) and go in
between. The testbed runs use mostly CPU.

## Round 2 (2026-11-05 night): balanced across the four projects

Root cause of the heading drift, measured on the eval rollouts: the raw yaw rate wobbles at 0.3 rad/s with the gait, the
drift is only 0.05-0.09 rad/s (= 50-80 deg in 15 s). The stock reward (raw rate, std 0.5) loses under 3% for such a
drift, so training has no reason to fix it, whatever the command range. New term `yaw_rate_avg_exp`: the rate averaged
over 1 s, std 0.1 rad/s, weight 2.

| Project | Running / queued | Gate |
|---|---|---|
| Amir (legs) | C397 legs-only + yaw term, warm C394 | drift < 20 deg, falls <= 1.2%, clip |
| Neel (upper body) | C398 whole robot + yaw term + 0-0.5 kg per hand, warm C378 | drift < 20 deg, falls < 2%, clip |
| Both | C396 whole robot + yaw term, warm C378 | drift < 20 deg, falls <= 0.8%, clip |
| Darshan (drone) | Q031/Q033 gentler moving-goal fine-tunes (0.2), Q032 from scratch | yaw < 5 deg, crashes no worse, fig8ff_4 better |
| Testbeds | CP005 cart-pole to 80 ms; pendulum fine-tune 3 from WM8M_tip (worst corner 0.45); SO-101 next: far-cube grip, camera bump test | CP003 at 60 ms 80%; pendulum mean > 0.62 and worst > 0.45 |

## Results of round 2 (review 2026-11-06)

- **Humanoid:** the averaged-yaw reward failed (C396 drift +119 deg; C397 legs stopped walking). Rows C399-C410 now
  train without it; next heading step is H2 (runtime heading hold, eval only). C398 (hand payload) running.
- **Drone (Q031-Q043):** Q031 (Q021 + 20% moving goals) is the best in Isaac (dr 4.5 vs 4.8 cm, yaw 0.8 vs 2.0 deg,
  fig8ff_4 15.2 vs 16.5 cm, 75 ms 0.0%) but MuJoCo worst corner 1/20 crashes (Q021 0/20): not adopted, Q021 stays.
  From-scratch moving-goal runs (Q032-Q043) are no better than the exported policies at their latency (Q036/Q037 at
  50 ms: 8-11% crashes at 75 ms; Q041 yaw 4.6 deg). Table: `results/quad5_Q0*_eval.txt`.
- **Cart-pole (CP005-CP007, act-hist 5, latency to 80-100 ms):** 58-76% randomized vs CP003's 100%; CP007 keeps 58% at
  80 ms where the others fall to 4-20%. CP003_rail stays; CP007 is the fallback if the rig's latency is over 60 ms.
- **Pendulum:** fine-tunes 3 and 4 done (`runs/sac_rotarypendulum_tipmass_physicsdr_179390*`, `_179394*`); tip-mass and
  latency evaluations queued.
- **SO-101:** 300-demo dataset recorded; ACT on 300 demos training.

## 1. Desi-Lite lower body (Amir) and upper body (Neel): one robot, shared policy

The open problem in simulation: no candidate holds its heading. C378 walks straight, but the policies
do not follow turn commands (mean yaw-rate error 1.0-1.3 rad/s), and pushes leave them turned
(HUMANOID_CURRICULUM.md, 2026-11-02).

- [x] **H1 C392**: C378 warm, turn commands narrowed from +-1.5 to +-0.5 rad/s (the real robot needs slow
      turns only), std 0.5 unchanged. **C393**: the same plus 20% standing envs (was 2%).
      Gate: |yaw drift| < 20 deg over 15 s standing and walking, forward speed > 0.3 m/s at a 0.4
      command, falls no worse than C378 (0.8%), and the standing and walking videos checked.
- [ ] **H2 heading hold on the robot side**: the runtime turns the yaw error from the IMU into a turn
      command, exactly as training's heading mode does. Test it in sim2sim on the best H1 candidate
      (eval only).
- [x] **H3 legs-only gantry policy** (C394: 1.2% falls, drift +55 deg) (Amir, Stage 2: the legs on the gantry before the upper body exists).
      Register a `Biped-8108` DR task (delay, effort 0.7-1.0, friction, as the humanoid DR tasks), base mass
      added from -1 to +4 kg for the ballast and electronics. Warm from C243. Video check.
- [ ] **H4 printed-actuator realism** (both): joint-position noise and an encoder offset per joint (AS5600,
      mounting), plus 1-2 deg backlash modelled as a dead band on the action, then a fine-tune of the H1
      winner. The bench rig (Stage 1) will measure the real values; these runs say how much margin the
      policy has.
- [ ] **H5 carry** (Neel): 0-0.5 kg added to each hand while standing and walking, the upper-body
      project's "reach, carry and balance". Needs a hand-mass event in bhl_register.

## 2. Drone (Darshan)

The hold policies are done (Q003 / Q021 / Q005 / Q027 by latency). Next: following a path, for demos
and for flights that go beyond holding a point.

- [x] Figure-8 test (`eval.py` fig8_P: 1.2 x 0.6 m, P s per lap, peak goal speed 5.3/P m/s). Hold policies
      trail the goal: median error 12-14 cm at 10 s laps, 20-22 cm at 6 s, 31-38 cm at 4 s
      (`results/quad5_fig8_paths.png`: they cut the corners and overshoot the turns).
- [x] Goal-velocity feedforward without retraining: the observation's velocity is now relative to the
      goal's (`env.goal_vel`, 0 when holding, so nothing changes for the existing policies: Q021 dr
      4.8 cm and Q027 worst 9.2 cm as before). Q021 on fig8ff_6: 19.6 -> 6.0 cm; Q027: 21.8 -> 7.9 cm.
- [x] **Q029 / Q030**: Q021 / Q027 fine-tuned with 50% of episodes flying random figure-8s and ellipses
      (3-12 s laps). Gate: as before (crash rates at 75 ms, worst, mocap2; yaw < 5 deg) plus fig8ff_4.
      - Q029 (on Q021): fig8ff_6 6.0 -> 5.1 cm, fig8ff_4 16.5 -> 14.7, dr 4.8 -> 4.1, but yaw 2.0 -> 3.9 deg
        (worst 6.7), 75 ms crashes 0.1 -> 0.5%, 100 ms 9.2 -> 13.5%. Fails the yaw gate.
      - Q030 (on Q027): fig8ff_4 28.6 -> 21.3 cm, fig8ff_6 7.9 -> 6.9, crashes as Q027, yaw 1.2 -> 5.5 deg. Fails.
      - Verdict: not adopted. Training on moving goals buys ~1 cm and costs heading; the feedforward alone
        does most of it (~3x less error at 6 s laps on every exported policy: Q003 22.2 -> 6.6, Q021 19.6 -> 6.0,
        Q005 23.4 -> 8.4, Q027 21.8 -> 7.9 cm). Next is the runtime change, not more training.
- [x] Runtime (`run_quad`): `goto x y z yaw [vx vy vz]` takes an optional goal velocity, `fig8 period [size]` flies a
      figure-8 around the current goal with the velocity fed forward, `stop` holds. `run_quad --sim --fig8 6` (full
      runtime against the MuJoCo plant, Q021): 3-6 cm error at 6 s laps. Unit tests 6/6. No new policy needed.
      First flights stay as FIRST_FLIGHT.md (hold + steps); fig8 comes after a clean hold, at 10 s laps first.

## 3. Testbeds: pendulum, cart-pole, SO-101

The pendulum and cart-pole are done in simulation (WM8M / WM8M_tip, CP003_rail); what remains needs the
rigs. The SO-101 is where the GPU helps.

- [ ] **S1 LeRobot pipeline rehearsal in sim** (in progress):
      - Scripted demonstrator `rlsim/so101_scripted_demo.py`: IK on the fingertip, the steepest reachable approach
        (straight down is out of reach past ~0.3 m), the fixed jaw beside the cube, a joint-space first move.
        Clips checked at each fix. 20/30 succeed; the failures are far cubes (x > 0.35 m) slipping during the carry.
      - Fixed the env's grasp check: it measured from the gripper body ~10 cm behind the fingertips, so a held
        cube never counted as grasped (and success requires a grasp). The reward is unchanged.
      - `rlsim/so101_record_sim_dataset.py`: LeRobot 0.6.1 dataset (`venv-lerobot`, Python 3.12), front + top
        cameras 320x240 at 25 fps, only successful episodes kept: 100 of 145 tried, in data/ (not in git).
      - ACT (`lerobot-train --policy.type=act`, 40k steps, batch 8): 23 min on the 5080. `rlsim/so101_act_rollout.py`
        on 50 unseen cube positions: **46/50 success, 48/50 grasped** (the demonstrator itself: 69%). Clip
        `results/videos/so101_act_sim.mp4` checked: reach, grip, carry, drop into the bin. The whole real-arm path
        (record -> train -> run the policy) now exists and works in sim; on the real arm only the data source changes.
      - Original plan: scripted pick-and-place demos in `so101_pickplace_env`
      (camera images + joint states) saved as a LeRobot dataset, ACT trained on the 5080, rollouts with
      video. Students then meet the real arm with a working pipeline and a sim baseline. Needs its own
      Python 3.12 venv with LeRobot (pip, no sudo).
- [x] **S3 how many demos** (2026-11-05): ACT, 40k steps each, on the first N recorded demos, 50 unseen cube positions:
      N=10: 21/50 (grasped 24), N=25: 38/50, N=50: 42/50, N=100: 46/50. Clip at N=10: when the cube is away from the
      few positions it saw, the arm replays a remembered motion, closes on air and waves over the bin. Advice for the
      real arm: record at least 50 demos, cube spread over the whole workspace, as LeRobot's guide says; 25 is the
      minimum for a first try. Each training run takes ~20 min on the 5080.
- [x] **S4 ACT vs Diffusion Policy** (same 100 demos, same 50 unseen cube positions): Diffusion (60k steps, batch 32,
      2 h 43 min) 42/50 success, 43/50 grasped; ACT (40k steps, 23 min) 46/50. Clips: both reach, grip, carry and drop
      into the bin; the first 5 diffusion episodes all succeed. For the lab: start with ACT (7x faster to train, at
      least as good here); diffusion is the second policy to try if ACT jitters on the real arm.
- [x] **S2 cheaper follower check**, first pass with the scripted demonstrator (30 episodes each; full STS3215: 20/30).
      Wrist and gripper at 0.44 N·m stall (STS3032 class): 0/30 if modelled slower too, 8/30 at the same speed
      (gripper alone 2/30, wrist flex alone 12/30); 0.25 N·m: 0/30. The sim's servo model (kp 998, damping 0.6 +
      2.7, friction 0.05) is tuned to the STS3215, so the numbers swing with values no datasheet gives. Verdict:
      risky; keep STS3215 on the follower until one STS3032 is bench-tested. The servo-less leader is unaffected.
      Told voltomni (2026-11-05). Original item: the same ACT rollouts with the wrist and gripper
      servos weakened to STS3032-class torque, plus backlash and position noise. It decides whether a
      mixed-servo kit is worth offering.
- [ ] Cart-pole and pendulum: nothing queued. Their remaining checks need the rigs (CAD dimensions,
      measured latency, the weighed tip mass).

### Review 2026-11-07 09:15
- Drone: Q046/Q047 (100 ms latency training, from Q045/Q044). Q047 is the **new drone best**: worst-corner crash 0.0%,
  lat100 crash 0.2% (was 12-18%), yaw 0.7-1.4 deg, nominal 1.2 cm. Price: fig8ff_6 6.2 cm (was 5.3), fig8ff_4 19.7 cm
  (was 14.5). Queued Q048-Q054: more moving-goal training (traj-frac 0.4/0.6), 125 ms latency, real mocap noise,
  wide yaw, two 3000-iter runs.
- SO-101 (clips checked: reach, grip, carry, drop in bin): ACT300 92/100, DIF300B (diffusion, batch 16) 89/100,
  ACT300S2 (seed 2) 80/100. ACT is still first but seed spread is wide (80-92). ACT100L lost to a corrupt video in
  the old 100-demo set. Queued ACT300S3, ACTC50 (chunk 50), ACT200K, DIF200K.
- Pendulum (PEND3EVAL/PEND4EVAL): swing-up+hold 95-100% for tip mass 4-9 g, 5% with no tip mass, 35-45% at 13 g.
  Build rule: tip mass 4-9 g.
- The testbed and drone queues ran dry 17:00-23:30 on 06 Nov and again 00:55/04:11-09:15 on 07 Nov; refilled deeper.

### Review 2026-11-07 15:40 (after a reboot at 15:32; C401 resumed from model_4600)
- Drone, Q048-Q054 from Q047: **Q048 (traj-frac 0.4) is the new figure-8 best**: fig8ff_6 5.7 cm, fig8ff_4 17.0 cm
  (Q047: 6.2 / 19.7), worst crash 0.0%, yaw < 2 deg, lat100 crash 0.68% (Q047 0.2%, Q047 stays the latency fallback).
  Rejects: Q049 (traj 0.6, yaw 4.2 deg nominal), Q050 (125 ms, fig8ff_4 23 cm), Q053 (lat100 1.6%), Q054 (yaw 13 deg).
  Q051/Q052 did not run: `--mocap-real` / `--yaw-wide` take a value. Requeued as Q056/Q057; Q055-Q060 build on Q048.
- SO-101 (clips: pick, lift, drop in bin in all three): ACT300S3 87/100, ACTC50 (chunk 50) 92/100 with 96 grasps,
  ACT200K 92/100. ACT seeds at chunk 100 spread 80-92; chunk 50 is as good with a smaller policy step. DIF200K was
  killed by the reboot and is requeued after chunk-50 seeds 2/3 and chunk 25.

### Physical drone + pendulum prep 2026-11-07 16:30-17:40 (no training queued or changed)
Owner direction 2026-11-07: no new humanoid/biped training; rl-sim focuses on the physical drone and pendulum.
- Drone: exported Q047 and Q048 to `results/policies/quad5_Q047|Q048.{onnx,json}`. MuJoCo sim2sim, 20 episodes each:

  | policy | worst | lat100 | lat125 | lat50 err | heavy_weak err |
  |---|---|---|---|---|---|
  | Q003 (<=45 ms slot) | 0/20 | 3/20 | 20/20 | 0.7 cm | 5.1 cm |
  | Q021 (<=70 ms slot) | 0/20 | 2/20 | 19/20 | 0.6 cm | 6.2 cm |
  | Q005 (<=95 ms slot) | 0/20 | 0/20 | 0/20 | 0.5 cm | 10.1 cm |
  | Q027 (<=120 ms slot) | 0/20 | 0/20 | 0/20 | 0.5 cm | 10.7 cm |
  | Q047 | 0/20 | 2/20 | 4/20 | 0.6 cm | 6.2 cm |
  | **Q048** | 0/20 | **0/20** | 2/20 | **0.3 cm** | 6.8 cm |

  Q048 passes the MuJoCo gate that kept Q031 out, beats Q021 in its slot (and trained on moving goals: fig8ff_6 5.7 cm
  vs Q021's untrained tracking). Runtime check: `run_quad ... --sim` holds 1.2 cm at 19 s, `--fig8 6` tracks within
  2-6 cm; unit tests pass. Proposed (awaiting owner): POLICY_BY_LATENCY 45-70 ms slot Q021 -> Q048. Q027/Q005 stay
  for slow links. Q055 (Q048 recipe, new seed) was worse (worst 0.9%), so Q048 is partly a lucky seed; MuJoCo agrees
  it is sound.
- Pendulum: tip-mass sweep of the deployed policy (host.py default) vs fine-tune 4 (PEND4EVAL), swing-up+hold:

  | tip g | 0 | 3 | 4 | 5 | 6-9 | 11 | 12 | 13 |
  |---|---|---|---|---|---|---|---|---|
  | deployed | 0 | 40 | 70 | 95 | 100 | 90 | 10 | 0 |
  | fine-tune 4 | 5 | 70 | 100 | 95 | 100 | 90 | 70 | 45 |

  Fine-tune 4 (`runs/sac_rotarypendulum_tipmass_physicsdr_1793940303/best_model/best_model.zip`) tolerates a wider coin range
  (>=90% for 4-11 g vs 5-11 g). Proposed (awaiting owner): copy it to `results/policies/` and make it host.py's tip
  policy. Either way the build rule stands: weigh the tip mass, aim for 6-9 g.

### Review 2026-11-08 13:30
- Drone Q061-Q063 (Q048/Q059 + half mocap effects, longer moving-goal training): all reject (worst 0.2-0.6% and
  lat100 0.7-3.3% vs Q048's 0.0 / 0.68, yaw 3-4.5 deg vs 0.8). Ten fine-tunes since Q048 have not beaten it: **Q048
  stays the drone policy**. Queued two from-scratch runs with the final recipe (Q064/Q065, 6000 iters) instead of more
  fine-tunes. Earlier note corrected: mocap effects are not a hardware risk (Q048 mocap2 yaw 3.4 deg = Q021);
  Q056's 14 deg yaw appears with mocap off too.
- SO-101 demo count (ACT chunk 50; clips checked, pick-lift-drop in both): 50 demos 84/100, 100 demos 84/100,
  300 demos 91-96/100. DIF200K 88/100 (no better than 100k). Lab rule: 50 real demos gives a working arm, aim for
  150-300 for 90%+.
- Testbeds queued: PEND5 (pendulum fine-tune 5 from 4), CP008/CP009 (cart-pole at 80-100 ms, longer).
- 19:00: Q064/Q065 (from scratch, final recipe) reject: yaw 18 / 43 deg, nominal error 2.3-2.5 cm. The drone sim
  is done: Q048 is final; no more drone rows unless a hardware measurement (stand fit, latency) changes the model.
  C402 reject (-81 deg). PEND5 trained; PEND5EVAL queued ahead of CP009.
- 20:00 (owner: "take ur call"):
  - Drone: **Q048 now in the 45-70 ms slot of run_quad.py POLICY_BY_LATENCY** (replaces Q021); unit tests pass.
  - Pendulum: correction. The 2026-11-07 comparison used host.py's nominal WM8M, not the tip policy. Tip-mass sweep,
    swing-up+hold, 20 seeds: WM8M_tip (current tip policy) 3 g 90%, 4-9 g 95-100%, 11 g 90, 12 g 85, 13 g 35;
    fine-tune 4: 70 / 95-100 / 90 / 70 / 45; fine-tune 5 (PEND5EVAL): 60 / 95-100 / 95 / 80 / 80. **No swap:
    WM8M_tip stays.** Fine-tune 5 (`runs/sac_rotarypendulum_tipmass_physicsdr_1794124803/best_model`) only if the
    weighed disc is above 11 g. Build target unchanged: 6-9 g.
  - Humanoid H2 (runtime heading hold, eval only): `rollout_log.py --heading-hold K` sets the yaw-rate command to
    clip(K * wrap(yaw_start - yaw), +-0.5 rad/s) each step. First result, C401 at K=1: drift +95 -> **7 deg**,
    forward 0.29 -> 0.35 m/s, speed 0.35, tilt 3.4 deg, no falls in the clip. Sheet: stays in profile all 16 s.

### Review 2026-11-09 09:15
- Humanoid: H2 at 256 envs (HUMANOID_CURRICULUM.md): C398 + H2 0 falls / 0.9 deg mean heading error = best;
  C378 + H2 0.8% / 5.4; C355 + H2 7.6% / 15.3. C404 reject (stands still). Queued C414 (carry jog), C415 (C355 +12k).
- Cart-pole CP008 (CP007 recipe 2x longer, seed 2): reject, 0% at 80 ms (CP007 58%), 4% at 60 ms. CP009 running;
  queued CP010/CP011 (CP007 recipe, seeds 3/4) to see whether CP007 was a lucky seed.
- Drone queue empty on purpose (Q048 final). Pendulum: WM8M_tip kept.

## Review 09 Nov 15:00
- CP010 (CP007 recipe, seed 3) beats CP007 at every delay: 0 ms 82, 40 ms 80, 60 ms 94, 80 ms 66 (CP007: 66 / 60 / 70 / 58); nominal 100, DR 72. It is now the 80 ms fallback. CP011 (seed 4) is running, and CP012 (CP010 recipe, 16M steps) is queued.
- C406 + H2: falls 1.2%, heading error 5.5°. No better than C398 + H2.
- C411 (jog) is at 8.8k of 12k iterations.

## Review 10 Nov 09:15
- Humanoid: **C411 = first jog** (with H2: 1.16 m/s, 30% flight, 1.9% falls, 5.1 deg). C412 and C413 reject. C414 at
  10.4k/12k, C415 next. Queued C416 (C398 turn fix), C417 (C411 polish + turn fix), C418 (legs-only turn fix), C419
  (run to 1.6 m/s).
- Cart-pole: CP011 (seed 4) reject, 4% at 80 ms. CP012 (CP010 recipe, 16M) best checkpoint identical to CP010 (same
  seed, so the first 8M steps are the same and longer training found nothing better). CP010 stays. Testbed queue had run
  dry at 05:03; queued CP013/CP014 (seeds 5, 6).
- Drone: Q048 final, nothing queued on purpose. Pendulum: WM8M_tip. SO-101: 91-96%.
- Disk / at 97% (60 GB free): watch it; no deletes without the owner.
- 15:30: **C414 + H2 = jog best** (1.08 m/s, 0.4% falls, 0.9 deg; C411 1.9% / 5.1). C417/C419 rewired to warm from
  C414. CP013 (seed 5) reject: 8% at 80 ms (DR 86% better than CP010's 72, but 80 ms is the job). CP014 running.

## 2026-11-11

- Humanoid lane idle (owner 10 Nov: no humanoid training starts/restarts). CP014b: lat80 30% (CP010 66%) -> reject; cart-pole seed search stopped, CP010 stays the 80 ms fallback.
- GPU refill (owner: never idle): drone Q066-Q070 on Q048's weak spots. Q066/Q068 = Q048 + 60% moving goals (target fig8ff_4 < 17 cm); Q067/Q069 = Q048 widened to 130 ms (gate: beat Q005 at lat100 0.1%, Q027 at 125 ms 0.7%); Q070 = from scratch, 130 ms + 50% moving.
- C415 + H2: 4.3% falls, 14.2 deg -> reject (C398/C414 stay).
- Pi file-set check: pi_setup push tarball extracted to a clean dir, `run_quad auto --stand --sim` with latency 30/60/90/110 ms picks Q003/Q048/Q005/Q027, all fly the step sequence (settled err 4-10 cm); Q048 fig8 6 s 2-6 cm.
- 09:15 review. Drone Q066-Q070 all reject (gate: yaw < 5 deg, crashes no worse, fig8ff better). Q066 fig8ff_4 16.5 cm but yaw 8 deg; Q068 fig8ff_4 16.2 cm, yaw 3.4 but lat100 1.66% (Q048 0.68); Q067 lat100 0.1% = no gain over Q005/Q027 (0.0), fig8ff_4 23 cm; Q069/Q070 yaw 10-13 deg. Q048 still final (15 fine-tunes have not beaten it). The runs took 6 min each, not 1 h: GPU idle 07:48-09:16.
- Refill: drone Q071-Q073 (Q068 + cosine yaw reward 0.05); testbed SO600 (600-demo dataset) -> ACTC50D600/ACTC50D600S2, ACTC50S4/S5 seed checks, CP015 (act-hist 10), DIF600. About 1 day of work: without humanoid training there is no meaningful 3-day backlog.

## 2026-11-12 (after the 23:57 reboot)

- GPU idle 2026-11-11 13:50 -> 11-12 00:02: the queue ran out early because three SO-101 rows died in seconds.
  Cause: SO600's top-camera video rolled over at LeRobot's 200 MB limit and file-000 has undecodable AV1 packets
  (ffmpeg: "Invalid data found"), so ACTC50D600 / ACTC50D600S2 / DIF600 crashed in the DataLoader. Fix:
  so101_record_sim_dataset.py sets video_files_size_in_mb=4000 (one file per camera, like the 300 set);
  re-recording as data/so101_sim_600b (SO600B checks both videos decode). The broken data/so101_sim_600 is kept (no deletes).
- SO-101 seeds (clips checked: reach, grasp, carry, drop in bin): ACTC50S4 91/100, ACTC50S5 87/100. Chunk 50 on
  300 demos over 5 seeds: 92 / 91 / 96 / 91 / 87, mean 91.
- Cart-pole CP015 (act-hist 10): lat80 6%, dr 48% -> reject. Cart-pole search stopped: CP003 / CP010 stay.
- Drone Q071-Q073 (Q048 + 60% moving goals + cosine yaw 0.05): reject by the gate (lat100 1.3-2.1% vs 0.68).
  Q072 is the best figure-8 so far (fig8ff_4 14.3 cm vs 17.0, fig8ff_6 5.3, yaw 1.1-2.3 deg, lat75 0%) but worst
  0.2% vs 0.0. Queued Q074-Q077 (same recipe, 4 seeds) to see whether that holds before a MuJoCo check.
- Queued: SO600B -> ACTC50D600, ACTC50D600S2, ACTC50D600L (200k), DIF600. About 12-15 h of GPU work.
- 00:45 (owner: "keep the gpu busy"; humanoid training still off). Q074/Q075 (Q072 recipe, new seeds): fig8ff_4
  16.2 / 17.2 cm, lat100 3.8 / 1.6% -> Q072's 14.3 cm looks like a lucky seed. ~2.5 days queued:
  - Testbed lane: 600-demo ACT/diffusion (as before); PENDW1/PENDW2 = one pendulum policy for 5-20 g discs
    (train_rotary_pendulum_tipmass --tip-min/--tip-max, new). Baseline: WM8M_tip_heavy 75% at 11-13 g, 25% at 15 g,
    0% at 17-20 g (tip_mass_check sweep now goes to 20 g). SO1000 (1000 demos) -> ACT x3, chunk 100,
    diffusion 1000 / 600 seed 2.
  - Drone lane: Q078-Q085 from scratch, 12k iters (2x Q064/Q065), cosine yaw; 60% moving, or 40% + half mocap effects.

## 2026-11-12 09:15 review

- **SO-101 new best: 600 demos** (clips checked: reach, grasp, carry, drop in bin). ACTC50D600 96/100 (grasp 99),
  ACTC50D600S2 94/100, ACTC50D600L (200k) 94/100: mean 94.7 vs 91 on 300 demos (5 seeds, 87-96). 2x steps no gain.
  The SO600B video fix worked (both cameras decode). DIF600 running; 1000-demo set next.
- Drone: Q076/Q077 (Q072 seeds) reject (yaw 7 deg / lat100 1.56%). From scratch 12k: Q078 fig8ff_4 13.6 cm (best
  yet), fig8ff_6 5.3, yaw 2.5, but lat100 2.15% / worst 0.29% vs Q048 0.68 / 0.0 -> reject by the gate; Q079 yaw
  7.4 deg worst, Q080 yaw 15 deg -> reject. Pattern across 25 runs: more moving-goal training buys figure-8 accuracy
  and costs latency robustness. Q048 stays. Queued Q086/Q087: the Q078 recipe trained to 130 ms.
- Disk 29 GB free (37 GB yesterday): a new 2+ GB git pack plus the SO-101 runs (0.6 GB each). testbed_fill stops below 15 GB.
- Queued ~2.5-3 days: testbed DIF600 (running) -> PENDW1, SO1000, ACT x4 on 1000 demos, chunk 100, PENDW2,
  DIF1000 x2, DIF600S2; drone Q081 (running) -> Q082-Q087.

## 2026-11-13 09:15 review

- SO-101 (clips checked: pick, carry, drop): demo-count curve saturates at 600. 600 demos ACT chunk 50: 96/94/94/94
  (4 seeds, ACTC50D600S3 94). 1000 demos: 93/88, 200k steps 90 -> no gain. Chunk 100 on 600: 87 (worse). Diffusion
  600: 90, 1000: 88 (ACT stays). **Lab rule: 600 demos, ACT chunk 50, 100k steps.**
- Pendulum wide range (5-20 g): PENDW1 100% at 4-8 g but 55-65% at 9-13 g; PENDW2 90-100% at 4-11 g, 80/65% at
  12/13 g, 20/5/10% at 15/17/20 g; measured 19.9 g disc 60 / 50% (tip_heavy 55%). Neither replaces the three
  policies -> reject. Queued PENDW3/PENDW4 (10-20 g / 12-20 g only) to test whether >15 g is reachable at all.
- Drone Q081-Q087: all reject (yaw 4-10 deg or worst 0.2-1.3% vs 0.0). Q081 lat100 0.49% but yaw 6.5. 30 runs since
  Q048 have not passed the gate: **drone sim line closed, Q048 final**; no drone rows until hardware data.
- Disk 591 GB free (was 29 GB; space freed outside this pipeline).
- Queue ~1.5 days (testbed lane only): DIF600S2 (running), ACTC50D1000S3, DIF1000S2, ACTC50D600S4/S5, PENDW3/PENDW4.

## 2026-11-13 10:00 (request relayed as "Milav's answer: do both")

- Checked first: DIF600S2 is running on the RTX 5080 (98%, 7.4 GB, step 96k/200k, ~3 h left). rocm-smi only lists
  the AMD cards (R9700), which this pipeline never uses, so 0% there is expected. Nothing to restart.
- **SO-101 visual DR (new, rlsim/so101_visual_dr.py)**, render-only: main light 0.4-1.6x + tint + position,
  headlight, camera pose +-2 cm / +-4 deg / fov +-4 deg, table/floor colour, bin colour, target cube shade (stays
  red), distractors (never red), arm filament colour (60% of episodes; servos stay dark), image gain/bias/noise.
  `--visual-dr` on so101_record_sim_dataset and so101_act_rollout (one draw per episode seed). Frames checked.
  Smoke test: the nominal 600-demo policy (96/100) got 1/3 under DR.
  Queued first: VDRBASE (that policy under DR, 100 eps), SOV600 (600 DR demos), ACTV600 / ACTV600S2 (eval under DR
  and nominal). Gate: DR success close to nominal, nominal not worse than 94.
- **Humanoid plan, staged and not live**: the 10 Nov owner instruction stopped humanoid training; this reversal came
  relayed, so it waits for Milav's direct confirmation. Rows ready: C416-C419 in
  experiments/campaign/curriculum_queue.tsv.paused-C416-C419-20261110-164155 (C416 C398 turn fix: track_ang_vel_z
  weight 2 / std 0.25; C417 C414 jog polish + turn fix; C418 legs-only turn fix; C419 run, commands to 1.6 m/s).
  ~6-8 h each, ~1.3 days, alongside the testbed lane.
- 19:00 **SO-101 visual DR works** (clips checked: the nominal policy under DR hovers over the bin without the cube;
  the DR-trained one reaches, grasps, carries across cyan/green/purple arms and lighting changes).
  | policy | under visual DR | nominal scene |
  | ACTC50D600 (nominal demos, best) | 29/100 | 96/100 |
  | ACTV600 (600 DR demos) | 79/100 | 90/100 |
  | ACTV600S2 | 87/100 | 87/100 |
  DR training costs ~5-9 points on the clean scene and gains 50-58 under DR. For the real arm, the DR policy is the
  sim rehearsal to copy (vary lighting / background / camera while recording real demos).
  Also: DIF600S2 88, ACTC50D1000S3 93 (no change to the curve). Queued SOV1000 -> ACTV1000, ACTV1000L, ACTV600S3.

## 2026-11-14 (Sat) review

- Health: testbed lane busy all night (PENDW3 running on the 5080 since 08:00), 557 GB free, no reboot.
- SO-101, clips checked (ACTV1000 DR and clean, DIF1000S2: reach, grasp, carry to bin across arm colours/lighting):
  | policy | under visual DR | nominal scene |
  | ACTV1000 (1000 DR demos, 100k) | 86/100 | 92/100 | **new best DR policy** (best balance)
  | ACTV1000L (200k) | 84/100 | 90/100 | longer training no help
  | ACTV600S3 | 88/100 | 88/100 | 600-DR seeds: 79/87/88 under DR
  More DR data closed the clean-scene cost from 6-9 to 2-4 points while keeping DR success. Nominal-demo seeds
  ACTC50D600S4/S5 92/92 (600-demo mean over 6 seeds 93.7); DIF1000S2 92 (diffusion still at or under ACT).
- New: `SO101_VDR_SCALE` env var in rlsim/so101_visual_dr.py widens every DR range (1.5 = "wide"); sample scenes
  checked (darker light, larger camera shift, cube still in view). All new evals report DR, wide DR and clean.
- Queue (~2.5 days, testbed lane): PENDW4, ACTV1000S2, SOV1000W -> ACTV1000W, ACTV1000S3, DIFV1000, SOV2000 ->
  ACTV2000/ACTV2000L, ACTV1000WS2, DIFV1000W, DIFV2000, DIFV1000S2, ACTV2000S2/S3. Humanoid C416-C419 still staged
  only (waiting for Milav's direct confirmation); drone line closed.

## 2026-11-15 (Sun) 08:50 check

- PENDW3 (tip_heavy fine-tuned on 10-20 g) **rejected**: 55/40/25% at 11/12/13 g (baseline 75%), 50% at 15 g,
  5% at 17 g, 0% at 20 g, measured disc 15%. Worse than WM8M_tip_heavy where it matters.
- PENDW4 **hung**: training log stopped at 10:56 on 14 Nov (~17.55M steps), main thread spinning at 100% CPU, env
  workers idle, GPU 0% since. The 24 h timeout in testbed_fill.sh kills it at 10:15 on 15 Nov, then the SO-101 queue
  resumes. GPU idle ~23 h. Asked Milav whether to kill it sooner.

## 2026-11-15 (Sun) review + new direction (owner: "do it as per your recommendations")

- PENDW4 killed at 08:55 (hung since 10:56 on 14 Nov, rc=143). Pendulum heavy-tip training stopped: keep the tip <= 13 g;
  next pendulum step is fitting the sim to the real rig's swing logs. Cart-pole / drone: no new sim runs until real logs.
- Dropped DIFV1000W, DIFV2000, DIFV1000S2 (diffusion has never beaten ACT); kept DIFV1000 as the one check.
- Humanoid C416-C419 appended to curriculum_queue.tsv (owner's go-ahead on the recommendation); C416 started 09:00.
- SO-101, clips checked:
  | run | visual DR | wide DR | nominal |
  | ACTV1000S2 (seed 3) | 48 | 39 | 64 | **rejected**: bad seed (same final loss 0.031 as S1; clip: arm hovers / misses grasps)
  | ACTV1000W (1000 wide-DR demos) | 83 | 79 | 88 | most robust to wide scenes, -4 nominal vs ACTV1000; candidate
  ACT on DR data is seed-sensitive (1000v: 86 vs 48 under DR), so every DR recipe needs >= 3 seeds before a verdict.
- New: rlsim/so101_physics_dr.py (`--physics-dr` in recorder and rollout): cube size x0.88-1.12, mass x0.5-2,
  friction x0.6-1.3, per-joint kp x0.8-1.2 and damping x0.7-1.3, gripper force x0.6-1, 0-60 ms control delay.
  Scripted demos still succeed 29/40 (nominal 30/40). Evals now report visual DR, visual+physics, physics, nominal.
- Queue (testbed lane ~1.5 days + humanoid C416-C419 ~1.3 days): PDRBASE (ACTV1000 under physics DR), SOV1000P ->
  ACTV1000P, DIFV1000, SOV2000 -> ACTV2000/L, ACTV1000WS2, ACTV2000S2/S3, ACTV1000PS2/PS3, SOV2000P -> ACTV2000P.

## 2026-11-15 19:30: GPU fell off the bus (Xid 79), machine rebooted 19:21

- 13:58:14 kernel: `NVRM: Xid 79, GPU has fallen off the bus` (RTX 5080), seconds after C416 resumed (5900/8000)
  while ACTV1000S3 was running its evals; both lanes were loading the GPU. Hardware-level (power / PCIe), not a
  training bug. thermal.csv only logs the AMD sensors, so there is no 5080 temperature or power trace for it.
- Damage: C416 stopped at 5900/8000; C417, C418, C419 burned their 3 retries in seconds and were marked done
  without training; ACTV1000S3 lost its wide / physics / nominal evals (visual DR 83/100 got through); PDRBASE
  failed (rc=1, CUDA unknown error); ACTV1000P hung from 16:30 until the reboot. SOV1000P (render-only) is fine:
  1000 of 1377, frames checked. ~5.5 h of GPU time lost.
- Recovery: C416-C419 removed from state/curriculum_done.txt and curriculum_retries.txt; the empty C417/C419 run
  folders renamed *_xid79failed so they start fresh from their warm-starts; C416 resumes from model_5900.
  Testbed queue head: PDRBASE, ACTV1000P (output runs/act_so101_c50_v1000p_r), ACTV1000S3E (evals only).
- For Milav: if Xid 79 repeats, check the 5080's power cables / PCIe seating and the PSU, or lower the power
  limit (`nvidia-smi -pl`, needs sudo).

## 2026-11-16 (Mon) review

- Health: no new Xid since the 19:21 reboot. C416 finished 21:10 (model_7999). C417 was killed once by the stale-log
  watchdog at 04:30 (2200/12000) and resumed; now ~6850/12000 at 1.6 s/iter. SOV2000 recording. 499 GB free.
- auto_eval had scored C416/C417/C419 at 14:30 on 15 Nov while the GPU was off the bus (NA rows, which it never
  retries); removed those rows (old logs kept as *.xid79) and re-ran it.
- **C416** (C398 + yaw-rate tracking weight 2, std 0.25), sheet checked: upright, same facing throughout, alternating
  steps. Open loop: speed 0.37, **drift -4 deg** (C398: -90), falls 1.6% (C398: 0.0%). Passes heading and speed, fails
  the falls gate by 1.6 points, so C398 stays the candidate. First policy that walks straight without the heading hold.
  Queued C420: C416 + 6k, same rewards (WARM=C416).
- SO-101 (clips checked, first episodes clean grasps):
  | run | visual DR | visual+physics | physics | nominal |
  | PDRBASE (ACTV1000, visual DR only) | 86 | 84 | 90 | 92 |
  | ACTV1000P (trained with visual+physics DR) | 78 | 76 | 76 | 80 | worse everywhere, 1 seed
  | ACTV1000S3E (seed 4) | 83 | 83 | 91 | 94 |
  | DIFV1000 (diffusion, DR data; wide DR 78) | 87 | - | - | 88 |
  ACT trained on visual DR alone already copes with the physics changes (cube 2.2-2.8 cm / 15-60 g, servo gains,
  grip, 0-60 ms delay): 84-91. ACTV1000 seeds 1/3/4 under DR: 86/48/83. ACTV1000S3 is the best all-round so far.
- Queue reordered: ACTV1000PS2/PS3 first (settle physics-DR training), then ACTV2000/L, ACTV1000WS2, ACTV2000S2/S3,
  DIFV1000S2, DIFV2000, SOV2000P/ACTV2000P. Humanoid: C417 (running), C418, C419, C420.

## 2026-11-16 22:15 update

- C417 (C414 jog + turn fix), sheet checked: jogs 1.17 m/s, clearance 11 cm, falls 0.4% open loop (C414: 1.2%), but
  turns from side-on to facing the camera: drift +79 deg (C414 open loop -92). Fails the heading gate open loop;
  needs the H2 eval before comparing with C414 (0.4% / -2 deg with H2). Queued C421 = C417 + 6k, yaw weight 3.
- C418 (legs-only, yaw weight 2), sheet checked: **rejected**, stands in place (speed 0.001); zero yaw error by not
  walking. Queued C422 = C400 + yaw 1.5, lin-vel 3.
- SO-101: physics-DR training seeds (visual / v+p / physics / nominal) 84/80/84/86 and 76/75/87/88 vs visual-DR-only
  ACTV1000S3 83/83/91/94: training on physics DR does not help; SOV2000P/ACTV2000P dropped. 2000 DR demos: 87/58/88
  under DR (seeds 2/3/4), nominal 91/82/91: no better than 1000. Wide-DR seed 2: 76/60/84. SO-101 sim has plateaued
  at ~85-88% under DR; the big lever now is real demos.

## 2026-11-17 (Tue) review

- Health: no Xid since the 15 Nov reboot; 466 GB free. C419 was stale-killed at 02:15 (3600/12000) and resumed; now
  ~6230/12000.
- **Lane contention found**: C419 iteration time 1.6 s alone vs 12-15 s while a diffusion run shares the GPU (7x
  slower; ~2-3x with ACT). The three watchdog kills (C417 04:30, C418 17:25, C419 02:15) all fell in such stretches.
  Killed DIFV2000 (1.75 h in) and re-queued it as DIFV2000G, gated: it waits until no train_custom.py is running.
  C419 back to 1.59 s/iter at once. Rule from now: heavy testbed jobs do not share the GPU with humanoid training.
- SO-101: DIFV1000S2 (diffusion, DR data, seed 3) 87 / 86 / 86 / 90 (visual / v+p / physics / nominal), clip checked:
  clean grasps on varied scenes. Diffusion on DR data is the most seed-stable recipe (87/88 and 87/90 over two seeds;
  ACT 86/48/83).
- Queue: C419 (to ~12:00), C420, C421, C422 (~22:00), then DIFV2000G (~9 h). ~1 day; refill after C419-C422 report.

## 2026-11-18 (Wed) 01:30 review

- Health: two Xid 13 (graphics exception) on 17 Nov, 13:51 (C421) and 15:36 (DIFV2000G + C421). The 14:00 gate slipped
  in while C421 was restarting, so both lanes shared the GPU again. New gate experiments/campaign/wait_humanoid_idle.sh
  (no train_custom.py AND no undone curriculum row, checked twice 10 min apart). DIFV2000G died at 47k/300k steps
  (cuDNN error); re-queued as DIFV2000H behind the new gate. GPU idle 18:30-01:00 (queues empty).
- C420 never trained: my row carried WARM=C398 (copied from C416's row) as well as WARM=C416. Fixed; re-run from 01:00,
  warm start confirmed from C416.
- Humanoid verdicts (sheets checked; H2 = eval_falls --heading-hold 1, 256 envs x 25 s, training commands):
  | run | open loop (auto_eval) | H2 falls / heading err | verdict |
  | C419 run to 1.6 m/s | 0.88 m/s at 1.2 cmd, -134 deg | 27.2% / 1.0 | reject |
  | C421 C417 + yaw weight 3 | 0.99 m/s, +106 deg, 0.0% | **0.0% / 1.1** | **new jog best** (C414: 0.4% / 0.9) |
  | C417 C414 jog polish + turn fix | 1.17 m/s, +79 deg, 0.4% | 0.8% / 0.9 | reject (worse than C414) |
  | C422 legs-only, yaw 1.5, lin-vel 3 | 0.28 m/s, -153 deg | 0.4% / 3.3 | reject (speed under 0.3) |
  | C400 legs-only (eval only) | 0.354 m/s, -31 deg | 1.2% / 2.7 (K=0: 51.6 deg) | stays legs-only best |
  Every policy wanders without the hold and holds 1-3 deg with it; the H2 eval is the gate that matters. Stop
  training for open-loop heading on legs-only (C418, C422 both lost speed).
- Queued C423: run with a smaller step, C421 + commands to 1.4 m/s (WARM=C421, 6k).

## 2026-11-18 01:15 correction and queue

- C421 video with H2 (desi_C421_vx1.2_h2.mp4, sheet C421_vx1.2_h2.jpg, close strip at 5 fps) watched: upright, same facing
  for 16 s, 1.07 m/s, flight 21%, alternating steps, but crouched (deep knee bend, trailing toe pitched up) and tilt RMS
  7.6 deg vs C414 5.3. H2 falls 0/256 vs C414 1/257 is within noise. **Verdict revised: C414 and C421 are equal jog
  candidates**, not "C421 new best". Handbook ch. 4 (EN+GU) says the same.
- Queue (humanoid lane, ~19 h): C420 (running from 01:00), C423 (run to 1.4), C424 (C421 + upright weight -3, for the
  lean/crouch), C425 (C400 legs-only polish), C426 (C424 seed 2), C427 (C421 + 12k). Then the testbed lane (~20 h):
  DIFV2000H, DIFV2000H2.
- New experiments/campaign/defer_until_humanoid_idle.sh: a testbed row that must not share the GPU re-queues itself
  (row kept in deferred/NAME.tsv) and exits 3 while the humanoid lane is busy, instead of waiting inside
  testbed_fill.sh's 24 h timeout (DIFV2000H would have waited ~19 h, then been killed partway through a 10 h run).

## 2026-11-18 (Wed) 09:15 check-in

- Health: C420, C423, C424 trained cleanly (2.6 h each); C425 running since 08:51 (GPU 78%, 54 C). Disk 75%.
  DIFV2000H/H2 are deferring every 15 min as designed (humanoid lane busy).
- Humanoid verdicts (H2 = eval_falls --heading-hold 1, 256 envs x 25 s; hold videos watched, C424 also from the side):
  | run | open loop | H2 falls / heading err | hold video | verdict |
  | C420 C416 + 6k | 0.36 m/s, -81 deg, 1.2% | 0.4% / 0.9 | upright walk, 0.36 m/s | reject (C398 stays walk/turn/carry best) |
  | C423 C421 + cmd to 1.4 | 1.20 m/s, -41 deg, 1.9% | 1.2% / 1.1 | 1.28 m/s at 1.4 cmd, upright, flight 0.34 | **new fastest** (C419: 27% falls) |
  | C424 C421 + upright -3 | 0.76 m/s, +133 deg, 0.4% | **0.0% / 1.0** | 1.22 m/s at 1.2 cmd, torso visibly straighter than C421, tilt 5.9 vs 7.6 | **new jog best** (replaces C414/C421) |
  Still knee-bent with the trailing toe pitched up in C424; better posture, not a finished gait.
- Queue: C427 now warms from C424 (was C421). Added C428 (C423 polish), C429 (C424 posture + cmd to 1.4 m/s),
  C430 (legs-only C400 + upright -3). Humanoid lane to about Fri 01:30, then DIFV2000H/H2 to about Fri 22:00.

## 2026-11-19 (Thu) 09:15 check-in

- Health: C425-C430 all trained cleanly (humanoid lane done 01:18). DIFV2000H2 started 01:30 once the lane was idle
  (defer script worked), 94% at 09:30, ends about 10:10. No Xid since 17 Nov. Disk 76%.
- Humanoid verdicts (H2 = eval_falls --heading-hold 1, 256 envs x 25 s; hold videos watched from two angles):
  | run | H2 falls / heading err | hold video (speed, tilt) | verdict |
  | C426 C424 recipe, seed 2 | 0.0% / 1.1 | 1.24 m/s, 5.9 deg, upright jog | recipe reproduces; equal to C424 |
  | C427 C424 + 12k | 0.0% / 1.0 | 1.19 m/s, 7.7 deg | reject (leans more; longer training no gain) |
  | C428 C423 + 6k | 0.8% / 1.2 | 1.16 m/s at 1.4 cmd | reject (slower than the C424 jog) |
  | C429 C424 posture + cmd 1.4 | 1.6% / 1.1 | 1.25 m/s, 8.4 deg, visible forward lean | reject |
  | C425 C400 legs-only + 6k | **0.4% / 3.3** | 0.38 m/s, 3.5 deg, upright steps | **new legs-only best** (C400: 1.2%) |
  | C430 C400 + upright -3 | 1.9% / 4.0 | 0.43 m/s | reject |
  Bests: C398 walk/turn/carry, C424 (= C426) jog 1.22 m/s, C423 run 1.28 m/s, C425 legs-only.
- Queue: C431 (C425 polish), C432 (C398 + upright -3), C433 (C423 + upright -2), C434 (legs-only to 0.8 m/s),
  C435 (C424 to 1.3 m/s), C436 (C423 seed 2). Appended automatically when DIFV2000H2 exits, so the lanes do not
  overlap; then DIFV2000H. About 25 h queued, to about Fri 11:00.

## 2026-11-19 (Thu) 13:15 progress
- DIFV2000H2 (diffusion, 2000 visual-DR demos, seed 3) finished 10:18: visual DR 92, visual+physics 84, physics 91,
  nominal 91. Visual-DR clip watched: different arm colours, floors and lighting; reaches, grasps the red cube, drops it
  in the box. **New SO-101 best under visual DR** (ACTV1000 86, earlier diffusion 87-88). DIFV2000H (seed 2) runs after
  the humanoid rows, to check it is not a lucky seed.
- C431 done (open loop 0.34 m/s, 0.4% falls; H2 and video at the next check-in). C432 training since 12:07.
