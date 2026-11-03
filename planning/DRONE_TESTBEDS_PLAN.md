# Drone + testbeds work list (focus from 2026-10-28)

The humanoid is done enough for now: robot candidates C355 (all skills), C361 (push), C350/C363 (touch), with deploy/desi_runtime. Its training queue runs only as GPU filler.

## Drone (Darshan): 5" quad, Kakute H7 + Betaflight, Pi Zero 2 W, lab mocap

- [x] Batched GPU sim + PPO (`rlsim/quad5`). Q001 holds position to 0.4 cm nominal and 5.5 cm randomized, with 0% crashes.
- [x] Smoother thrust (Q002): thrust-jitter penalty, 3000 iterations. Crashes at 75 ms halve (10% -> 5%), MuJoCo worst corner 6/20 -> 0/20, nominal error 0.4 -> 0.8 cm. Now the default policy.
- [x] Sim-to-sim check (`rlsim/quad5/sim2sim_mujoco.py`): Q001 has 0/10 crashes nominal, with 50 ms latency, heavy+weak and kicks+wind; 2/10 in the worst corner.
- [x] Integral-of-position-error input (Q003): best on every randomized test (75 ms crashes 3.2%, MuJoCo worst 0/20, 15 cm), now the default policy. Heavy/weak offset only 7.5 -> 5.0 cm (all z).
- [x] Sharp 5 cm position reward (Q004): rejected, more fragile (14% crashes at 75 ms) and the offset only fell to 4.2 cm. Accepted the offset for the first flights; the stand-measured thrust curve is the real fix.
- [x] Robot runtime for the Pi Zero 2 W (`deploy/quad5_runtime`): mocap UDP in, MSP override to Betaflight acro out, latching safety, and a closed-loop SimBackend (Q001 holds about 1 cm through the full channel encoding).
- [x] Stick/gyro signs and gyro units checked closed loop on Betaflight 4.5 SITL (`deploy/quad5_runtime/sitl_check.py`). Found and fixed two flight-ending bugs: MSP gyro is deg/s x 16.4, and the yaw gyro sign was flipped. Max rates now 340/170 deg/s (Betaflight's 10 deg/s steps).
- [x] Camera node (`deploy/lab_mocap`): AprilTag tracking with joint multi-view refinement, floor-tag calibration, live UDP node. On rendered images: 3 cameras 0.26 cm median / 2.9 cm max, 4 cameras 0.12 cm / 0.25 cm. Recommend a 4th camera + stand (Rs 7,597), 70 deg lenses, a 12 cm tag; BOM not changed (team decision).
- [ ] Validate the mocap on the real cameras: taped floor marks, jitter, latency.
- [x] Thrust/latency stand (`deploy/quad5_stand`): whole quad on the load cell, flown through Betaflight over MSP; HX711 Nano firmware, logger (static sweep + 40 throttle steps, DShot rpm at 200 Hz), fit script -> `stand_fit.json` (thrust curve for `run_quad --stand`, which is now required on hardware) and `params.py` mass/motor_tau/latency. Recovers a synthetic run's truth (dead time 12.4 vs 12 ms, tau 23.9 vs 25 ms, curve within 0.05 N).
- [ ] Run the stand on the real quad (needs the build).
- [x] PID baseline (`rlsim/quad5/pid_baseline.py`): PX4-style cascade with a world-frame velocity integrator, tilt-first attitude, gains searched on dr and on dr+worst. Inside 10-50 ms it is as safe as Q003 and ~2x more precise (2.4 vs 5.0 cm); past the training range Q003 degrades more gracefully (75 ms: 3.2% vs 6.5-22% crashes; 100 ms: 34% vs 49-80%). README has the tables.
- [x] Q005 (non-leaky integral, latency 10-100 ms): 0.1% crashes at 100 ms (Q003 34%), but 6.7 cm median (Q003 5.0, PID 2.6). A PID tuned for 100 ms nearly matches it there (0.5%, 10.4 cm) and is worse in dr/worst (3.0% vs 0.3% worst-corner crashes). Exported as the high-latency fallback; Q003 stays default if measured latency < 50 ms.
- [x] Seed check (GPU filler once the humanoid queue is empty, `experiments/campaign/drone_fill.sh`): Q003 recipe on seeds 2-4 (Q006-Q008), Q005 recipe on seeds 2-3 (Q009-Q010). Is the default policy a lucky seed?
  - Q006 (Q003 recipe, seed 2): position matches Q003 (dr 5.2 cm median, 75 ms 3.8%, 100 ms 36% crashes), but it holds yaw ~178 deg off the goal (Q003: 0.1-1.8 deg). The yaw term `0.2*exp(-e^2/0.25)` is flat beyond ~60 deg, so a backward-facing hover is a stable optimum. Not deployable. If Q007/Q008 repeat it, add a wide yaw term (e.g. +0.1*(1+cos e)/2) and retrain.
  - Q007 (seed 3): yaw OK (1.0 deg dr), position like Q003 (dr 5.0 cm, worst 0.6%, 75 ms 5.9%, 100 ms 39% crashes). So 1 of 2 seeds so far has the backward-yaw failure. Added `--yaw-wide` (cosine yaw reward, env.yaw_wide_w); queued Q011 (seed 2 + yaw-wide 0.1) and Q012 (seed 3 + yaw-wide 0.1).
  - Q008 (seed 4): yaw OK (0.9 deg dr), dr 5.5 cm, worst 0.4%, 75 ms 5.3%, 100 ms 42% crashes. Q003-recipe verdict: position/robustness is reproducible (dr 5.0-5.5 cm, 75 ms 3.2-5.9%); Q003 is the best of 4 seeds on latency, not an outlier; yaw lock hit 1 of 4 seeds.
  - Q009 (Q005 recipe, seed 2): matches Q005 (dr 6.5 vs 6.7 cm, worst 0.2 vs 0.3%, 75 ms 0.0 vs 0.0%, 100 ms 0.2 vs 0.1% crashes), yaw OK.
  - Q010 (Q005 recipe, seed 3): dr 6.3 cm, worst 0.1%, 75 ms 0.0%, 100 ms 0.5% crashes, yaw OK. Q005 recipe is reproducible on 3 of 3 seeds.
  - Q011 (seed 2 + yaw-wide 0.1): yaw lock fixed (1.1 deg dr, Q006 had 176), dr 5.3 cm, but worse past the edges: worst 2.3% (Q003-seeds 0.3-0.6%), 75 ms 8.1% (3.2-5.9%), 100 ms 50% (34-42%) crashes. Q012 (seed 3, healthy without the term) separates 'term costs robustness' from 'seed 2 is weak'.
  - Q012 (seed 3 + yaw-wide 0.1) vs Q007 (seed 3, no term): dr 5.4 vs 5.0 cm, worst 0.5 vs 0.6%, 75 ms 8.0 vs 5.9%, 100 ms 51 vs 39% crashes. So the term itself costs latency robustness (both seeds ~+2-4 pts at 75 ms, +11-14 at 100 ms); the in-range (dr) behaviour is unchanged. Q013 tries weight 0.05. Until then Q003 stays default (its yaw is fine); retraining from a new seed needs a yaw check before export.
  - Q013 (seed 2 + yaw-wide 0.05): yaw fixed (3.0 deg), but worst 1.6%, 75 ms 13%, 100 ms 58% crashes. Not monotonic in the weight, so the latency-edge crash rate is mostly training variance (3-13% at 75 ms across 7 runs of one recipe family), not a clean cost of the term.
  - Verdict: in range (dr) every Q003-family run is 5.0-5.5 cm with 0% crashes; past 50 ms it is a seed lottery. The Q005 recipe (latency trained to 100 ms) is reproducible on 3/3 seeds at 0-0.5% crashes and never locked yaw. yaw-wide does not help; keep it off (flag stays, default 0). Export gate for any new policy: yaw_err_med < 5 deg in dr.
- [x] One policy for all latencies? Q005 recipe with latency trained to 75 ms (Q014-Q015, seeds 1-2): does it keep Q005's 0% crashes at 75 ms while closing the precision gap to Q003 (6.5 vs 5.0 cm dr)?
  - Q014 (seed 1): dr 6.0 cm (Q005-family 6.3-6.7, Q003-family 5.0-5.5), worst 0.3%, 75 ms 0.0%, 100 ms 6.8% crashes. Only a small precision gain for losing 100 ms; wait for Q015.
  - Q015 (seed 2): dr 5.8 cm, worst 0.1%, 75 ms 0.3%, 100 ms 13% crashes, yaw OK.
  - MuJoCo sim2sim (20 eps; lat50 / heavy_weak / kicks_wind / worst): Q003 0/0/0/0 crashes, 0.7/5.1/3.1/15.3 cm; Q005 0/0/0/0, 0.5/10.1/4.4/18.8; Q014 0/0/0/**3**, 0.7/7.8/3.6/22.3; Q015 0/0/0/0, 0.7/8.0/3.7/17.7.
  - Verdict: no single policy wins. Exported Q015 (`results/policies/quad5_Q015`) as the middle option: vs Q003 it trades ~0.5-0.8 cm dr and 3 cm heavy/weak offset for 0.3% instead of 3-13% crashes at 75 ms. Pick by measured real latency: < 50 ms Q003, 50-75 ms Q015, > 75 ms Q005. Q014 not used (MuJoCo worst 3/20).
  - Seed check of the exported middle recipe (Q016-Q017, seeds 3-4; 2026-11-03): dr 5.8 / 5.7 cm, worst 0.2 / 0.0%, 75 ms 0.1 / 0.4%, 100 ms 11.9 / 12.8% crashes, yaw 1.5 / 1.0 deg. With Q014-Q015 that is 4/4 seeds at 0.0-0.4% crashes at 75 ms and 5.7-6.0 cm dr, no yaw lock: the 45-70 ms policy is a recipe, not a lucky seed (unlike Q003 past 50 ms). Q015 stays the exported one.
  - Fallback above 95 ms (Q018-Q019: Q015 recipe, latency to 125 ms, seeds 1-2). Isaac: dr 7.3 / 7.4 cm, worst 2.0 / 0.6%, 100 ms 0.1 / 0.0%, 125 ms 0.8 / 0.8% crashes (Q005 at 125 ms: 4.3%, 17.7 cm). MuJoCo (20 eps; heavy_weak / worst / lat100 / lat125, lat100-125 scenarios added to sim2sim): Q018 0/0/0/0, 13.0/27.6/1.7/6.0 cm; Q019 0/0/0/1, 10.9/15.2/1.7/7.1; Q005 0/0/0/0, 10.1/18.8/5.5/12.2; Q015 0/0/3/18 crashes at lat100/125. Exported Q019 (better worst case in both sims) and added it to `run_quad auto` for 95-120 ms; Q005 keeps 70-95 ms (3 seeds, ~1 cm more precise in dr).
- [x] Real-mocap effects (2026-11-03): `env.mocap_real` adds a tag-mount attitude error (2 deg tilt, 3 deg yaw), dropped frames (pose and velocity frozen 20-80 ms, 3% per step) and EMA-correlated velocity noise; eval scenarios `mocap` / `mocap2` (1x / 2x). The exported policies already tolerate 2x with 0% crashes: dr -> mocap2 median Q003 5.1 -> 6.2 cm, Q015 5.8 -> 6.7, Q005 6.6 -> 7.6, Q019 7.4 -> 8.3; yaw 0.7-1.9 -> 3.4-3.7 deg, which is the unobservable mount yaw. Not a flight risk; the filler eval now includes mocap2.
- [x] Precision batch (Q020-Q025, filler queue): the Q015 recipe sits at 5.7-6.0 cm in dr, the PID at 2.4 cm in range. Q020 trains 2x longer; Q021/Q022 fine-tune Q015 with the sharp 5 cm term at 0.3 / 1.0 (Q004 used 1.0 from scratch and was fragile); Q023 trains with mocap_real 1.0 as the control. Gate: no worse than Q015 at 75 ms, worst and mocap2 crashes, yaw < 5 deg.
  - Q020 (2x longer): dr 5.4 cm (Q015 5.8), worst 6.6 cm / 0.1%, 75 ms 0.29% (same), 100 ms 8.4% (13%), yaw 2.1 deg. Small gain only.
  - Q021 (Q015 + pos-fine 0.3, 1000 iters): nominal 1.1 cm (1.5), dr 4.8 cm, worst 0.0% / 6.6 cm, 75 ms 0.1%, 100 ms 9.2%, mocap2 5.9 cm 0%, yaw 2.0 deg. Passes the gate. MuJoCo (20 eps): nominal / lat50 / heavy_weak / kicks_wind / worst / lat100 / lat125 = 0/0/0/0/0/2/19 crashes, 0.6/0.6/6.2/3.4/16.6/5.2/30.6 cm (Q015: heavy_weak 8.0, worst 17.7, lat100 3/20). Leading candidate; seed check Q024/Q025 (same fine-tune on Q016/Q017) queued.
  - Q022 (pos-fine 1.0): dr 4.5 cm, worst 4.8 cm, but yaw 11.6 deg everywhere: fails the gate. The strong term trades heading for position.
  - Q023 (trained with mocap_real 1.0): same as Q015 (dr 5.7 cm, mocap2 6.7 cm, 75 ms 0.39%): the policies already tolerate the mocap effects, training on them adds nothing.
  - Seed check of the 0.3 fine-tune: Q024 (on Q016) dr 5.8 -> 4.8 cm but yaw 1.5 -> 4.3 deg (5.7 worst); Q025 (on Q017) dr 5.7 -> 4.7 cm, yaw 0.9 deg, 100 ms 12.8 -> 6.0% crashes, but MuJoCo worst 1/20 crashes. So ~1 cm gain on 3/3 bases; the yaw cost varies with the base.
  - Verdict: exported Q021 (`results/policies/quad5_Q021`) as the 45-70 ms policy in place of Q015 (`run_quad auto`, pi_setup, BUILD_PLAN). It is the only one with 0/20 MuJoCo worst-corner crashes and yaw < 2 deg; full runtime in sim settles a 0.5 m goal step to 1.1 cm (Q015 1.7). Unit tests 6/6. Q015 stays in results/policies as the fallback.

## Testbeds

- Rotary pendulum (DIY NEMA17 + TMC2209 + AS5600 + Arduino Nano; ST STEVAL-EDUKIT01 reference)
  - [x] Sim env + SAC swing-up with latency (`rlsim/rotary_pendulum_env.py`) and real serial interface (`rlsim/rotary_pendulum_real_interface.py`)
  - [x] Firmware for our exact parts (`deploy/rotary_pendulum_fw`): upstream LowLevelServer vendored with two fixes (arm angle reported 2x off at 1/16 microstepping; velocity cap 5 -> 3.5 rad/s to match the sim). Compiles for the Nano (59% flash); host protocol tested against a fake rig. Power-on checks listed in its README.
  - [ ] Re-check the policy against our rig's dimensions once the CAD is fixed
- Cart-pole (belt-driven cart on an MGN12 400 mm rail, NEMA17 + GT2, limit switches)
  - [x] Sim twin with the rail length, belt drive (velocity/acceleration-commanded stepper), end stops (`rlsim/cartpole_rig_env.py`; the BOM's 610 mm closed belt limits travel to +-82 mm soft / +-98 mm switches, the rail alone would give +-147 mm: CP001 trains both)
  - [x] Swing-up + balance policy under latency, same recipe as the pendulum (CP003_rail; tare at rest, see CP004)
    - CP001 (no action history): 94-98% at 20 ms, 0% at 40 ms. CP002 (last 3 actions in the obs, 0-60 ms): rail 100% nominal / 76% randomized / 60% at 40 ms; the 610 mm belt track 42 / 38 / 44%.
    - Decision: use the whole rail. In the BOM, replace the 610 mm closed GT2 loop with about 1 m of open 6 mm GT2 belt plus a belt clamp on the cart. Done 2026-10-30: 2 m of open belt (Robodo Rs 170), ends clamped in the printed cart.
    - CP003: checkpoints picked on randomized episodes (CP002 failed with a 10% longer pole and with a -0.02 rad encoder zero), 5M steps -> rail: 100% nominal, 100% randomized, 100% at 40 ms, 80% at 60 ms, 100% at every single-factor extreme of the DR; 0% at +-0.05 rad encoder zero (610 mm belt: 80 / 68 / 60%). Deployable: `results/policies/cartpole_rig_CP003_rail.zip`.
    - CP004 (rail): encoder zero error +-0.05 rad (a tare taken while the pole still swings), the remaining gap -> no: still 0% at +-0.05 rad, and worse elsewhere (78% randomized, 0% with a 10% longer pole). A 0.05 rad zero error is not learnable by a memoryless policy: holding a 2.9 deg offset needs a steady 0.5 m/s^2, about a second of rail. Fixed in the procedure instead: `host.run` tares only after the pole has hung still for 2 s (the bearing friction then leaves < 0.001 rad). CP003 stays the deployable policy.
  - [x] Firmware + host interface (shares the pendulum's protocol): `deploy/cartpole_fw/` (soft limit = the sim's rule, switches, homing, host timeout; compiles at 62% flash; host passes against a fake Nano driving the sim, policy 10/10 through it). A 0.05 rad tare error halved CP002's success: widen the trained encoder-zero range
- SO-101 arm pair
  - [x] Sim env + pick-and-place work (`rlsim/so101_env.py`, `so101_pickplace_env.py`)
  - [x] Decide the first real task (LeRobot teleop data + ACT, or RL reach) and a runtime path. Decided 2026-10-28:
    - First real task: teleoperated demos plus ACT, "pick the cube, drop it in the bowl". The kit is a leader + follower pair, so teleop is native. This is LeRobot's best-trodden SO-101 path (about 50 demos, ACT trained in about an hour on the 5080). RL pick-place would need object state from vision and a calibrated gripper/contact model that the sim does not have yet.
    - Bring-up check first: a sim reach policy (`rlsim/so101_env.py`) sent as joint-position targets. It needs no camera and no object, and it tests the calibration, joint zero and sign conventions between `assets/so101` and the real servos. The STS3215s are position servos, so this is the arm's equivalent of the pendulum's power-on checks.
    - Runtime: the arm on the workstation's USB, LeRobot (`lerobot-record`, `lerobot-train --policy.type=act`, `lerobot-record --policy.path`) in its own Python 3.12 venv, because the main venv is 3.14. No Pi.
    - BOM gap: ACT needs cameras, and the testbed BOM has none. Add 2 USB webcams, 640x480 at 30 fps or better (one fixed front view, one on the wrist), about Rs 1,500 each.
  - [ ] On arrival: assemble + calibrate both arms (LeRobot `lerobot-calibrate`), the joint-convention check with the sim reach policy, then about 50 demos and ACT

## Pendulum tip-mass robustness (2026-11-03)

- Deployed WM8M with the tip disc varied (tip_mass_check, 20 swing-ups, no delay): 0 g 0%, 3 g 40%, 4 g 70%, 5 g 95%,
  6-9 g 100%, 11 g 90%, 12 g 10%. Latency-on robustness sweep (20 eps): upright 0.67 nominal, corners 0.49-0.54.
- Fine-tune 1 (WM8M + 2M steps, tip 5-12 g only): 4-5 g now 100%, 11-12 g 60/35%, nominal 0.79, but the low-gear /
  low-damping corner fell 0.49 -> 0.20 (best_model: corners 0.37-0.50). Rejected: it trades motor/friction robustness
  for tip range. WM8M stays deployed.
- Fine-tune 2 (same plus the usual mass/damping/gear DR, `--physics-dr`, from WM8M): best_model swings up 3 g 90%, 4 g 95%,
  5-9 g 100%, 11 g 90%, 12 g 85%, 13 g 35%. Latency-on sweep, 50 eps per corner (WM8M in brackets): 0.64 (0.45),
  nominal 0.81 (0.64), 0.45 (0.54), 0.63 (0.51), 0.58 (0.45); mean 0.62 vs 0.52, worst 0.45 both. final_model was
  worse (tips 60-90%). Exported best_model as `results/policies/rotary_pendulum_WM8M_tip.zip`, an alternative, not
  the default (it loses the strong-motor/high-damping corner); host.py `--policy` picks it. Fake-board host test 6/6.
  Choice on the rig by the weighed pendulum (tip_mass_check --measured), see the build plan.
