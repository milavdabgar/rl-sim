# quad5: RL flight control for the 5" lab quad (Darshan's SSIP drone)

A batched GPU simulator of the quad flying through Betaflight's acro mode, plus PPO training (rsl_rl), evaluation and ONNX export. The policy runs on the Pi Zero 2 W at 50 Hz. It sends collective thrust and body rates (CTBR) to the Kakute H7 over MSP; Betaflight's rate PID closes the inner loop. Pose comes from the lab's fixed-camera mocap.

| File | What it does |
|---|---|
| `params.py` | Nominal 5" model (0.60 kg, 2306.3 1700KV on 6S, commands capped at 2.5x hover) and the randomization ranges: mass ±15%, thrust map ±20%, rate loop 0.6–2x, motor lag, drag, 10–50 ms latency, stale mocap, wind, kicks. **All of them are estimates until the thrust/latency stand measures them.** |
| `env.py` | The simulator: 200 Hz physics, 50 Hz policy, 18-dim observation in the goal's yaw frame. Task: recover from a tilted, moving start, hold position and yaw, and follow goal steps every ~5 s. |
| `train.py` | `venv-isaac/bin/python -m rlsim.quad5.train --name Q001 --iters 1500` writes `runs/quad5/<name>/` (~9 min on the 5080 while it shares the GPU with Isaac). |
| `sim2sim_mujoco.py` | Independent check: flies the ONNX in MuJoCo with a per-motor plant (X mixer, 0–14 N saturation and lag per motor, prop drag torque for yaw) and a Betaflight-style 1 kHz rate PID in place of the training sim's first-order rate lag. |
| `eval.py` | Deterministic test: crash rate and position/yaw error in four scenarios (nominal, full randomization, worst corner, 75 ms latency). `--export` writes `.onnx` + `.json`. |

## Results

| Policy | Nominal | Randomized (wind, kicks, goal steps) | Worst corner (50 ms, -20% thrust, slow rate loop, +15% mass) | 75 ms latency (outside training) |
|---|---|---|---|---|
| Q001 (1500 iterations) | 0% crashes, 0.4 cm median error | 0% crashes, 5.5 cm | 1.4% crashes, 9.5 cm | 10% crashes, 13 cm |
| Q002 (3000 iterations, thrust-jitter penalty) | 0%, 0.8 cm | 0%, 5.7 cm | 0.8%, 10.5 cm | 5%, 11.7 cm |
| Q003 (Q002 + position-error integral input) | 0%, 0.6 cm | 0%, 5.2 cm | 0.6%, 7.3 cm | 3.2%, 9.1 cm |
| Q004 (Q003 + sharp 5 cm position reward) | 0.1%, 0.9 cm | 0%, 3.8 cm | 1.6%, 7.0 cm | 14%, 9.8 cm |

In the step response, a 0.5 m step in x and y plus 0.3 m in z settles in about 1 s with tilt peaks around 35°. Under randomization the thrust command is jittery; smoothing it is the next refinement.

MuJoCo per-motor check, Q001 (10 episodes of 10 s each):

| Nominal | 50 ms latency | +15% mass, -20% thrust | Kicks + wind | Worst (all of these + stale mocap + slow motors) |
|---|---|---|---|---|
| 0/10 crashes, 0.4 cm | 0/10, 0.5 cm | 0/10, 6.0 cm | 0/10, 4.0 cm | 2/10, 30 cm |

Rerun with 20 episodes per scenario:

| Policy | Nominal | 50 ms latency | +15% mass, -20% thrust | Kicks + wind | Worst |
|---|---|---|---|---|---|
| Q001 | 0/20, 0.4 cm | 0/20, 0.5 cm | 0/20, 6.0 cm | 0/20, 3.8 cm | 6/20, 33 cm |
| Q002 | 0/20, 0.8 cm | 0/20, 1.0 cm | 0/20, 7.5 cm | 0/20, 3.4 cm | 0/20, 28 cm |
| Q003 | 0/20, 0.7 cm | 0/20, 0.7 cm | 0/20, 5.1 cm | 0/20, 3.1 cm | 0/20, 15 cm |
| Q004 | 0/20, 0.9 cm | 0/20, 0.9 cm | 0/20, 4.4 cm | 0/20, 2.3 cm | 5/20, 19 cm |

Q003 is the best so far on every randomized test and is now the default (`results/policies/quad5_Q003`), but the integral did not remove the heavy/weak offset: after 20 s of hover it still sits 5.0 cm low (Q002: 7.5 cm), all in z. The reward is nearly flat at 5 cm (the narrowest position term has a 30 cm scale), so there is little to gain by trimming it out. Q004 added a sharp 5 cm position term (`--pos-fine 1.0`). It tightened the randomized median (3.8 cm) but became fragile (14% crashes at 75 ms, 5/20 in the MuJoCo worst corner, 3-5 deg yaw error) and the offset only dropped to 4.2 cm, so it is rejected and Q003 stays the default.

The heavy/weak case needs 1.44x the nominal hover thrust, the corner of the training ranges. On the real quad the (V/v_ref)^2 battery compensation plus a stand-measured thrust curve should leave about 5% thrust error, where the offset is about 1 cm. So we accept it for the first flights and fly inside the net, rather than spend more runs on it.

Q002 trades a few millimetres of nominal accuracy for half the crashes at 75 ms and none in the MuJoCo worst corner, so it replaced Q001 as the default.

So the policy doesn't depend on the idealized rate loop. The 6 cm offset with a heavy, weak quad is a steady-state error: the policy has no integral action and no memory, so it can't learn the true hover thrust. The planned fix is an integral-of-position-error input (Q003).

## PID baseline and the latency comparison

`pid_baseline.py` is a PX4-style cascaded controller in the same sim, ending where the policy ends: collective thrust plus body rates into Betaflight's rate loop. It runs position P → velocity PID → thrust vector → tilt-first attitude P. It sees the policy's noisy, possibly delayed observation and the nominal mass. Like PX4, it keeps a non-leaky velocity integrator in the world frame. The policy's leaky integral input left it 31 cm off under randomized wind and thrust error, so the integrator makes this the stronger baseline. Coupled SO(3) attitude control (Lee) tipped the quad over on large yaw errors (0.9% nominal crashes); tilt before yaw fixed that.

The gains come from a coordinate search: `pid` is tuned on the training distribution (`dr`), `pid robust` on `dr` + `worst`. Each cell is crash rate and median position error over the last 5 s of 1024 ten-second episodes (`results/quad5_pid_vs_policy.json`, `results/quad5_pid_robust_eval.json`). The 95th percentile is about 60 cm for every controller because of the 0.8 m goal steps, so it is left out.

| Fixed latency (dr otherwise) | 10 ms | 25 ms | 50 ms | 75 ms | 100 ms | 125 ms |
|---|---|---|---|---|---|---|
| Q003 policy | 0%, 4.9 cm | 0%, 5.0 cm | 0.2%, 5.7 cm | 3.2%, 9.1 cm | 34%, 15.6 cm | 82%, 23.9 cm |
| PID (tuned on dr) | 0%, 1.9 cm | 0%, 2.4 cm | 0.3%, 7.1 cm | 22%, 25.1 cm | 80%, 40.7 cm | 100% |
| PID robust (dr + worst) | 0%, 2.4 cm | 0%, 2.6 cm | 0%, 4.4 cm | 6.5%, 12.5 cm | 49%, 35.4 cm | 94%, 57.8 cm |

| Scenario | Q003 | PID | PID robust |
|---|---|---|---|
| Nominal | 0%, 0.6 cm | 0%, 0.3 cm | 0%, 0.4 cm |
| Randomized (dr) | 0%, 5.2 cm | 0%, 3.0 cm | 0%, 2.9 cm |
| Worst corner | 0.9%, 7.3 cm | 15%, 22.1 cm | 0.5%, 6.5 cm |

Inside the trained latency range (10–50 ms), a well-tuned PID is as safe as Q003 and about twice as precise, mostly because its integrator trims out the thrust and wind offsets that Q003 only half removes. Q003's edge is graceful degradation: beyond the range it crashes less and drifts less than either PID at 75 and 100 ms. A PID tuned for the nominal case loses it at 75 ms.

So the claim to test on the real quad is robustness to latency the controller was not tuned for, not hover precision. Two follow-ups would make the comparison sharper:
- give the policy a non-leaky integral, to close the precision gap;
- train with latency up to 100 ms, to see whether the edge grows.

### Q005: non-leaky integral and latency up to 100 ms

Q005 is Q003 with two changes: a non-leaky integral input (leak 1.0, clamp 1 m·s) and training latency of 10–100 ms instead of 10–50 ms (`--integral --int-leak 1.0 --int-clamp 1.0 --lat-max 0.1`, 3000 iterations, 20 min). For a fair comparison, a third PID was tuned on `dr` + 100 ms latency. Results are in `results/quad5_Q005_vs_pid_robust.json` and `results/quad5_pid_lat100_eval.json`.

| Fixed latency (dr otherwise) | 25 ms | 50 ms | 75 ms | 100 ms | 125 ms |
|---|---|---|---|---|---|
| Q003 | 0%, 5.0 cm | 0.2%, 5.7 cm | 3.2%, 9.1 cm | 34%, 15.6 cm | 82%, 23.9 cm |
| Q005 | 0%, 6.7 cm | 0%, 6.8 cm | 0%, 7.6 cm | 0.1%, 10.3 cm | 5.2%, 17.6 cm |
| PID robust (dr + worst) | 0%, 2.6 cm | 0%, 4.4 cm | 6.5%, 12.5 cm | 49%, 35.4 cm | 94%, 57.8 cm |
| PID tuned for 100 ms (dr + lat100) | 0%, 7.7 cm | 0%, 7.9 cm | 0%, 8.5 cm | 0.5%, 10.4 cm | 7.8%, 17.7 cm |

In the worst corner, Q005 scores 0.3% crashes and 9.0 cm, against 3.0% and 15.8 cm for the 100 ms PID.

Training for latency widened the margin a lot: at 100 ms, Q005 crashes 0.1% of the time, against 34% for Q003. But a PID tuned for the same latency nearly matches it there. Q005 still wins on the randomized and worst cases. The non-leaky integral did not close the precision gap: training for more latency made the policy more conservative, and that cost more than the integral gained.

So each controller is good at one thing. A precision-tuned PID is best when latency is known and small. The policies are a little better at the robust end of the trade-off, not a lot. On the real quad:
- if the stand and camera checks measure a total latency under 50 ms, fly Q003 (default);
- if the latency is higher or uncertain, fly Q005 (`results/policies/quad5_Q005`).
