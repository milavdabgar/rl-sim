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
