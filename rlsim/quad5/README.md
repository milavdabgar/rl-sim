# quad5: RL flight control for the 5" lab quad (Darshan's SSIP drone)

A batched GPU simulator of the quad flying through Betaflight's acro mode, plus PPO training (rsl_rl), evaluation and ONNX export. The policy runs on the Pi Zero 2 W at 50 Hz. It sends collective thrust and body rates (CTBR) to the Kakute H7 over MSP; Betaflight's rate PID closes the inner loop. Pose comes from the lab's fixed-camera mocap.

| File | What it does |
|---|---|
| `params.py` | Nominal 5" model (0.60 kg, 2306.3 1700KV on 6S, commands capped at 2.5x hover) and the randomization ranges: mass ±15%, thrust map ±20%, rate loop 0.6–2x, motor lag, drag, 10–50 ms latency, stale mocap, wind, kicks. **All of them are estimates until the thrust/latency stand measures them.** |
| `env.py` | The simulator: 200 Hz physics, 50 Hz policy, 18-dim observation in the goal's yaw frame. Task: recover from a tilted, moving start, hold position and yaw, and follow goal steps every ~5 s. |
| `train.py` | `venv-isaac/bin/python -m rlsim.quad5.train --name Q001 --iters 1500` writes `runs/quad5/<name>/` (~9 min on the 5080 while it shares the GPU with Isaac). |
| `eval.py` | Deterministic test: crash rate and position/yaw error in four scenarios (nominal, full randomization, worst corner, 75 ms latency). `--export` writes `.onnx` + `.json`. |

## Results

| Policy | Nominal | Randomized (wind, kicks, goal steps) | Worst corner (50 ms, -20% thrust, slow rate loop, +15% mass) | 75 ms latency (outside training) |
|---|---|---|---|---|
| Q001 (1500 iterations) | 0% crashes, 0.4 cm median error | 0% crashes, 5.5 cm | 1.4% crashes, 9.5 cm | 10% crashes, 13 cm |

In the step response, a 0.5 m step in x and y plus 0.3 m in z settles in about 1 s with tilt peaks around 35°. Under randomization the thrust command is jittery; smoothing it is the next refinement.
