# Build plan: 5" drone and rotary pendulum (2026-11-02)

Nothing is bought by Claude. "Have" below means "in the repo or confirmed by Milav"; so far no record says any drone or
pendulum part has arrived (the only receipts in the repo are Neel's humanoid bearings and motors), so every hardware
line is "to confirm". Prices are the 2026-10-30 BOM (`planning/bom-india/BOM_final.md`).

## What is ready in software (both rigs)

| Piece | Drone | Pendulum |
|---|---|---|
| Trained policies | Q003 (latency 10-50 ms), Q048 (to 70 ms; replaced Q021 on 2026-11-08, also trained on moving goals), Q005 (to 100 ms), Q027 (to 125 ms; Q019 fine-tuned), all exported to `results/policies/quad5_*.onnx` and flown through the full runtime in the MuJoCo plant | 8M world-model SAC, `results/policies/rotary_pendulum_WM8M*.{zip,pt}` |
| Firmware | Betaflight 4.5 (stock); settings in `deploy/quad5_runtime/README.md`, sign/unit check done on SITL | `deploy/rotary_pendulum_fw/LowLevelServer` (compiles, 59% flash) |
| Runtime | `deploy/quad5_runtime/run_quad.py`; `run_quad auto --stand stand_fit.json` picks the policy by measured latency (new) | `deploy/rotary_pendulum_fw/host.py` `check` / `run` (new); 6/6 swing-ups through a fake board, same as the sim |
| Measurement | stand: `deploy/quad5_stand` (thrust curve, dead time, motor lag); cameras: `deploy/lab_mocap` | power-on checks in the firmware README; host prints the loop period |
| Ready to use (2026-11-03) | `deploy/quad5_runtime/betaflight_cli.txt` (whole FC setup, checked on SITL; only the two UART numbers to fill in); `pi_setup.sh` (copies the runtime + 4 policies to the Pi, sets up its UART and Python; the copied set passes the tests and flies in sim); `calibrate board` now also prints the quad's 12 cm tag | `tip_mass_check.py` (does a weighed pendulum still work? see Tip mass below); `BUILD.md` (wiring diagram, print table, the layer-21 pause) |
| Checklists | `deploy/quad5_runtime/FIRST_FLIGHT.md` (printable: setup, handover, abort rules). `run_quad` now takes control only when it sees the OVERRIDE switch on, holding the pose at that moment (it used to latch the pose at program start, and faulted on the first tick with no battery reading yet); checked on SITL | |

## Drone (Darshan): 5" quad, Kakute H7 + Betaflight, Pi Zero 2 W, fixed-camera mocap

### Parts

| Item (BOM) | Qty | Est. Rs | Status |
|---|---|---|---|
| Kakute H7 v1.3 | 2 | 22,206 | to confirm |
| AIKON AK32PIN 35A 6S 4-in-1 ESC | 2 | 9,688 | to confirm |
| T-Motor 2306.3 1700KV | 8 + 1 | 17,241 | to confirm |
| 5" carbon frame + printed guards | 2 | 5,898 | to confirm |
| 5x4.8x3 props | 6 sets | 1,344 | to confirm |
| 6S 1300 mAh LiPo | 4 | 13,698 | to confirm |
| Balance charger | 1 | 1,719 | to confirm |
| XT60 current sensor | 1 | 709 | to confirm |
| RadioMaster Pocket ELRS + XR1 receivers | 1 + 2 | 11,299 | to confirm |
| **Raspberry Pi Zero 2 W** | 2 | 4,058 | **back-order on 2026-10-30, blocks the flights** |
| OV9281 cameras + 2.8 mm lenses + light stands | 3 each | 10,131 | to confirm |
| Stand: 5 kg load cell, HX711, optical RPM sensor | 1 | 350 | to confirm |
| Net, 4 panels | 4 | 1,212 | to confirm |
| XT60 pairs + 14 AWG wire | 1 | 554 | to confirm |

Needed but not in the BOM (small; Milav to decide, nothing is bought here):
- 2 microSD cards (16 GB+, class 10) for the Pis, and a micro-USB OTG cable for setup.
- A third Arduino Nano for the stand's HX711 (the BOM's two go to the pendulum and the cart-pole), or borrow the cart-pole's until that rig is built.
- A heavy base or bench clamp for the load cell (10 kg+), and a plate to bolt the quad to the cell.
- AprilTag plate: 12 cm tag (`calibrate board` writes `quad_tag_0.png`; print at 100%, the black square must measure 120 mm), on a light foam board on top of the quad (deploy/lab_mocap found 8 cm too small).
- LiPo safety bag, a tether line for the first flight, soldering supplies (iron, solder, flux, heat-shrink) if the lab has none.
- Optional, team decision still open: a 4th camera + stand (Rs 7,597) takes the mocap worst case from 2.9 cm to 2.5 mm.

### Assembly

1. Frame: arms, motors (check each spins freely), 4-in-1 ESC on the bottom stack, Kakute H7 above it on soft mounts, XT60 pigtail with the current sensor.
2. ELRS receiver on an FC UART (CRSF), antenna clear of carbon. Pi Zero 2 W on top: its UART (GPIO14/15) to a free FC UART (TX-RX crossed, common GND), powered from the FC's 5 V pad (check that pad's current rating covers the Pi's ~0.5 A peak).
3. Tag plate on top, centred over the CG; weigh the whole quad with battery, Pi, plate and guards (the stand and the sim need the all-up mass).
4. Props off until the stand step.

### Firmware

1. Betaflight 4.5 (target KAKUTEH7) on the Kakute H7 (the SITL check ran on 4.5-maintenance; rerun `sitl_check.py` if another version is used).
2. Configurator: board alignment (the 3D model follows the board), motor order and directions in the Motors tab, ELRS bind, AUX1 = arm, AUX2 = MSP OVERRIDE.
3. Paste `deploy/quad5_runtime/betaflight_cli.txt` into the CLI tab (set the two `serial` lines to the UARTs actually wired). It holds the settings from `deploy/quad5_runtime/README.md` (acro + airmode, ACTUAL rates 340/170 deg/s with expo 0, `msp_override_channels_mask = 15`, MSP on the Pi's UART at 921600) plus the stand's (`dshot_bidir = ON`, `motor_poles = 14`, `throttle_limit_type = SCALE`, `throttle_limit_percent = 55`).
4. Pi: flash Raspberry Pi OS Lite 64-bit (SSH on, hostname `quadpi`), then `deploy/quad5_runtime/pi_setup.sh push pi@quadpi.local` from the PC and `~/quad/deploy/quad5_runtime/pi_setup.sh pi` on the Pi (UART on the PL011 with Bluetooth and the serial console off, venv with numpy/onnxruntime/pyserial/mujoco, prints the policy's inference time).

### Sim-to-real steps

1. **Stand** (`deploy/quad5_stand/README.md`): calibrate the load cell, run the sweep + 40 steps, fit. Repeat with the final `throttle_limit_percent` and once at 3.7 V/cell. Gives the thrust curve, motor lag and the throttle -> motor dead time. Until the Pi arrives, the thrust curve can be measured from the PC through the FC's USB port (`log_stand run --fc /dev/ttyACM0 ...`; Betaflight answers MSP on USB by default); the dead time must be re-measured through the Pi, because that is the path the policy uses.
2. **Cameras** (`deploy/lab_mocap/README.md`): print the board and floor tags, intrinsics per camera, extrinsics from the floor tags, then check against taped floor marks and measure capture-to-send latency.
3. **Latency and policy:** re-fit with `fit_stand.py ... --mocap-latency <measured s>`. `stand_fit.json` then holds the total latency, and `run_quad auto --stand stand_fit.json` picks:

   | Measured total latency | Policy | Why |
   |---|---|---|
   | up to 45 ms | Q003 | most precise (5.0 cm median with randomized physics) |
   | 45-70 ms | Q048 | 0 crashes at 75 ms (Q003 3-13%), 4.7 cm dr (Q003 5.0); MuJoCo 0/20 at 100 ms; follows a figure-8 within 5.7 cm (replaced Q021 2026-11-08) |
   | 70-95 ms | Q005 | 0.1% crashes at 100 ms |
   | 95-120 ms | Q027 | 0.7% crashes at 125 ms (Q005 4.3%), 0/20 in every MuJoCo test; 6.5 cm dr |
   | above 120 ms | none | cut the latency or retrain |

   If the fit warns that mass or motor lag fall outside the trained ranges, patch `params.py` (`--write-params`) and retrain before flying.
4. **First flight** (`deploy/quad5_runtime/FIRST_FLIGHT.md`): in the net, tethered. Pilot takes off by hand in acro, hovers at ~1 m, flips MSP override; a hand on the switch the whole time. Hold first, then small `goto` steps.

### What Milav (or the team) does by hand

Order/confirm parts; solder the ESC, motors, XT60, receiver and Pi UART; flash Betaflight and do the configurator checks; bind the radio; build the stand base; weigh the quad; mount and calibrate the cameras and tape floor marks; charge and handle LiPos; fly (an experienced pilot on the switch).

## Rotary pendulum: NEMA17 + TMC2209 + AS5600 + Arduino Nano

The sim's geometry, masses and friction come from the open design it is modelled on (ferrolho/rotary-inverted-pendulum,
STLs in `references/rotary-inverted-pendulum/meshes`). Printing those parts unchanged is what makes the policy valid,
so the plan is to build that design, not a new CAD.

### Parts

| Item (BOM) | Qty | Est. Rs | Status |
|---|---|---|---|
| Arduino Nano | 2 (1 per rig) | 410 | to confirm (the L1 listing ships without a USB cable) |
| NEMA17 | 2 | 1,269 | to confirm |
| TMC2209 | 2 | 895 | to confirm |
| AS5600 (with its diametric magnet) | 2 | 349 | to confirm |
| 608ZZ bearings | 6 | 145 | to confirm (one per pendulum; shielded ZZ, not RS) |
| 12 V 5 A SMPS | 2 | 876 | to confirm |
| PLA+ 1 kg, M3 kit | 2, 1 | 1,802 | to confirm |
| Bambu P1S printer | 1 | 43,499 | to confirm |
| 5-8 mm couplings | 2 | 471 | not needed for this design (the arm presses onto the motor shaft); keep for the cart-pole |
| ST STEVAL-EDUKIT01 (reference rig) | 1 | 20,350 | to confirm |

Needed but not in the BOM (all small): 5.5x2.1 mm barrel jack, a rocker switch, 100 nF ceramic + 100 uF/25 V electrolytic
caps, a 40x60 mm protoboard, female header strips, thin hookup wire, a USB cable for the Nano, an optional NEMA17 stick-on
heatsink, and a **tip mass** (below).

Two differences from the reference design to resolve:
- **Tip mass.** The reference seals a UK 2p coin (7.12 g, 25.91 x 2.03 mm) in a pocket centred 64 mm from the pivot (measured on `pendulum.stl`: pocket 26 mm across, 2 mm deep). With it the pendulum is 14 g with its COM at 51 mm, what the sim assumes. Sim check (`deploy/rotary_pendulum_fw/tip_mass_check.py`, deployed policy, 20 swing-ups each):

  | Disc in the pocket | Pendulum | COM | Swing-up and hold |
  |---|---|---|---|
  | none | 6.9 g | 38 mm | 0% |
  | 3 g | 9.9 g | 46 mm | 40% |
  | 5 g | 11.9 g | 49 mm | 95% |
  | 6-9 g | 12.9-15.9 g | 50-53 mm | 95-100% |
  | 11 g | 17.9 g | 54 mm | 90% |

  So any disc of **6-9 g** that fits a 26 mm x 2 mm pocket works with the deployed policy (a 25 mm x 2 mm mild-steel disc is about 7.7 g). Do not skip it: an empty pocket never balances.

  A second policy, `results/policies/rotary_pendulum_WM8M_tip.zip` (WM8M fine-tuned for a 3-12 g disc together with the usual mass/damping/gear randomization), swings up 85-100% from **3 to 12 g** (100% at 5-9 g). With control delay on (50 episodes per physics corner) it is upright 0.62 of the time on average vs WM8M's 0.52, equal in the worst corner (0.45), but lower in the strong-motor/high-damping corner (0.45 vs 0.54), so it does not replace WM8M outright.

  After printing, weigh the pendulum and find its balance point, then run `venv/bin/python -m deploy.rotary_pendulum_fw.tip_mass_check --measured <kg> <m>` for both policies (add `--policy results/policies/rotary_pendulum_WM8M_tip.zip` for the second). Use WM8M if it scores 100%, otherwise the tip policy (`host run --policy results/policies/rotary_pendulum_WM8M_tip.zip`). On the rig, if one fails to hold, try the other before anything else.
- **Motor.** The reference uses a short 17HS4023 (22 mm body, 1 A). The BOM's 4.2 kg-cm NEMA17 is probably a 40 mm body. From the STLs: the base is an open box 70 mm tall with an 83 mm square inside; the motor hangs face-up from the 12 mm motor plate, and the arm's bore is a 5 mm D (4.7 x 5.2 mm). The motor's face height is set by the plate, so a longer body only hangs lower, and 40 mm should clear the floor. What a longer body does take is the space under the motor where the Nano/TMC2209 protoboard sits: check that the protoboard fits beside the motor, and that the shaft is a 5 mm D-shaft long enough to reach the arm, before printing. The stepper is a position source, so the heavier rotor does not change the sim; start the TMC2209 Vref at the reference's 0.9 V and check the motor runs warm, never hot.

### Assembly

1. Print base, lid, motor plate, arm and pendulum (PLA/PETG, 0.2 mm layers, tree supports for base, lid and arm; pause at layer 21 on the pendulum and drop in the tip mass). The assembly is press-fit.
2. Motor into the plate, plate into the base; arm pressed onto the motor shaft (zero it pointing straight out, so the +-125 deg software limit is symmetric).
3. 608 bearing in the arm tip, pendulum on it; it must swing freely for a long time. AS5600 facing the magnet on the pendulum shaft end, 1-2 mm gap.
4. Electronics on the protoboard per `deploy/rotary_pendulum_fw/README.md` (STEP D9, DIR D2, EN D5, AS5600 on A4/A5, MS1 = MS2 = HIGH for 1/16, Vref ~0.9 V, 12 V through the switch, caps on the 12 V rail). Route the encoder wires so +-135 deg of arm travel never pulls them.

### Firmware and sim-to-real steps

1. Flash `LowLevelServer` (arduino-cli commands in the firmware README).
2. Power-on checks 1-5 in that README: READY reply (magnet present), a quarter turn reads +-1.571 rad, tare then upright flips cos(theta) from -1 to +1, a positive action raises the arm angle (else flip `ACCEL_SIGN`), round-trip latency at 50 Hz.
3. `python -m deploy.rotary_pendulum_fw.host check`: live arm angle and theta, motor off.
4. Weigh the pendulum and measure its COM; re-check the policy in the sim if they differ (above).
5. `python -m deploy.rotary_pendulum_fw.host run --seconds 10 --log run1.csv`: waits for the pendulum to hang still, tares, swings up. The trained policy covers 0-40 ms of action delay; the host prints the real loop period.

### What Milav (or the team) does by hand

Confirm parts and the printer; source the tip mass; print and press-fit; solder the protoboard; set Vref with a multimeter; flash; do the power-on checks (they need eyes on the rig); weigh the pendulum; stand by the switch on the first runs.
