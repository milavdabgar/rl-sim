# Buying guide: four SSIP grants, step by step

GP Palanpur RL Lab, 2026-11-06. Built from the per-project BOM (`BOM_final_2026-10-30.csv`, unchanged; prices and stock from the 30 Oct check: re-check on the order day). Rule: each team spends only its own grant; a team may buy parts that another SSIP project uses. About 10% of each grant is kept for price changes and failures.

## Summary

| Team | Grant | Planned purchases | Kept (price changes, failures) |
|------------------------|--------|--------------|--------------|
| Bhavin: control testbeds | Rs 1,16,000 | Rs 1,06,219 (92%) | Rs 9,781 (8%) |
| Darshan: motion capture and multi-robot platform | Rs 2,10,500 | Rs 1,96,522 (93%) | Rs 13,978 (7%) |
| Amir: humanoid legs | Rs 2,15,000 | Rs 1,90,981 (89%) | Rs 24,019 (11%) |
| Neel: humanoid upper body | Rs 1,55,300 | Rs 1,40,689 (91%) | Rs 14,611 (9%) |
| **All four** | **Rs 6,96,800** | **Rs 6,34,411** | **Rs 62,389** |

## Before ordering

1. Printing: ask the alumni which printers he has and quote per batch (filament + machine time). Any Bambu Lab with a 256 mm bed (A1, P1S, P2S, X1C, H2 series) prints every part; the A1 mini (180 mm) is too small for the largest humanoid parts (~200 mm). An enclosed one (P1S, P2S, X1C, H2) is better for PETG gearbox parts.
2. Re-run the live price/stock check for the step's lines (element14 drivers and Robu D8108s move most).
3. One shared ledger: date, team grant, item, amount, which project uses it.

## Step 1 (week 1): the cheap first proofs

Pendulum rig, the two-joint actuator bench and its power, first fit-test prints. These decide the rest: the pendulum proves the sim-to-real path, the bench measures the humanoid's real torque, heat and backlash.

| Grant | Item | Amount | Store (L1) |
|--|------------------------------------------|---------|--------------|
| B | Arduino Nano (compatible) x2 | Rs 410 | Quartz Components |
| B | NEMA17 stepper motor x2 | Rs 1,269 | Robokits |
| B | TMC2209 stepper driver x2 | Rs 895 | Robu (Two Trees) |
| B | AS5600 magnetic encoder x2 | Rs 349 | Voltomni |
| B | 608ZZ bearing x6 | Rs 145 | Voltomni |
| B | 5mm-8mm flexible shaft coupling x2 | Rs 471 | Voltomni |
| B | 12V 5A SMPS x2 | Rs 876 | Quartz Components |
| B | M3 fastener assortment kit x1 | Rs 302 | Quartz Components |
| B | ST STEVAL-EDUKIT01 rotary inverted pendulum kit (reference rig) x1 | Rs 20,350 | Mouser India |
| B | Actuator bench: 2 D8108 joint kits (motor, B-G431B driver, AS5600, bearing set); the 2 joints later go on the legs | Rs 36,939 | Robu / element14 / bearings as in Amir's BOM |
| B | USB-CAN adapter for the bench | Rs 2,086 | Robu |
| D | 3D printing, batch 1: fit-test coupons (bearing seats, insert holes, pendulum tip pocket) | Rs 3,000 | alumni / vendor |
| A | M3 brass heat-set inserts (pack of 10) x360 | Rs 1,548 | Quartz Components |
| A | M3 fastener assortment kit x3 | Rs 756 | Quartz Components |
| A | 6 mm steel dowel pins, pack of 10 (output rollers) x20 | Rs 395 | ThinkRobotics |
| A | 24V 10A 240W SMPS x1 (bench power) | Rs 885 | Robodo |
| A | 5 kg load cell + HX711 + Arduino Nano x1 | Rs 247 | Voltomni |
| | **Step total** | **Rs 70,923** | |

## Step 2 (weeks 1-2): drone, motion capture, cart-pole, SO-101

Low-risk, well-understood parts. The drone can fly by hand while the cameras are calibrated.

| Grant | Item | Amount | Store (L1) |
|--|------------------------------------------|---------|--------------|
| B | MGN12 400mm linear rail + block x1 | Rs 1,481 | Robokits |
| B | GT2 open timing belt, 6 mm (2 m length) x1 | Rs 237 | Voltomni |
| B | GT2 20T 5mm pulley x2 | Rs 86 | Robocraze |
| B | 2020 V-slot profile 1 m x2 | Rs 1,127 | Robokits |
| B | Limit switch (cart end stops) x4 | Rs 60 | Robocraze |
| B | SO-101 arm kit (leader+follower) x1 | Rs 30,000 | ThinkRobotics |
| B | Logitech C270 USB webcam (720p 30 fps) x2 | Rs 4,298 | Computech Store |
| D | Holybro Kakute H7 v1.3 (STM32H743; PX4 / ArduPilot / Betaflight) x2 | Rs 22,206 | IoTCart |
| D | AIKON AK32PIN V2 35A 6S 4-in-1 32-bit ESC (bidirectional DShot RPM telemetry) x2 | Rs 9,688 | RC Mumbai |
| D | T-Motor Slatts 2306.3 1700KV (6S) x8 + 1 spare | Rs 17,241 | RC Mumbai |
| D | 5" carbon frame (Mini Long Range Ultralight) + printed prop guards (lab P1S) x2 | Rs 5,898 | RC Mumbai |
| D | HQ Durable 5x4.8x3 props (2CW+2CCW) x6 | Rs 1,344 | RC Mumbai |
| D | 6S 1300 mAh 120-160C LiPo x4 | Rs 13,698 | Anubis RC (Tattu R-Line V6 160C) |
| D | LiPo balance charger (2-6S) x1 | Rs 1,719 | Quartz Components |
| D | XT60 current sensor x1 | Rs 709 | Voltomni |
| D | RadioMaster Pocket (ExpressLRS) x1 | Rs 8,050 | Anubis RC (ELRS, charcoal) |
| D | RadioMaster XR1 Nano ELRS receiver x2 | Rs 3,249 | Anubis RC |
| D | Raspberry Pi Zero 2 W x2 | Rs 4,058 | element14 India |
| D | OV9281 1MP mono global-shutter USB camera (120 fps at 1280x720, M12 lens) x4 | Rs 13,400 | ThinkRobotics |
| D | M12 2.8 mm board lens (~69 deg horizontal FOV on the OV9281) x4 | Rs 3,132 | Amazon.in (CALANDIS) |
| D | Camera light stand, 9 ft aluminium (1/4" screw); AprilTags printed in-house x4 | Rs 2,396 | Amazon.in (Digitek DLS-9FT) |
| D | Thrust/latency stand: 5 kg load cell, HX711, optical RPM sensor x1 | Rs 350 | Quartz / Robocraze |
| D | Nylon net 6x10 ft, 30-ply (4 panels = indoor flight cage) x4 | Rs 1,212 | Amazon.in (Essoti) |
| D | XT60 pairs + 14 AWG silicone wire x1 | Rs 554 | Quartz Components |
| D | 3D printing, batch 2: pendulum, cart-pole, drone guards and mounts (~1 kg) | Rs 7,000 | alumni / vendor |
| | **Step total** | **Rs 1,53,193** | |

## Step 3 (week 2): humanoid computer and CAN

The Pi 5 and USB-CAN run the bench joints first, so the runtime is tested before the rest of the robot.

| Grant | Item | Amount | Store (L1) |
|--|------------------------------------------|---------|--------------|
| N | Raspberry Pi 5 8 GB (onboard computer) x1 | Rs 18,042 | The Engineer Store |
| N | Raspberry Pi 5 active cooler x1 | Rs 452 | Quartz Components |
| N | USB-CAN adapter (arm bus + spare) x2 | Rs 4,172 | Robu |
| N | USB 3.0 hub, 4-port x2 | Rs 470 | Sharvi |
| | **Step total** | **Rs 23,136** | |

## Step 4 (after Gate A, ~week 3-5): the humanoid

Gate A = the bench joints reach the policy's 5 N.m at 20 A without overheating. If yes, buy the legs and arms as listed. If not, the two Gate A lines turn into D8108 hip-pitch joints.

| Grant | Item | Amount | Store (L1) |
|--|------------------------------------------|---------|--------------|
| D | 3D printing, batch 3: humanoid gearboxes and links (~4 kg + ~2 kg re-prints) | Rs 35,000 | alumni / vendor |
| D | Gate A decision: 2 D8108 motors for the humanoid's hip pitch (if the bench shows the 5010 is short), else 2 spare D8108s for the 6 D8108 joints | Rs 18,478 | Robu |
| A | Pro-Range D8108 100KV motor: 2 knee/ankle pitch + 1 spare (the bench brings the other 2) | Rs 27,717 | Robu |
| A | 5010 360KV motor (hips + ankle roll) x8 + 1 spare | Rs 12,915 | Robodo |
| A | ST B-G431B-ESC1 FOC driver (CAN) x12 + 1 spare | Rs 57,127 | element14 India |
| A | AS5600 magnetic encoder x13 | Rs 1,852 | Sharvi |
| A | BNO085 9-DOF IMU x1 | Rs 2,089 | Robocraze |
| A | USB-CAN adapter (leg bus + bench) x2 | Rs 4,172 | Robu |
| A | MR106ZZ 6x10x3 (Quartz singles, 81 in stock) (less the 2 bench joints) x81 | Rs 3,482 | Quartz Components |
| A | MR106ZZ 6x10x3 (10-packs, remainder) (less the 2 bench joints) x90 | Rs 4,291 | Voltomni |
| A | 6701 12x18x4 (less the 2 bench joints) x30 | Rs 3,310 | Amazon.in (10-pack) |
| A | 6811ZZ 55x72x9 (D8108 joints) (less the 2 bench joints) x10 | Rs 12,675 | IndustryBuying |
| A | 6809ZZ 45x58x7 (5010 joints) x18 | Rs 11,700 | Amazon.in (generic, not NSK) |
| A | 6803ZZ 17x26x5 (leg pitch linkages) x6 | Rs 650 | Amazon.in (XERFU 10-pack, not NSK) |
| A | 24V 10A 240W SMPS x1 (second, tethered trials) | Rs 885 | Robodo |
| A | 6S 5200 mAh 35C LiPo (robot battery, Orange) x1 | Rs 6,819 | Robu |
| A | LiPo balance charger x1 | Rs 1,719 | Quartz Components |
| A | Emergency stop button (22 mm) x1 | Rs 117 | Quartz Components |
| A | XT60 pairs + 14 AWG silicone wire x1 | Rs 728 | Quartz Components |
| A | 4040 aluminium T-slot profile (1 m) x6 | Rs 8,037 | Robokits (black) |
| A | T-nuts (pack of 10) x4 | Rs 575 | ThinkRobotics |
| A | Gate A decision: bearings for 2 D8108 hip-pitch joints if the bench shows the 5010 is short; else 2 more spare joint bearing sets | Rs 9,400 | as in the BOM |
| N | Pro-Range D8108 100KV motor (shoulder pitch) x2 | Rs 18,478 | Robu |
| N | 5010 360KV motor (shoulder roll/yaw, elbow) x8 + 1 spare | Rs 12,915 | Robodo |
| N | ST B-G431B-ESC1 FOC driver (CAN) x10 | Rs 43,944 | element14 India |
| N | AS5600 magnetic encoder x11 | Rs 1,580 | Sharvi |
| N | MR106ZZ 6x10x3 (10-packs) x140 | Rs 9,289 | Voltomni |
| N | 6701 12x18x4 x20 | Rs 3,080 | Amazon.in (10-pack) |
| N | 6811ZZ 55x72x9 (shoulder pitch) x4 | Rs 7,076 | IndustryBuying |
| N | 6809ZZ 45x58x7 (5010 arm joints) x16 | Rs 10,400 | Amazon.in (generic, not NSK) |
| N | Metal gripper claw (MG995/MG996 size) x2 | Rs 870 | Robodo |
| N | MG996R metal-gear servo x2 | Rs 445 | Voltomni |
| N | 2020 V-slot profile 1 m x2 | Rs 1,127 | Robokits |
| N | 2020 cast corner bracket (pack of 4) x24 | Rs 1,434 | Robu (EasyMech) |
| N | M5 drop-in T-nut (pack of 10) x3 | Rs 375 | Robocraze |
| N | 24V/12V-to-5V 5A converter (XY-3606) x2 | Rs 278 | Robocraze |
| N | 100V/50A volt-amp meter x1 | Rs 211 | Zbotic |
| N | ACS712 20A current sensor x1 | Rs 121 | Quartz Components (30A) |
| N | M3 brass heat-set inserts (pack of 10) x240 | Rs 1,032 | Quartz Components |
| N | M3 fastener assortment kit x2 | Rs 504 | Quartz Components |
| | **Step total** | **Rs 3,36,898** | |

## Step 5 (after the first trials): spares that the trials show are needed

Bought once the first runs show what breaks. Each line is a part the project uses, not a tool.

| Grant | Item | Amount | Store (L1) |
|--|------------------------------------------|---------|--------------|
| B | 2 spare STS3215 C018 12 V servos (SO-101 follower) | Rs 4,838 | Evelta |
| D | Spare Kakute H7 flight controller | Rs 11,103 | IoTCart |
| D | Spare AIKON 35A 4-in-1 ESC | Rs 4,844 | RC Mumbai |
| D | 2 more 6S 1300 mAh LiPos (4 flights a session -> 6) | Rs 6,849 | Anubis RC |
| D | 6 more prop sets | Rs 1,344 | RC Mumbai |
| A | Second 6S 5200 mAh robot LiPo (trials without waiting for a charge) | Rs 6,819 | Robu |
| A | 2 spare 5010 360KV motors | Rs 2,870 | Robodo |
| A | Spare bearing sets: 1 D8108 joint + 1 5010 joint | Rs 7,200 | as in the BOM |
| N | Spare B-G431B-ESC1 driver for the arm bus | Rs 4,394 | element14 India |
| | **Step total** | **Rs 50,261** | |

## Per grant

### Bhavin: control testbeds: Rs 1,16,000

| Step | Planned |
|---|---|
| 1 | Rs 64,092 |
| 2 | Rs 37,289 |
| 5 | Rs 4,838 |
| kept | Rs 9,781 |

### Darshan: motion capture and multi-robot platform: Rs 2,10,500

| Step | Planned |
|---|---|
| 1 | Rs 3,000 |
| 2 | Rs 1,15,904 |
| 4 | Rs 53,478 |
| 5 | Rs 24,140 |
| kept | Rs 13,978 |

### Amir: humanoid legs: Rs 2,15,000

| Step | Planned |
|---|---|
| 1 | Rs 3,831 |
| 4 | Rs 1,70,261 |
| 5 | Rs 16,889 |
| kept | Rs 24,019 |

### Neel: humanoid upper body: Rs 1,55,300

| Step | Planned |
|---|---|
| 3 | Rs 23,136 |
| 4 | Rs 1,13,159 |
| 5 | Rs 4,394 |
| kept | Rs 14,611 |

Key: B = Bhavin, D = Darshan, A = Amir, N = Neel. Bearing sets per joint are estimates from the BOM's bearing lines (D8108 joint ~Rs 4,700, 5010 joint ~Rs 2,500). Printing amounts are estimates until the alumni quotes.
