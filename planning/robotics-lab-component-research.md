# GPP Robotics & RL Lab — Component Research (India sourcing)

Researched 2026-07-25/26, session with Claude (orchestrator). All prices
approximate, INR, subject to change — verify at time of purchase.

**PHD-PREP CONTEXT (2026-07-26):** Milav joins a PhD at SVNIT next year.
This portfolio is deliberate hands-on prep — the bar for every decision
below is "does this produce a real result/product/paper before then,"
not just "does this fit an institute grant." See `user_phd_svnit_prep`
memory.

## SUPERSEDED — read the 2026-07-26 section below instead

The "Decisions confirmed 2026-07-25" section further down (humanoid
staged as Phase 2, EC = dashboard) has been **explicitly overridden by
Milav on 2026-07-26**. Current, authoritative project structure:

## Current project structure (confirmed 2026-07-26)

Three projects, each capped at ₹2.5L, each its own SSIP application:

1. **Neel Joshi (ICT) — Humanoid.** Not staged/deferred anymore — this is
   the real deliverable this cycle. Team roster otherwise TBD-confirm
   (previously: Zeeshan Shaikh, Yuvaraj Rajput, Rehan Musla, Sem 5 ICT —
   carry forward unless told otherwise).
2. **Darshan (ICT) — Drone.** "Autonomous Drone Navigation via RL",
   research unchanged from the 2026-07-25 plan below. Team roster TBD.
3. **Aamir (EC) — Foundational hardware.** Builds the rotary pendulum +
   robotic arm + misc (previously assigned to the ICT group) — reframed
   as EC's natural fit (embedded/electronics work) and as shared
   infrastructure the other two projects can draw on. Team roster TBD.

**Still needed from Milav before the SSIP forms can be filled:** full team
rosters for Darshan's and Aamir's groups (beyond the named leader), and
for every student across all three teams: enrollment number, mobile,
email, and (for each team leader) bank account details for the passbook
field. Mentor name(s) also needed. None of this will be fabricated.

## Humanoid path decision (confirmed 2026-07-26)

Investigated two paths for "a proper humanoid":

- **HuggingFace LeRobot Humanoid** (~$2,500 parts, ~₹2,08,000): its own
  blog post describes it as an "early experimental platform" with "early
  locomotion experiments" and an "early sim-to-real **standing** policy"
  — not confirmed to reliably walk, no clean purchasable BOM (the
  `lerobot-humanoid-hardware` repo referenced doesn't resolve/exist under
  that name as of this check). Real risk of ending the grant cycle
  without a working robot.
- **Hiwonder AiNex** (hiwonder.com/products/ainex): $729.99 for the
  Standard kit (24 DOF), proven commercial product — already walks,
  climbs stairs, has vision + IMU out of the box. 24 intelligent serial
  bus servos (HX-35H/HX-35HM), Raspberry Pi 5, 120° HD camera, 3-axis
  IMU, 11.1V 3500mAh LiPo. Ships from China; India not in free-shipping
  list, so duties/GST apply on top.

**Decision: go with AiNex as the proven hardware baseline, and put the
budget headroom this frees up into the actual RL research** (compute,
sensors, experiments) rather than into de-risking a robot that might not
walk. This is the safer bet for "produce a real result before the PhD."

### Project 1 (Neel Joshi) — Humanoid RL research budget

| Item | Price (₹) | Source |
|---|---|---|
| Hiwonder AiNex, Standard kit (24 DOF, Pi 5, camera, IMU, battery) | ~90,000 landed (729.99 USD + est. duties/GST) | [hiwonder.com/products/ainex](https://www.hiwonder.com/products/ainex) |
| NVIDIA Jetson Orin Nano Super Dev Kit (onboard RL-inference upgrade over stock Pi 5) | ~35,000 | [ElectroPi](https://www.electropi.in/nvidia-jetson-orin-nano-super-developer-kit) |
| Intel RealSense D435i depth camera (better perception than stock HD cam for RL research) | ~39,500 | [IndiaMART](https://www.indiamart.com/proddetail/intel-realsense-depth-camera-d435i-2853627198648.html) |
| Spares, cables, tools, contingency | ~25,000 | |
| **Total** | **~1,90,000** | within ₹2.5L, ~₹60k margin |

**Research framing that actually matters here:** the physical robot
already walks — the SSIP-fundable contribution is the RL work on top of
it (custom gaits, whole-body coordination, sim-to-real transfer of a
policy trained in rl-sim's Humanoid-v5/HumanoidStandup-v5 work onto the
real AiNex). That's the part with a real paper/patent in it, not the
hardware assembly.

## Decisions confirmed with Milav (2026-07-25) — SUPERSEDED, see above

## Core insight

The SO-100/SO-101 arm (already in rl-sim's roadmap, Stage 2) and
HuggingFace's open-source **LeRobot Humanoid** (~$2,500 in parts,
huggingface.co/blog/VirgileBatto/lerobot-humanoid) both use the **same
Feetech STS3215/STS3250 servo family**. Pendulum → arm → humanoid is one
continuous actuator/software lineage, not three unrelated builds.
`rlsim/domain_randomization.py` and `rlsim/control_bridge.py` were already
written generically for exactly this reuse.

---

## Project 3 (Aamir, EC) — "Foundational Sim-to-Real RL Hardware Stack:
Rotary Pendulum + Robotic Arm" — REASSIGNED from ICT to EC on 2026-07-26

Content below is unchanged research, just reassigned to Aamir's EC team
(previously drafted for the ICT group before the 2026-07-26 restructure).
Rationale: EC's natural fit is embedded/electronics work, and this hardware
is genuinely shared infrastructure — Neel's humanoid and Darshan's drone
both benefit from the sim-to-real pipeline (`domain_randomization.py`,
`control_bridge.py`) this project validates and hardens.

### Phase A — Rotary inverted pendulum
Reference design: `ferrolho/rotary-inverted-pendulum` (github.com/ferrolho/rotary-inverted-pendulum,
BOM at ferrolho.github.io/rotary-inverted-pendulum/build/bom/). Original BOM
priced ~£20 in the UK; below is the India-sourced equivalent.

| Component | Spec | Price (₹) | Source |
|---|---|---|---|
| Microcontroller | Arduino Nano clone, CH340 | ~200 | [Robu Arduino Nano](https://robu.in/product/arduino-nano-board-r3-with-ch340-chip-wo-usb-cable-solderedarduino-nano-r3-wo-usb-cable-soldered/) |
| Stepper motor | NEMA17 17HS4023 | ~350–1,300 (varies by seller) | [IndiaMART 17HS4023](https://www.indiamart.com/proddetail/17hs4023-stepper-motor-nema17-4-lead-stepper-motor-23mm-42-motor-3d-printer-direct-drive-motor-2854408447212.html), [Robu NEMA17 range](https://robu.in/product-category/dc-motors/motors/stepper-motors/other-stepper-motors/nema-17-stepper-motors-other-stepper-motors/) |
| Stepper driver | TMC2209 w/ heatsink | ~562–700 | [ElectronicsComp TMC2209](https://www.electronicscomp.com/tmc2209-stepper-motor-driver-module) |
| Magnetic encoder | AS5600 12-bit | ~280 | [Robokits AS5600](https://robokits.co.in/sensors/encoders/as5600-absolute-encoder-12-bit-precision-angle-measurement-sensor-with-magnet-wheel) |
| Bearings | 608ZZ 8×22×7mm (pair) | ~100 | Amazon.in / local |
| Power adapter | 12V 2A barrel | ~150–200 | local |
| Misc | Protoboard, caps, headers, wires, PLA filament | ~500 | local |
| **Subtotal** | | **~2,500–3,000** | |

### Phase B — SO-101 robotic arm
| Component | Spec | Price (₹) | Source |
|---|---|---|---|
| SO-101 arm kit (DIY, unassembled) | Feetech STS3215 servos | 27,999/arm | [ThinkRobotics SO-101 review](https://thinkrobotics.com/blogs/product-reviews-buying-guides/thinkrobotics-lerobot-so-101-6-axis-robotic-arm-review-ai-ready-open-source-and-built-for-learning) — local India stock, no import wait |
| Leader+follower pair | 2× kit | 55,998 | same |
| USB webcams (720p+) | 2× | ~3,000 | generic |
| **Subtotal** | | **~59,000** | |

International alternative (import, for reference): WowRobo/PartaBot
assembled kits $200–500. [WowRobo SO-ARM101](https://shop.wowrobo.com/products/so-arm101-diy-kit-assembled-version-1).

### Shared lab infrastructure
| Component | Price (₹) | Source |
|---|---|---|
| Bambu Lab P1S 3D printer (prints parts for every project in this plan) | ~52,500–70,000 (base, non-combo) | [WOL3D P1S](https://wol3d.com/product/bambu-lab-p1s-3d-printer/) |

**Project 3 (Aamir, EC) total: ~₹1,32,000** (pendulum + arm pair + printer + ~₹15,000 contingency), well under ₹2.5L cap — ~₹1.18L headroom, could extend to a second pendulum/arm set for parallel student work, extra sensors, or fold in the "misc" scope Milav mentioned.

---

## Project 2 (Darshan, ICT) — "Autonomous Drone Navigation via RL" — unchanged from 2026-07-25

| Component | Spec | Price (₹) | Source |
|---|---|---|---|
| Airframe kit | F450 frame + A2212 KV1000 motors + 30A ESCs + props | ~840–1,700 | [TheEngineerStore F450 kit](https://www.theengineerstore.in/products/f450-quadcopter-frame-kit-with-a2212-kv1000-brushless-motor-and-4-30a-esc-and-2-pair-1045-propeller), [Robomart F450](https://robomart.com/product/f450-quadcopter-frame-with-integrated-pcb/) |
| LiPo battery + charger | 3S/4S 5000mAh | ~2,500–3,500 | local |
| RC transmitter/receiver | | ~2,000–4,000 | local |
| Flight controller | Pixhawk 2.4.8 combo + GPS | ~19,563–26,985 | [Robu Pixhawk combo](https://robu.in/product/pixhawk-2-4-8-full-combo-set/) |
| Companion computer | NVIDIA Jetson Orin Nano Super Dev Kit (8GB, 67 TOPS) | ~31,959 (excl. 18% GST) / ~35,000 incl. | [ElectroPi Jetson](https://www.electropi.in/nvidia-jetson-orin-nano-super-developer-kit), [ThinkRobotics Jetson (Made in India)](https://thinkrobotics.com/blogs/product-reviews-buying-guides/nvidia-jetson-orin-super-nano-deployment-kit-made-in-india-everything-in-one-box-ready-to-deploy) |
| Depth camera | Intel RealSense D435i | ~39,499 | [IndiaMART D435i](https://www.indiamart.com/proddetail/intel-realsense-depth-camera-d435i-2853627198648.html) |
| LiDAR (optional, indoor SLAM) | RPLiDAR A1M8, 360°, 6-12m range | ~6,777–11,450 | [Robokits RPLiDAR](https://robokits.co.in/sensors/lidar-laser-rangefinders/rplidar-a1m8-360-degree-lidar-laser-scanner-with-12m-range-ros-compatible), [Robocraze RPLiDAR](https://robocraze.com/products/rplidar-a1m8-360-degree-laser-range-finder) |
| Telemetry, connectors, spares | | ~8,000 | |
| **Total** | | **~1,25,000–1,34,000** | within ₹2.5L, margin for backup drone/spares |

---

## (Removed 2026-07-26) EC group: wireless fleet-monitoring dashboard

This was EC's originally-proposed project as of 2026-07-25. Superseded —
EC (Aamir) now owns the pendulum+arm foundational-hardware project above
instead. The dashboard idea itself wasn't rejected on merit, just not
chosen; could resurface later as a 4th project or a Phase-2 addition.

---

## Humanoid alternatives reference (not chosen, kept for context)

- **HuggingFace LeRobot Humanoid**: ~$2,500 in parts (~₹2,08,000 before
  shipping/duties) — investigated and NOT chosen (see "Humanoid path
  decision" above) due to being an unproven experimental platform.
  [HF blog post](https://huggingface.co/blog/VirgileBatto/lerobot-humanoid).
  Could still be worth a parallel/stretch attempt later if the AiNex
  project succeeds and there's appetite/budget for the DIY route too.
- Cheaper DIY alternative, not investigated in depth: **Mekion Bimo
  Project**, ~$500, fully 3D-printable, RL pipeline pre-configured for
  NVIDIA Isaac Lab.
- [Overview of both + other options (2026 buyer's guide)](https://blog.robozaps.com/b/cheapest-humanoid-robots-2026)

## All sources (deduplicated)

- https://robu.in
- https://robokits.co.in
- https://robocraze.com
- https://thinkrobotics.com
- https://www.electronicscomp.com/tmc2209-stepper-motor-driver-module
- https://www.indiamart.com/proddetail/17hs4023-stepper-motor-nema17-4-lead-stepper-motor-23mm-42-motor-3d-printer-direct-drive-motor-2854408447212.html
- https://robokits.co.in/sensors/encoders/as5600-absolute-encoder-12-bit-precision-angle-measurement-sensor-with-magnet-wheel
- https://thinkrobotics.com/blogs/product-reviews-buying-guides/thinkrobotics-lerobot-so-101-6-axis-robotic-arm-review-ai-ready-open-source-and-built-for-learning
- https://shop.wowrobo.com/products/so-arm101-diy-kit-assembled-version-1
- https://wol3d.com/product/bambu-lab-p1s-3d-printer/
- https://robu.in/product/pixhawk-2-4-8-full-combo-set/
- https://www.electropi.in/nvidia-jetson-orin-nano-super-developer-kit
- https://thinkrobotics.com/blogs/product-reviews-buying-guides/nvidia-jetson-orin-super-nano-deployment-kit-made-in-india-everything-in-one-box-ready-to-deploy
- https://www.indiamart.com/proddetail/intel-realsense-depth-camera-d435i-2853627198648.html
- https://robokits.co.in/sensors/lidar-laser-rangefinders/rplidar-a1m8-360-degree-lidar-laser-scanner-with-12m-range-ros-compatible
- https://robocraze.com/products/rplidar-a1m8-360-degree-laser-range-finder
- https://huggingface.co/blog/VirgileBatto/lerobot-humanoid
- https://github.com/huggingface/lerobot-humanoid-hardware
- https://github.com/ferrolho/rotary-inverted-pendulum
- https://ferrolho.github.io/rotary-inverted-pendulum/build/bom/
- https://blog.robozaps.com/b/cheapest-humanoid-robots-2026
- https://www.theengineerstore.in/products/f450-quadcopter-frame-kit-with-a2212-kv1000-brushless-motor-and-4-30a-esc-and-2-pair-1045-propeller
- https://robomart.com/product/f450-quadcopter-frame-with-integrated-pcb/
- https://www.hiwonder.com/products/ainex (2026-07-26, humanoid decision)
- https://www.hiwonder.com/collections/humanoid-robot
- https://www.tindie.com/products/hiwonder/tonypi-pro-hiwonder-rpi-humanoid-robot-kit/

## Still TODO

- Write `ROBOTICS-LAB-PLAN.md` narrative doc tying this to rl-sim's
  RESEARCH-GOAL.md roadmap.
- Fill the actual SSIP in-campus LaTeX forms (one per project) using the
  `ssipform.sty`-based template in `gpp-astro-dev/public/docs/ssip-forms/`.
  Blocked on Milav supplying, for every student across all three teams:
  full name, enrollment number, mobile, email; for each team leader, bank
  account details (passbook); and a mentor name per team. Do not fabricate
  any of this. Only Neel Joshi's original 4-person ICT roster is known
  (Neel Joshi, Zeeshan Shaikh, Yuvaraj Rajput, Rehan Musla) — but that
  team is now assigned to the humanoid project, not pendulum+arm.
  Darshan's and Aamir's full team rosters (beyond the named leader) are
  still unknown.
