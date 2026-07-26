# GPP Robotics & RL Lab — Component Research (India sourcing)

Researched 2026-07-25/26, session with Claude (orchestrator). All prices
approximate, INR, subject to change — verify real current deals at time
of purchase.

**PHD-PREP CONTEXT:** Milav joins a PhD at SVNIT next year. This portfolio
is deliberate hands-on prep — the bar for every decision below is "does
this produce a real result/product/paper before then," not just "does
this fit an institute grant." See `user_phd_svnit_prep` memory.

**This is v3 of the plan (2026-07-26, final restructure).** Two earlier
structures (2026-07-25: humanoid staged/deferred, EC=dashboard; an
intermediate 2026-07-26 pass: EC=pendulum+arm only) are both superseded.
Full history kept at the bottom under "Superseded history" for context —
skip straight to "Current plan" below for what's actually being built.

---

## Current plan (confirmed 2026-07-26)

**Core goal, stated directly by Milav: get a working AND open-source
humanoid that can be trained via RL. Everything else (drone, pendulum,
arm) is secondary — in service of that goal, not independent flagship
deliverables.** Total budget ₹7.5L across 3 projects, each individually
capped at ₹2.5L (the SSIP scheme's per-project ceiling). Maximize real
hardware spend; skip a dedicated GPU workstation since rl-sim's existing
AMD rig already handles training compute.

Two humanoids are being pursued in parallel, deliberately hedging the
"working" vs "open-source" trade-off discussed with Milav:
- **Neel's AiNex** = the proven, guaranteed-to-work platform.
- **Aamir's LeRobot-Humanoid-based build** = the fully open-source,
  hackable platform, at higher technical risk.

### Project 1 (Neel Joshi, ICT) — "Humanoid RL Training Platform"

Buys the proven Hiwonder AiNex and puts the freed-up budget into real
perception/research hardware rather than a redundant second unit.

| Item | Price (₹) | Source |
|---|---|---|
| Hiwonder AiNex, Standard kit (24 DOF, Raspberry Pi 5, 120° HD camera, 3-axis IMU, 11.1V 3500mAh LiPo, full ROS source provided) | ~90,000 landed (US$729.99 + est. duties/GST) | [hiwonder.com/products/ainex](https://www.hiwonder.com/products/ainex) |
| Intel RealSense D435i depth camera (upgrades perception beyond the stock HD camera — depth-aware RL research) | ~40,000 | [IndiaMART D435i](https://www.indiamart.com/proddetail/intel-realsense-depth-camera-d435i-2853627198648.html) |
| Bambu Lab P1S 3D printer (base, non-combo) — shared lab infrastructure; genuinely needed here for spares/mounts/fixtures, and has slack in this project's budget | ~60,000 | [WOL3D P1S](https://wol3d.com/product/bambu-lab-p1s-3d-printer/) |
| Spares, cables, tools, contingency | ~25,000 | |
| **Total** | **~2,15,000** | within ₹2.5L, ~₹35k margin |

Note: AiNex ships full ROS source (hackable control/gait code), but the
aluminum-alloy frame itself is proprietary — no open CAD/STL found. Fine
for the "working, trainable via RL" half of the goal; the "open-source"
half of the goal is what Project 3 is for.

Research framing: the physical robot already walks — the fundable
contribution is the RL work on top of it (sim-to-real transfer of the
Humanoid-v5/HumanoidStandup-v5 policies rl-sim is training right now,
custom gaits, whole-body coordination).

---

### Project 3 (Aamir, EC) — "Full-Body Open-Source Humanoid: Integrating
the LeRobot Bipedal Platform with SO-101 Arms"

This is the open-source-humanoid half of the hedge, and the more
technically ambitious project — reframed from a plain "pendulum + arm"
skill-building exercise into a genuine engineering contribution: **no one
sells the LeRobot Humanoid's open bipedal legs platform and the SO-101
arm together as one product.** Integrating them into a single working
full-body humanoid — mechanically and in the control software — is real,
citable systems-integration work, not just assembly. Pendulum and arm
remain as the deliberate skill-building progression (validate the
sim-to-real pipeline on something simple, then on a proven arm, before
attempting the harder full-body integration).

| Item | Price (₹) | Source |
|---|---|---|
| Rotary inverted pendulum electronics (Arduino Nano, NEMA17 stepper, TMC2209 driver, AS5600 encoder, bearings, PSU, misc) — Stage 1 skill-building | ~3,000 | see full BOM in "Superseded history" below, unchanged |
| SO-101 arm pair (leader+follower), Feetech STS3215 servos — becomes the humanoid's own arms, not a side-exercise | ~59,000 | [ThinkRobotics SO-101](https://thinkrobotics.com/blogs/product-reviews-buying-guides/thinkrobotics-lerobot-so-101-6-axis-robotic-arm-review-ai-ready-open-source-and-built-for-learning) — local India stock |
| LeRobot Humanoid open bipedal-legs platform parts (3D-printed structure + Feetech actuators + electronics, per HF's own "~$2,500 in parts" figure) | ~1,90,000 (optimized via bulk/shared servo sourcing with the arm order — the blog's raw $2,500/₹2,08,000 figure is the ceiling, not the target) | [HF blog](https://huggingface.co/blog/VirgileBatto/lerobot-humanoid) |
| **Total** | **~2,52,000** | **~2k over cap — see fallback below** |

**This is tight and will need real deal-hunting to land under ₹2.5L**,
exactly as Milav asked. Trim order if it doesn't fit at purchase time:
1. Drop the arm pair to a single arm (saves ~30,000; the humanoid still
   gets one functional arm, second arm becomes a fast-follow item).
2. Push harder on bulk-sourcing the Feetech servos (the arm and the
   humanoid legs both need STS3215/3250 units — ordering them together
   in one bulk batch, e.g. via Alibaba direct rather than piecemeal
   retail, is where the real savings are).

The 3D printer needed to fabricate the LeRobot Humanoid's structure is
funded under Project 1 instead (see above) — shared lab equipment,
doesn't need to be bought twice.

---

### Project 2 (Darshan, ICT) — "Aerial Motion-Capture & Multi-Robot
Coordination for Humanoid Imitation Learning"

Reframed so the drone directly serves the humanoid goal rather than
being an unrelated flagship: an aerial platform for capturing human
demonstrations (imitation-learning data for the humanoids) from a
viewpoint ground-based cameras can't get, plus genuine multi-agent
(humanoid+drone) coordination research. Two drones enable real stereo/
multi-view capture and actual swarm-coordination experiments, not just
one drone flying around.

| Item | Price (₹) | Source |
|---|---|---|
| Primary drone: F450 frame + A2212 KV1000 motors + 30A ESCs + props | ~1,700 | [TheEngineerStore F450 kit](https://www.theengineerstore.in/products/f450-quadcopter-frame-kit-with-a2212-kv1000-brushless-motor-and-4-30a-esc-and-2-pair-1045-propeller) |
| Flight controller: Pixhawk 2.4.8 combo + GPS | ~25,000 | [Robu Pixhawk combo](https://robu.in/product/pixhawk-2-4-8-full-combo-set/) |
| Companion computer: NVIDIA Jetson Orin Nano Super (8GB, 67 TOPS) | ~35,000 | [ElectroPi](https://www.electropi.in/nvidia-jetson-orin-nano-super-developer-kit) |
| Primary aerial camera: Intel RealSense D435i (depth-aware capture) | ~40,000 | [IndiaMART D435i](https://www.indiamart.com/proddetail/intel-realsense-depth-camera-d435i-2853627198648.html) |
| RPLiDAR A1M8 (indoor SLAM / obstacle avoidance) | ~9,000 | [Robokits](https://robokits.co.in/sensors/lidar-laser-rangefinders/rplidar-a1m8-360-degree-lidar-laser-scanner-with-12m-range-ros-compatible) |
| 2-3 ground-based synced webcams (multi-view mocap triangulation alongside the aerial view) | ~15,000 | generic |
| Second drone airframe + basic flight setup (genuine 2-drone swarm/multi-agent capability, not just a spare) | ~60,000 | same sources as primary, scaled |
| LiPo batteries + charger + RC transmitter/receiver (both drones) | ~10,000 | local |
| Telemetry, connectors, spares, contingency | ~20,000 | |
| **Total** | **~2,15,000** | within ₹2.5L, ~₹35k margin |

---

## Forms status (updated 2026-07-26): all three filled, pipeline built

All three SSIP in-campus application forms are filled and generated —
not by hand-writing LaTeX, but via a reusable pipeline in
`rl-sim/planning/ssip-forms/`: `data/<project>.json` +
`template.tex.j2` (Jinja2) + `generate.py` (auto-escapes LaTeX specials,
compiles with xelatex, reports real Overfull-hbox/page-count numbers
rather than trusting "looks done"). Regenerate any form with
`python3 generate.py data/<project>.json --compile`.

- `data/neel-humanoid.json` → Neel Joshi's team (Neel, Shaikh Jeeshan
  Shahezad, Kella Yuvraj Jatinbhai, Musla Rehan Daudbhai — all ICT Sem 5,
  enrollment numbers confirmed via NBA records), Humanoid RL Training
  Platform, ~Rs 2,15,000.
- `data/darshan-drone.json` → Darshan Thakkar + Saurav Patel (both ICT
  Sem 5, confirmed via NBA records — cross-checked against Neel's batch
  via shared course-file listings, consistent with Darshan/Saurav being
  lateral-entry 2023 admits classed with the 2024 direct-entry cohort),
  Aerial Mocap & Multi-Robot Coordination, ~Rs 2,15,000.
- `data/aamir-humanoid-legs-arm.json` → Aamir + Mohammed Juber, Kailash,
  Bhavin Mali, Prajapati Rushil (EC, names only — no enrollment/mobile/
  email available, left blank per explicit instruction, not fabricated),
  Full-Body Open-Source Humanoid, ~Rs 2,46,000. **Pricing update: live
  re-check on 2026-07-26 found the SO-101 leader+follower pair is
  actually ~Rs 28,000 (the direct product page confirms this price
  covers BOTH arms, not ~59,000/pair as the review-blog estimate implied)
  — this project is now comfortably under the Rs 2.5L cap with real
  margin, the earlier "trim to single arm" fallback is no longer needed.**

**Still genuinely missing, left blank in all three forms rather than
invented:** mobile number, email, and bank account details for every
student; a mentor name per team; enrollment numbers for Aamir's EC team.
To be filled in by Milav or the students directly, then regenerate via
`generate.py`.

## Next steps

1. Once real mobile/email/bank/mentor details arrive, update the
   relevant `data/*.json` file(s) and regenerate — the pipeline means
   this is a data edit, not a LaTeX edit.
2. Write `ROBOTICS-LAB-PLAN.md` tying this to rl-sim's RESEARCH-GOAL.md
   roadmap (Humanoid-v5/HumanoidStandup-v5 work already in progress
   there is the direct sim-side counterpart to Projects 1 and 3).

---

## Superseded history (kept for context, not the current plan)

### Humanoid path investigation (2026-07-26)

Investigated two paths for "a proper humanoid" before Milav decided to
pursue both in parallel (see "Current plan" above):

- **HuggingFace LeRobot Humanoid** (~$2,500 parts): its own blog post
  describes it as an "early experimental platform" with "early
  locomotion experiments" and an "early sim-to-real **standing** policy"
  — not confirmed to reliably walk, no clean single-file BOM (the
  `lerobot-humanoid-hardware` repo name doesn't resolve as of this
  check). Real technical risk, taken on deliberately for Project 3's
  open-source goal.
- **Hiwonder AiNex**: $729.99, proven commercial product, already walks
  and climbs stairs. Chosen for Project 1 specifically because it's the
  "guaranteed working" half of the hedge.

### RTX 5080 workstation (considered, dropped 2026-07-26)

Milav asked whether a dedicated RTX 5080 training workstation was
affordable. Real all-in cost (GPU ~₹1,10,000-1,55,000 + CPU/mobo/RAM/
PSU/case to actually run it) is ~₹1.8-2.6L — nearly an entire project's
budget by itself. Given rl-sim's existing AMD Radeon AI PRO R9700 rig is
already mid-training on Humanoid-v5/HumanoidStandup-v5 SAC (verified
alive and progressing via `ps aux` during routine orchestration checks),
Milav chose to skip the dedicated workstation and put the full budget
into physical hardware instead.

### Original 2026-07-25 plan (staged humanoid, EC=dashboard)

- Humanoid was staged as an explicit Phase 2 follow-up grant, not
  attempted this cycle — **superseded, humanoid is now the primary goal.**
- EC's project was a wireless fleet-monitoring dashboard — **superseded,
  not rejected on merit, just not chosen; could resurface as a 4th
  project or Phase-2 addition.**
- ICT (then: Neel's full 4-person team) was assigned pendulum+arm as a
  "foundation" project — **superseded, that content moved to Aamir/EC,
  and Neel's team moved to the humanoid.**

### Rotary pendulum full BOM (unchanged across all versions)

Reference design: `ferrolho/rotary-inverted-pendulum`
(github.com/ferrolho/rotary-inverted-pendulum, BOM at
ferrolho.github.io/rotary-inverted-pendulum/build/bom/). Original BOM
priced ~£20 in the UK.

| Component | Spec | Price (₹) | Source |
|---|---|---|---|
| Microcontroller | Arduino Nano clone, CH340 | ~200 | [Robu](https://robu.in/product/arduino-nano-board-r3-with-ch340-chip-wo-usb-cable-solderedarduino-nano-r3-wo-usb-cable-soldered/) |
| Stepper motor | NEMA17 17HS4023 | ~350–1,300 | [IndiaMART](https://www.indiamart.com/proddetail/17hs4023-stepper-motor-nema17-4-lead-stepper-motor-23mm-42-motor-3d-printer-direct-drive-motor-2854408447212.html), [Robu range](https://robu.in/product-category/dc-motors/motors/stepper-motors/other-stepper-motors/nema-17-stepper-motors-other-stepper-motors/) |
| Stepper driver | TMC2209 w/ heatsink | ~562–700 | [ElectronicsComp](https://www.electronicscomp.com/tmc2209-stepper-motor-driver-module) |
| Magnetic encoder | AS5600 12-bit | ~280 | [Robokits](https://robokits.co.in/sensors/encoders/as5600-absolute-encoder-12-bit-precision-angle-measurement-sensor-with-magnet-wheel) |
| Bearings | 608ZZ 8×22×7mm (pair) | ~100 | Amazon.in / local |
| Power adapter | 12V 2A barrel | ~150–200 | local |
| Misc | Protoboard, caps, headers, wires, PLA filament | ~500 | local |
| **Subtotal** | | **~2,500–3,000** | |

International SO-101 alternative (import, for reference): WowRobo/
PartaBot assembled kits $200–500.
[WowRobo SO-ARM101](https://shop.wowrobo.com/products/so-arm101-diy-kit-assembled-version-1).

Cheaper DIY humanoid alternative not investigated in depth: **Mekion
Bimo Project**, ~$500, fully 3D-printable, RL pipeline pre-configured
for NVIDIA Isaac Lab. [2026 buyer's guide overview](https://blog.robozaps.com/b/cheapest-humanoid-robots-2026).

---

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
- https://github.com/ferrolho/rotary-inverted-pendulum
- https://ferrolho.github.io/rotary-inverted-pendulum/build/bom/
- https://blog.robozaps.com/b/cheapest-humanoid-robots-2026
- https://www.theengineerstore.in/products/f450-quadcopter-frame-kit-with-a2212-kv1000-brushless-motor-and-4-30a-esc-and-2-pair-1045-propeller
- https://robomart.com/product/f450-quadcopter-frame-with-integrated-pcb/
- https://www.hiwonder.com/products/ainex
- https://www.hiwonder.com/collections/humanoid-robot
- https://github.com/topics/hiwonder
- https://github.com/Speeder9743/ChatNex (community AiNex control library, confirms real hackability)
