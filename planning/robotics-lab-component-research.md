# GPP Robotics & RL Lab — Component Research (India sourcing)

Researched 2026-07-25, session with Claude (orchestrator). Saved mid-session
ahead of a context/usage limit — see `ROBOTICS-LAB-PLAN.md` (once written) for
the full narrative plan this feeds into. All prices approximate, INR, subject
to change — verify at time of purchase.

## Decisions confirmed with Milav (2026-07-25)

- **Humanoid framing: STAGED.** This SSIP cycle funds pendulum + SO-101 arm +
  shared 3D printer for the ICT group (~₹1.3L). The full LeRobot Humanoid
  (~₹2,08,000 in parts alone before shipping/duties) does NOT fit safely
  inside one ₹2.5L grant alongside that. Humanoid becomes an explicit
  **Phase 2 follow-up SSIP application** once the arm work is validated.
- **EC group project: wireless fleet-monitoring dashboard.** IoT telemetry
  system connecting the pendulum, arm, and drone into one lab dashboard —
  the most standalone "product/patent"-shaped option of the three
  considered (co-developing SO-101 electronics; shared motor-driver PCB
  infra were the other two, not chosen).

## Core insight

The SO-100/SO-101 arm (already in rl-sim's roadmap, Stage 2) and
HuggingFace's open-source **LeRobot Humanoid** (~$2,500 in parts,
huggingface.co/blog/VirgileBatto/lerobot-humanoid) both use the **same
Feetech STS3215/STS3250 servo family**. Pendulum → arm → humanoid is one
continuous actuator/software lineage, not three unrelated builds.
`rlsim/domain_randomization.py` and `rlsim/control_bridge.py` were already
written generically for exactly this reuse.

---

## Project 1 — ICT group (Neel Joshi, Zeeshan Shaikh, Yuvaraj Rajput, Rehan
Musla; Sem 5 ICT, GPP): "Sim-to-Real RL Platform — Rotary Pendulum → Robotic Arm"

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

**Project 1 total: ~₹1,32,000** (pendulum + arm pair + printer + ~₹15,000 contingency), well under ₹2.5L cap.

---

## Project 2 — Darshan Thakkar: "Autonomous Drone Navigation via RL"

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

## Project 3 — EC group: wireless fleet-monitoring dashboard

Not yet component-researched (group/members not finalized). Scope: IoT
telemetry linking pendulum + arm + drone into one dashboard — likely needs
ESP32/ESP-NOW or LoRa radios per robot, a central gateway (Raspberry Pi or
similar), and a web dashboard. Component research pending group confirmation.

---

## Humanoid (Phase 2, future grant) reference

- **HuggingFace LeRobot Humanoid**: ~$2,500 in parts (~₹2,08,000 before
  shipping/duties), fully open-source, 3D-printed + off-the-shelf +
  Feetech servos. Hardware repo: `huggingface/lerobot-humanoid-hardware`.
  [HF blog post](https://huggingface.co/blog/VirgileBatto/lerobot-humanoid).
  Roadmap includes upper-body integration after the current bipedal
  platform.
- Cheaper alternative worth a look later: **Mekion Bimo Project**, ~$500,
  fully 3D-printable, RL pipeline pre-configured for NVIDIA Isaac Lab.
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

## Still TODO (not done yet, ran low on session budget)

- Write `ROBOTICS-LAB-PLAN.md` narrative doc tying this to rl-sim's
  RESEARCH-GOAL.md roadmap.
- Fill the actual SSIP in-campus LaTeX form for Project 1 (ICT group),
  using the `ssipform.sty`-based template already built in
  `gpp-astro-dev/public/docs/ssip-forms/`. Known fields: student names,
  branch (ICT), semester (5), institute (GPP). Missing fields that need
  Milav/students to supply: enrollment numbers, mobile numbers, emails,
  bank account details (leader), mentor name.
- Component research for Project 3 (EC group) once members are confirmed.
