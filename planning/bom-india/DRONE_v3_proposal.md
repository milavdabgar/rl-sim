# Darshan drone v3 proposal (2026-10-01): research-grade 5" quad from Indian retail, budget Rs 1,10,000

Design goals for RL flight-control research: H7 flight controller that runs PX4 / ArduPilot / Betaflight (custom
controllers, offboard, high-rate logging); 32-bit 4-in-1 ESC with bidirectional DShot (per-motor RPM telemetry for
motor-model identification); fast 6S 2306 motors; ELRS (low-latency link); optical flow + rangefinder for indoor
position hold; light companion computer; cheap ESP32 drones for crash-heavy and two-drone tests.
Stock verified live 2026-10-01 unless marked.

| Item | Qty | Store | Rs each | Rs total | Link |
|---|---|---|---|---|---|
| Holybro Kakute H7 v1.3 (STM32H743) FC | 2 | IoTCart (9 in stock) | 11,052.78 | 22,106 | https://iotcart.in/product/holybro-kakute-h7-v13-flight-controller |
| AIKON AK32PIN V2 35A 6S 4-in-1 32-bit ESC | 2 | RC Mumbai | 4,769 | 9,538 | https://rcmumbai.com/products/aikon-ak32pin-v2-4-in-1-35a-6s |
| T-Motor Slatts 2306.3 1700KV (6S) | 9 | RC Mumbai | 1,899 | 17,091 | https://rcmumbai.com/products/t-motor-slatts-2306-3-1700kv-fpv-drone-motor-grey |
| 5" carbon frame (Mini Long Range Ultralight) + printed prop guards (lab P1S) | 2 | RC Mumbai | 2,799 | 5,598 | https://rcmumbai.com/products/mini-long-range-frame-5-ultralight-fpv |
| HQ Durable 5x4.8x3 props (4-pack) | 6 | RC Mumbai | 199 | 1,194 | https://rcmumbai.com/products/hq-durable-prop-new-5x4-8x3v1s-2cw-2ccw-color-light-red-poly-carbonate |
| CNHL MiniStar 6S 1300 mAh 120C | 4 | RC Mumbai | 3,199 | 12,796 | https://rcmumbai.com/products/cnhl-ministar-1300mah-22-2v-6s-120c-lipo-battery-with-xt60-plug |
| iCharger 106B+ (6S) | 1 | RC Mumbai | 7,999 | 7,999 | https://rcmumbai.com/products/icharger-106b |
| RadioMaster Pocket (ELRS) | 1 | RC Mumbai | 5,600 | 5,600 | https://rcmumbai.com/products/radiomaster-pocket |
| RadioMaster XR1 Nano ELRS receiver | 2 | RC Mumbai | 1,839 | 3,678 | https://rcmumbai.com/products/radiomaster-xr1-nano-multi-frequency-expresslrs-receiver-dual-band |
| MicoAir MTF-01P optical flow + 12 m ToF | 1 | Probots | 10,999 | 10,999 | https://probots.co.in/micoair-mtf-01p-optical-flow-lidar-sensor-drone.html |
| Raspberry Pi Zero 2 W companion (OUT of stock at Robu today; estimate) | 2 | Robu | 2,079 | 4,158 | https://robu.in/product/raspberry-pi-zero-2-w/ |
| XT60 current sensor | 1 | RC Mumbai | 600 | 600 | https://rcmumbai.com/products/hglrc-amass-xt60-current-sensor-1pc |
| Thrust/latency stand: load cell, HX711, optical RPM | 1 | Robodo/Quartz | -- | 300 | (BOM_v2 links) |
| LiteWing ESP32 drone (crash / two-drone tests) | 2 | Quartz | 3,290 | 6,580 | https://quartzcomponents.com/products/litewing-esp32-based-programmable-drone-with-battery-ready-to-fly |
| Safety net 10x10 ft, XT60s, wiring | -- | Amazon/Robodo | -- | 1,732 | (BOM_v2 links) |
| **Total** | | | | **1,09,969** | |

Open: Pi Zero 2 W restock (alternative: Radxa ZERO 3W); plain MTF-01 (Rs 2.5-3k) is sold out at drkstore/fpvstore --
if it restocks, buy 2 and save ~Rs 8k; check motor stock depth (9) at RC Mumbai before ordering.

## Wider sweep (2026-10-01, Robu / Robokits / element14 / FlyRobo / Indian Robo Store / Robocraze / Quartz)
| Option | Store | Price | Stock (live) | Note |
|---|---|---|---|---|
| Holybro Pixhawk 6C Mini (H7, genuine, isolated dual IMU) | Indian Robo Store | 21,599 | IN | Research-standard PX4 autopilot; ~2x Kakute H7 price |
| Holybro Pixhawk 6C + PM02 + M9N GPS | Indian Robo Store | 32,900 | IN | |
| Holybro Pixhawk 6C + PM07 + M8N | Robu | 50,289 | OUT | |
| Holybro Pixhawk 6X module | Robu 33,047 / Robokits 27,729 | | OUT / pre-order | |
| HPXGRC H743 FC (ICM42688P, baro, 16 MB) | Robokits | 4,790 | IN | Cheapest H7; check PX4/ArduPilot target before choosing |
| HPXGRC BLHeli-32 8S 70A 4-in-1 ESC | Robokits | 3,093 | unverified | |
| ZeroDrag Strix H7 | Robu | 12,129 | OUT | |
| Holybro X500 V2 frame kit | Indian Robo Store | ~15,000 | unverified | PX4 reference frame (bigger, slower, carries companion) |
| Raspberry Pi Zero 2 W | Robu / Quartz / Robocraze | 1,699-2,210 | OUT everywhere checked | element14 page unreadable |
| Raspberry Pi 5 4 GB | Robocraze | 14,181 | OUT | |

## Confirmation pass (2026-10-01 evening, real-browser checks of Robu / FlyRobo / Robokits / element14)
Decision: keep the 5" H7 design above. Reasons and second sources:
- FC: Kakute H7 v1.3 (IoTCart, IN, 9 units) is the cheapest genuine H7 that runs PX4 + ArduPilot + Betaflight.
  Pixhawk 6C is IN at Robu (Rs 33,739 plastic / 35,699 aluminium) but two would take ~61% of the budget.
  HPXGRC H743 (Robokits Rs 4,790) supports only Betaflight + ArduPilot (target DAKEFPVH743), no PX4 -> rejected.
  All Kakute H7 variants at Robu: OUT. Robu Pixhawk 6C Mini: OUT (Indian Robo Store: IN at Rs 21,599).
- Motors: T-Motor Slatts 2306.3 1700KV IN at RC Mumbai (Rs 1,899) and Robu (Rs 2,969) -> two sources.
- 6S 1300: CNHL at RC Mumbai (Rs 3,199) and Orange/Bonka at Robu (Rs 4,159-4,249) -> two sources.
- Flow + range: MTF-01P at Probots (Rs 10,999, IN); alternative Holybro H-Flow at Robu (Rs 17,999, IN).
- Companion: Raspberry Pi Zero 2 W IN at element14 India (OUT at Robu/Quartz/Robocraze); fallback Pi CM5 4GB
  (Robu Rs 15,610, IN) on a carrier, or Pi 4 (Robu, IN).
- 4-in-1 ESC: Robu all OUT; AIKON AK32PIN V2 at RC Mumbai IN (only verified source).
- X500 V2 frame: OUT at Robu; FlyRobo carries only Radiolink Pixhawk clones and a 915 MHz ELRS receiver.
