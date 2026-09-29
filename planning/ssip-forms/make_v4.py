#!/usr/bin/env python3
"""SSIP forms v4 (2026-09-29): ONE humanoid -- the 22-joint Desi-Lite (Berkeley Humanoid Lite on Indian parts),
split by budget: Amir (Rs 2,15,000 approved) builds the LOWER body (12-joint legs, power, gantry, bench rig);
Neel (Rs 1,55,000) builds the UPPER body (torso frame, two 5-joint arms, onboard Raspberry Pi 5, grippers).

v1/v2/v3 files (including the LeRobot plan and its BOM) are kept untouched for reference. This writes
data/amir-desi-lower-v4.json (personal/bank/mentor fields from Amir's v2) and data/neel-desi-upper-v4.json
(from Neel's v2). Then: python3 generate.py data/<name>.json --compile

Actuator/bearing counts follow Berkeley's official BOM sheet (docs.google.com/spreadsheets/d/1AQEHcH_nPkXYfor2-
h7bwNIUMmsePtAm53epnsWgZXc): per joint 13 x MR106 + 2 x 6701 + 2 x output bearings -- 6811ZZ on the large
actuator (our D8108), 6809ZZ on the 5010 actuator; 6 x 6803 on the leg pitch linkages; torso = computer, USB-CAN
per bus, IMU, aluminium frame, regulators, voltage/current monitor; arms end in servo claws.
Prices: live-verified 2026-09-29 (planning/bom-india/verified_stage1_2026-09-29.tsv and
verified_fullbody_2026-09-29.tsv; MISUMI via headful browser; element14's price is Evelta's list estimate).
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).parent
DATE = "2026-09-29"

# Simulation evidence for the full humanoid (Isaac Lab, experiments/campaign C247/C248); filled in after the
# runs finish and are checked by video + gait metrics.
SIM_FULL = ("the complete 22-joint robot (these legs plus the two 5-joint arms) was also trained in Isaac Lab "
            "to walk with its arms on")


def inr(n):
    s = str(int(round(n)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + parts + [tail])


def comp(sr, name, specs, price, verified, link="", label=""):
    return {"sr": sr, "name": name, "specs": specs, "link": link, "link_label": label,
            "verified_price": verified, "verified_date": DATE, "price": inr(price)}


def total_of(cs):
    return sum(int(c["price"].replace(",", "")) for c in cs)


# ---- verified unit prices (Rs) ----
D8108, M5010, ESC, AS5600, BNO085, USBCAN = 9239, 1799, 2800, 144, 2095, 2189
MR106_Q, MR106_10PK, B6701_10PK = 60, 730, 1513            # Quartz single (81 in stock), Amazon 10-packs
B6811, B6809, B6803 = 1714.27, 1234.56, 557.16             # MISUMI India, ships <= 5 days
PLA, INSERT10, M3KIT = 750, 43, 252
PI5, PI5_COOLER, HUB, CLAW, MG996R = 19999, 438, 192.45, 385, 259
V2020_1M, BRACKET, TNUT10, BUCK5V5A, VAMETER, ACS712 = 414, 22, 125, 119, 369, 77

# =============================================================================================
# Amir -- LOWER BODY (legs)
# =============================================================================================
LEG_MR106 = 81 * MR106_Q + 9 * MR106_10PK                  # 171 pcs: 12 joints x 13 + spares
LOWER = [
    comp(1, "Pro-Range D8108 100KV motor x5 (4 knee/ankle-pitch + 1 spare)", "~16 N·m through 15:1 cycloid; 240 g class, 8 mm shaft.",
         5 * D8108, "Rs 9,239 each at robu.in (in stock)", "https://robu.in/product/pro-range-d8108-100kv-cww-brushless-drone-motor/", "robu.in"),
    comp(2, "5010 360KV motor x9 (8 hip/ankle-roll joints + 1 spare)", "Berkeley Humanoid Lite 5010 joint motor, 4.5 N·m through 15:1.",
         9 * M5010, "Rs 1,799 at robu.in; Rs 1,435 at robodo.in (21 in stock)", "https://robu.in/product/5010-360kv-high-torque-brushless-motors-multicopter-quadcopter-multi-axis-aircraft/", "robu.in"),
    comp(3, "ST B-G431B-ESC1 FOC motor driver x13 (12 + 1 spare)", "STM32G431, CAN; Recoil open-source firmware.",
         13 * ESC, "element14 India: 2,157 in stock; Rs 2,790.70 list (Evelta)", "https://in.element14.com/stmicroelectronics/b-g431b-esc1/discovery-kit-electronic-speed/dp/3247670", "element14 India"),
    comp(4, "Sensing and bus: AS5600 encoder x13, BNO085 IMU, USB-CAN adapter x2", "Joint angles, body orientation, leg CAN bus (+ bench).",
         13 * AS5600 + BNO085 + 2 * USBCAN, "Rs 144 (robu) / Rs 2,095 (robocraze) / Rs 2,189 (robu)", "https://robu.in/product/magnetic-encoder-sensor-module-as5600/", "robu.in"),
    comp(5, "Gearbox bearings: MR106 x171, 6701 x30, 6811ZZ x10, 6809ZZ x18",
         "Berkeley BOM per joint: 13 MR106 + 2 x 6701 + 2 output bearings (6811 on D8108 joints, 6809 on 5010 joints).",
         LEG_MR106 + 3 * B6701_10PK + 10 * B6811 + 18 * B6809,
         "Rs 60 (Quartz, 81 in stock) + Rs 730/10 (Amazon); Rs 1,513/10 (Amazon); Rs 1,714.27 / Rs 1,234.56 (MISUMI)",
         "https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6809ZZ", "in.misumi-ec.com"),
    comp(6, "Linkage bearings 6803ZZ x6", "Berkeley BOM: pitch-actuator linkages on the legs.",
         6 * B6803, "Rs 557.16 (MISUMI India)", "https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6803ZZ", "in.misumi-ec.com"),
    comp(7, "Printing: PLA+ 5 kg, M3 heat-set inserts, fastener kits", "Actuator housings/cycloids and leg structure (lab P1S).",
         5 * PLA + 36 * INSERT10 + 3 * M3KIT, "Rs 750/kg (Robodo), Rs 43/10 (Quartz), Rs 252/kit (Quartz)",
         "https://robodo.in/products/black-pla-plus-3d-printer-filament-1-75mm-3d-printing-filaments-1-kg-spool-dimensional-accuracy-0-02-mm", "robodo.in"),
    comp(8, "Power (whole robot): 24V 10A SMPS x2, 6S LiPo, balance charger, e-stop, wiring", "Tethered trials first, battery after.",
         2 * 885 + 6819 + 1719 + 67 + 612 + 66, "Rs 885 (Robodo), Rs 6,819 (Robu), Rs 1,719 (Quartz)",
         "https://robodo.in/products/maxicom-24v-10a-switching-switch-power-supply", "robodo.in"),
    comp(9, "Safety gantry: 4040 aluminium profile x6 + T-nuts", "Overhead tether for all walking trials (shared with the upper body).",
         6 * 876 + 4 * 120, "Rs 876 (Robokits), Rs 120/10 (ThinkRobotics)",
         "https://robokits.co.in/mechanical-parts/aluminium-profile-accessories/astro-anodized-heavy-duty-industrial-grade-aluminium-4040-t-slot-profile", "robokits.co.in"),
    comp(10, "Bench torque rig: load cell, HX711, Arduino Nano; dowel pins, grub screws", "Measures real joint stall torque on a lever.",
         110 + 38 + 180 + 2 * 150 + 8, "Rs 110 (Robodo), Rs 38 / Rs 180 (Quartz), Rs 150/10 (ThinkRobotics)",
         "https://quartzcomponents.com/products/hx711-load-cell-amplifier-module", "quartzcomponents.com"),
]
LOWER.append(comp(11, "Spares and contingency (drivers x2, bearings, re-prints, connectors)", "Printed-gear wear and fall damage.",
                  205000 - total_of(LOWER), "estimate", "", ""))
lower_total = total_of(LOWER)
assert lower_total <= 215000, lower_total

a = copy.deepcopy(json.loads((HERE / "data/amir-lerobot-humanoid-v2.json").read_text()))
n3 = json.loads((HERE / "data/neel-humanoid-v3.json").read_text())   # legs content written for v3
a["doc_footer_title"] = "SSIP Fund Application v4 -- Desi-Lite Humanoid: Lower Body (Amir Suliya)"
a["application_no"] = a["application_no"].replace(" (rev. 2)", "") + " (rev. 4)"
a["verified_date"] = DATE
a["project_title"] = "Desi-Lite Humanoid, Lower Body: Reinforcement-Learning Walking Legs Built from Indian-Retail Parts"
a["idea"] = copy.deepcopy(n3["idea"])
a["idea"]["solution"] = n3["idea"]["solution"].replace(
    "Build Desi-Lite: a 12-joint bipedal robot", "Build the legs of Desi-Lite, the lab's 22-joint humanoid: a 12-joint lower body"
) + (" The companion project (Neel) builds the torso, arms and onboard computer of the same robot, so the two "
     "projects together deliver one complete humanoid.")
a["idea"]["more_info"] = (
    "Revision 4 (" + DATE + "): the lab builds ONE humanoid instead of two bipeds. Earlier revisions planned an "
    "imported-actuator LeRobot humanoid here; after simulation review the lab chose the Desi-Lite design (only robot "
    "with a video-verified walking gait, every part in Indian stock). The robot is split by budget: this project "
    "(Rs 2.15 lakh) builds the 12-joint legs plus power, gantry and bench rig; Neel's (Rs 1.55 lakh) builds the upper "
    "body. The LeRobot plan and its BOM are kept as a later option. Simulation: 12-joint legs walk at 0.4-1.2 m/s "
    "with 5-10 cm foot clearance; all-5010 joints fall ~10% of episodes, D8108 on knee/ankle pitch ~2%; "
    + SIM_FULL + ". Bearing counts follow Berkeley's official BOM (6811 on the D8108 joints, 6809 on the 5010 joints, "
    "6803 on the linkages). Every part verified in stock at Indian stores on " + DATE + "; MR106 bearings are split "
    "across Quartz (81 in stock) and Amazon 10-packs."
)
a["idea"]["sketch_image"] = "images/amir-desi-lower-v4-sketch.jpg"
a["idea"]["roadmap_image"] = "images/roadmap-overview-v4.jpg"
a["idea"]["slide_summary"].update({
    "origin": "One humanoid for the lab, built from Indian parts; this project delivers its walking legs.",
    "stages": "Stage 1: two-joint bench kit + torque rig. Stage 2: full legs on the gantry, then integration with the upper body.",
    "cost_summary": f"Desi-Lite lower body (12 joints, power, gantry, bench rig) -- Rs. {inr(lower_total)} of Rs 2,15,000 approved.",
})
a["components"] = LOWER
a["total_cost_text"] = f"Rs. {inr(lower_total)}"
stage1 = 46826
a["installments"] = [
    {"task": "Stage 1: two-joint bench kit (1 x 5010 + 1 x D8108 joint, spares, torque rig) -- measure torque, backlash, latency",
     "amount": inr(stage1)},
    {"task": "Stage 2a: remaining leg joints (motors, drivers, encoders, bearings) -- only after the bench meets the torque targets",
     "amount": inr(lower_total - stage1 - 40000)},
    {"task": "Stage 2b: power, gantry, IMU, printing, spares; walking trials and integration with the upper body",
     "amount": inr(40000)},
]
(HERE / "data/amir-desi-lower-v4.json").write_text(json.dumps(a, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("data/amir-desi-lower-v4.json total Rs", inr(lower_total))

# =============================================================================================
# Neel -- UPPER BODY (torso, arms, onboard computer)
# =============================================================================================
UPPER = [
    comp(1, "Pro-Range D8108 100KV motor x2 (shoulder pitch)", "Berkeley uses its large actuator on shoulder pitch; ~16 N·m for lifting.",
         2 * D8108, "Rs 9,239 each at robu.in (in stock)", "https://robu.in/product/pro-range-d8108-100kv-cww-brushless-drone-motor/", "robu.in"),
    comp(2, "5010 360KV motor x9 (8 shoulder roll/yaw + elbow joints + 1 spare)", "4.5 N·m through 15:1 cycloid (simulated arm limit 4 N·m).",
         9 * M5010, "Rs 1,799 at robu.in; Rs 1,435 at robodo.in", "https://robu.in/product/5010-360kv-high-torque-brushless-motors-multicopter-quadcopter-multi-axis-aircraft/", "robu.in"),
    comp(3, "ST B-G431B-ESC1 FOC motor driver x11 (10 + 1 spare)", "Same driver and firmware as the legs.",
         11 * ESC, "element14 India: 2,157 in stock; Rs 2,790.70 list (Evelta)", "https://in.element14.com/stmicroelectronics/b-g431b-esc1/discovery-kit-electronic-speed/dp/3247670", "element14 India"),
    comp(4, "Gearbox bearings: MR106 x140, 6701 x20, 6811ZZ x4, 6809ZZ x16, AS5600 x11",
         "Berkeley BOM per joint: 13 MR106 + 2 x 6701 + 2 output bearings; one encoder per joint.",
         14 * MR106_10PK + 2 * B6701_10PK + 4 * B6811 + 16 * B6809 + 11 * AS5600,
         "Rs 730/10 (Amazon, 17+ in stock); Rs 1,513/10 (Amazon); MISUMI Rs 1,714.27 / Rs 1,234.56; Rs 144 (robu)",
         "https://www.amazon.in/dp/B0H5X4P7J3", "amazon.in"),
    comp(5, "Onboard computer: Raspberry Pi 5 8 GB + active cooler", "Runs the walking/arm policy (ONNX) and both CAN buses.",
         PI5 + PI5_COOLER, "Rs 19,999 (robu.in), Rs 19,750 (robodo.in); cooler Rs 438 (Quartz)", "https://robu.in/product/raspberry-pi-5-model-8gb/", "robu.in"),
    comp(6, "Bus: USB-CAN adapter x2, USB 3.0 hub x2", "Separate CAN buses for arms and legs, as in Berkeley's design.",
         2 * USBCAN + 2 * HUB, "Rs 2,189 (robu / robocraze), Rs 192.45 (Sharvi)",
         "https://robu.in/product/usb-to-can-adapter-model-a-stm32-chip-solution-multiple-working-modes-multi-system-compatible/", "robu.in"),
    comp(7, "Grippers: metal claw + MG996R servo x2", "Simple hands for pick-and-place demos (as Berkeley's servo claws).",
         2 * (CLAW + MG996R), "Rs 385 (Robodo), Rs 259 (Quartz)", "https://robodo.in/products/metal-mechanical-arm-gripper-claw-for-mg995-sg5010-servo", "robodo.in"),
    comp(8, "Torso frame: 2020 V-slot profile 2 m, 24 corner brackets, T-nuts", "Berkeley's torso is an aluminium-extrusion frame.",
         2 * V2020_1M + 24 * BRACKET + 3 * TNUT10, "Rs 414/m (Robokits), Rs 22 (Robocraze), Rs 125/10 (Robocraze)",
         "https://robokits.co.in/robot-parts/aluminium-profile-accessories/black-anodized-aluminium-2020-v-slot-profile-1meter", "robokits.co.in"),
    comp(9, "Power distribution: 24V-to-5V 5A converter x2, 100V/50A volt-amp meter, ACS712 current sensor",
         "Clean 5 V for the Pi; battery voltage/current monitoring.",
         2 * BUCK5V5A + VAMETER + ACS712, "Rs 119 (Robocraze), Rs 369 (Robodo), Rs 77 (Robocraze)",
         "https://robocraze.com/products/24v-12v-to-5v-5a-power-module-dc-dc-xy-3606-step-down-converter-with-usb-fast-charging", "robocraze.com"),
    comp(10, "Printing: PLA+ 4 kg, M3 heat-set inserts, fastener kits", "Arm actuator housings, arm links, torso shell.",
         4 * PLA + 24 * INSERT10 + 2 * M3KIT, "Rs 750/kg (Robodo), Rs 43/10 (Quartz), Rs 252/kit (Quartz)",
         "https://robodo.in/products/black-pla-plus-3d-printer-filament-1-75mm-3d-printing-filaments-1-kg-spool-dimensional-accuracy-0-02-mm", "robodo.in"),
]
UPPER.append(comp(11, "Spares and contingency (driver, bearings, re-prints, cabling)", "Fall damage and printed-part iterations.",
                  150000 - total_of(UPPER), "estimate", "", ""))
upper_total = total_of(UPPER)
assert upper_total <= 155000, upper_total

n = copy.deepcopy(json.loads((HERE / "data/neel-humanoid-v2.json").read_text()))
n["doc_footer_title"] = "SSIP Fund Application v4 -- Desi-Lite Humanoid: Upper Body (Neel)"
n["application_no"] = n["application_no"].replace(" (rev. 2)", "") + " (rev. 4)"
n["verified_date"] = DATE
n["project_title"] = "Desi-Lite Humanoid, Upper Body: Torso, Two Arms and Onboard Computer from Indian-Retail Parts"
n["idea"] = copy.deepcopy(n3["idea"])
n["idea"].update({
    "problem": (
        "A walking robot only becomes a useful humanoid when it has arms that can reach, carry and balance, and an "
        "onboard computer that runs the learned controller without a tether. Open humanoid designs rely on imported "
        "actuators and computers; GPP RL Lab needs to show that the whole upper body -- actuators, motor-driver "
        "firmware, CAN control and the onboard brain -- can be built from parts sold in India, as one robot "
        "with the companion lower-body project."
    ),
    "solution": (
        "Build the upper body of Desi-Lite, the lab's 22-joint humanoid based on the open-source Berkeley Humanoid "
        "Lite: an aluminium-extrusion torso carrying a Raspberry Pi 5 (runs the RL policy, two CAN buses), and two "
        "5-joint arms (shoulder pitch/roll/yaw, elbow pitch/roll) made from the same printed 15:1 cycloidal "
        "actuators as the legs -- Pro-Range D8108 on shoulder pitch (where Berkeley uses its large actuator), 5010 "
        "on the other eight -- each with an AS5600 encoder and an ST B-G431B-ESC1 driver, plus simple servo claws. "
        "The companion project (Amir) builds the 12-joint legs; together they deliver one complete humanoid."
    ),
    "innovation": (
        "Designed by simulation: the full 22-joint robot is trained in NVIDIA Isaac Lab to walk with its arms on, "
        "with every joint limited to what the Indian actuator can deliver, and judged by video and gait metrics. "
        "Same actuator, driver and firmware across all 22 joints means one parts list, one set of spares and one "
        "sim-to-real actuator model for the whole robot."
    ),
    "other_uses": (
        "The arm is a reusable low-cost actuator testbed for manipulation research (pick-and-place, teleoperation, "
        "imitation learning with the lab's SO-101 arms). The onboard-computer stack is shared by the lab's other "
        "robots."
    ),
    "more_info": (
        "Revision 4 (" + DATE + "): the lab builds ONE humanoid. Neel's project moves from the legs (v3) to the upper "
        "body so each project's scope matches its approved budget: upper body Rs 1.55 lakh, lower body (Amir) Rs 2.15 "
        "lakh. Parts follow Berkeley's official BOM (arms: 2 large + 8 small actuators, servo claws; torso: computer, "
        "USB-CAN per bus, aluminium frame, regulators, monitoring). Simulation: " + SIM_FULL + ". Every part verified "
        "in stock at Indian stores on " + DATE + " (Robu, Robodo, Quartz, Robocraze, Robokits, Sharvi, element14 "
        "India, MISUMI India, Amazon.in). Arm joints are bought after the lower-body bench kit confirms the actuator "
        "torque targets."
    ),
    "sketch_note": (
        "diagram: Isaac Lab training of the full 22-joint humanoid -> ONNX policy -> torso Raspberry Pi 5 with two "
        "USB-CAN buses -> 10 arm drivers (2 D8108 + 8 5010 cycloidal actuators) and, on bus 2, the companion legs; "
        "IMU and encoders close the loop"
    ),
    "sketch_image": "images/neel-desi-upper-v4-sketch.jpg",
    "roadmap_image": "images/roadmap-overview-v4.jpg",
})
n["idea"]["slide_summary"].update({
    "origin": "One humanoid for the lab, built from Indian parts; this project delivers its torso, arms and brain.",
    "how_it_works": ("Berkeley Humanoid Lite design: two 5-joint arms on printed cycloidal actuators (D8108 shoulders, "
                     "5010 elsewhere), ST FOC drivers on CAN, Raspberry Pi 5 running the Isaac Lab policy."),
    "stages": "Stage 1: torso + computer + one arm on the bench. Stage 2: second arm, grippers, full-body integration.",
    "market": "Indian colleges, labs and start-ups: reproducible build, parts list, policies, support.",
    "cost_summary": f"Desi-Lite upper body (10 arm joints, torso, Pi 5, grippers) -- Rs. {inr(upper_total)} of Rs 1,55,000.",
})
n["components"] = UPPER
n["total_cost_text"] = f"Rs. {inr(upper_total)}"
n["installments"] = [
    {"task": "Stage 1: torso frame, Raspberry Pi 5, CAN buses, power distribution, one arm (5 joints) on the bench",
     "amount": inr(80000)},
    {"task": "Stage 2: second arm, grippers, spares; full-body integration with the legs and demo",
     "amount": inr(upper_total - 80000)},
]
(HERE / "data/neel-desi-upper-v4.json").write_text(json.dumps(n, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("data/neel-desi-upper-v4.json total Rs", inr(upper_total))
for name, cs in (("LOWER", LOWER), ("UPPER", UPPER)):
    for c in cs:
        print(f"  {name} {c['price']:>9} | {c['name']}")
