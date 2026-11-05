#!/usr/bin/env python3
"""FINAL BOM, all four SSIP projects (2026-10-02) -> BOM_final_<date>.csv, BOM_final.md, SSIP_Final_BOM_All_Four_Projects.tex (-> PDF).

Scope (decided 2026-10-01/02):
  testbeds  Foundational testbeds: v2 lines unchanged + 1 x ST STEVAL-EDUKIT01 reference pendulum rig
  drone     Darshan: 2 x 5" H7 research quads (sim-to-real RL control under measured latency) + 3 global-shutter
            cameras that double as the lab's tracking / human motion-capture system (humanoid imitation data)
  lower     Amir: Desi-Lite humanoid lower body (12-joint legs, whole-robot power, gantry, bench rig)
  upper     Neel: Desi-Lite humanoid upper body (torso, 2 x 5-joint arms, Pi 5, CAN, grippers)
Prices are per listing, GST-inclusive as shown on the store (element14 India shows ex-GST: +18% applied).
Stock verified live 2026-09-28 .. 2026-10-02 (verified_*.tsv, headful-browser checks for Robu/element14/MISUMI).
"""
import csv
import sys

DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-10-07"
GST = 1.18
TITLE = {
    "testbeds": "Foundational Sim-to-Real Control Testbeds and Shared Fabrication (Bhavin)",
    "drone": "Motion Capture and Multi-Robot Platform for Sim-to-Real Robot Learning (Darshan)",
    "lower": "Open-Source Humanoid: RL Walking Legs, Actuators and Test Rigs (Amir)",
    "upper": "Sim-to-Real RL on a Humanoid Robot: Upper Body, Onboard Compute and Control (Neel)",
}
BUDGET = {"testbeds": 116000, "drone": 210500, "lower": 215000, "upper": 155300}   # signed approval forms, 2026-08-24
ROWS = []


def R(proj, sect, item, qty, buy, s1, p1, u1, s2="", p2=None, u2="", note="", status="IN-STOCK"):
    ROWS.append(dict(proj=proj, sect=sect, item=item, qty=qty, buy=buy, s1=s1, p1=p1, u1=u1, s2=s2, p2=p2, u2=u2,
                     note=note, status=status, est=round(p1 * buy) if p1 else 0))


# ---------------- testbeds: v2 lines + EDUKIT01 ----------------
for x in csv.DictReader(open("BOM_v2_2026-09-28.csv")):
    if not x["Project"].startswith("Foundational"):
        continue
    f = lambda k: float(x[k]) if x[k] not in ("", None) else None
    R("testbeds", x["Section"], x["Item"], x["Qty needed"], int(x["Listings to buy"] or 1), x["Option 1 store"],
      f("Option 1 price (Rs, per listing)"), x["Option 1 link"], x["Option 2 store"],
      f("Option 2 price (Rs, per listing)"), x["Option 2 link"], x["Notes"], x["Status"])
for r in ROWS:
    if r["proj"] == "testbeds" and "coupling" in r["item"].lower():   # v2 sources OUT on 2026-10-07
        r.update(s1="Robu", p1=179.0, u1="https://robu.in/product/flexible-coupling-enclasp-metal-bellow-coupling-od20mm-x-l25mm-bore-5x8mm/",
                 s2="Robu (25 mm)", p2=319.0, u2="https://robu.in/product/flexible-aluminium-coupling-od-25mm-x-l-32mm-bore-5x8mm/",
                 note="Robodo/Robocraze couplings out of stock 2026-10-07", est=round(179.0 * r["buy"]))
# 2026-10-30 re-check (verified_final_2026-10-30.tsv): live prices, and option 1 moved to an in-stock listing where it was OUT
TB_2026_10_30 = {
    "Bambu Lab P1S": dict(p1=43499.0),
    "Arduino Nano": dict(p2=217.0),
    "NEMA17": dict(p2=474.0),
    "TMC2209": dict(s1="Robu (Two Trees)", p1=398.0, u1="https://robu.in/product/tmc2209-stepper-motor-driver/",
                    s2="Robu (V2.1)", p2=1219.0, u2="https://robu.in/product/tmc2209-v3-0-stepper-motor-driver-module/",
                    note="One per rig. StepStick with MS1/MS2 pins (firmware: standalone 1/8 step); the Rs 689 Robu listing is OUT 2026-10-30"),
    "AS5600": dict(s1="Sharvi Electronics", p1=135.91, u1="https://sharvielectronics.com/product/as5600-12-bit-magnetic-encoder-sensor-module/",
                   s2="Robu", p2=159.0, u2="https://robu.in/product/magnetic-encoder-sensor-module-as5600/"),
    "608ZZ": dict(s2="Sharvi Electronics", p2=14.25, u2="https://sharvielectronics.com/product/608zz-radial-ball-bearing-for-3d-printer-and-robot/",
                  note="Pendulum pivot and idlers"),
    "coupling": dict(p1=191.0),
    "12V 5A SMPS": dict(s2="Robodo (METEK)", p2=489.0, u2="https://robodo.in/products/12v-5a-60w-dc-switching-switch-power-supply",
                        note="One per rig"),
    "MGN12": dict(note="Cart guide (Prayog India site under maintenance 2026-10-30)"),
    "GT2 belt": dict(item="GT2 open timing belt, 6 mm (2 m length)", qty=1, buy=1,
                     s1="Robodo (2 m)", p1=170.0, u1="https://robodo.in/products/2-meter-x-gt2-open-timing-belt-6mm-width-for-3d-printer",
                     s2="Robodo (1 m)", p2=85.0, u2="https://robodo.in/products/1-meter-x-gt2-open-timing-belt-6mm-width-for-3d-printer",
                     note="Replaces the 610 mm closed loop, which limited travel to +-82 mm: the whole-rail policy (CP003_rail, +-147 mm) needs about 1 m of open belt, ends clamped in the printed cart"),
    "GT2 20T": dict(p1=43.0),
    "SO-101": dict(p1=29999.99, p2=66720.0),
}
for r in ROWS:
    for k, upd in TB_2026_10_30.items():
        if r["proj"] == "testbeds" and k.lower() in r["item"].lower():
            r.update(upd)
            r["est"] = round(r["p1"] * r["buy"])
R("testbeds", "Stage 1: rotary pendulum", "ST STEVAL-EDUKIT01 rotary inverted pendulum kit (reference rig)", 1, 1,
  "Mouser India", round(17245.93 * GST, 2),
  "https://www.mouser.in/en/ProductDetail/STMicroelectronics/STEVAL-EDUKIT01?qs=rI7uf1IzohTpArC5AHUt5Q%3D%3D",
  "element14 India", round(17450.32 * GST, 2),
  "https://in.element14.com/stmicroelectronics/steval-edukit01/evaluation-kit-motor-control/dp/3886271",
  note="Mouser Rs 17,245.93 + 18% GST (price checked by hand 2026-10-30); element14 Rs 17,450.32 + GST, 6 in stock (UK, "
       "4-6 business days). ST eStore USD 180.51 plus shipping and import duty. Validates the pendulum recipe before the DIY rigs")
R("testbeds", "Stage 3: SO-101 arm pair", "Logitech C270 USB webcam (720p 30 fps)", 2, 2, "Computech Store", 2099,
  "https://computechstore.in/product/logitech-c270-hd-webcam/", "mystore.in", 2100,
  "https://www.mystore.in/product/logitech-c270-hd-webcam-hd-720p-30fps-widescreen-hd-video-calling-hd-light-correction-noise-reducing-mic-for-skype-facetime-hangouts-webex-pc-mac-laptop-macbook-tablet-black",
  note="Front + wrist views for LeRobot teleop data and ACT (added 2026-10-28; both listings in stock that day)")

# ---------------- drone (Darshan) ----------------
RCM = "RC Mumbai"
WIRE14 = "https://quartzcomponents.com/products/14awg-silicone-wire-red-1-meter-high-quality-ultra-flexible-for-battery-packs"
d = "drone"
R(d, "Flight control", "Holybro Kakute H7 v1.3 (STM32H743; PX4 / ArduPilot / Betaflight)", 2, 2, "IoTCart", 11052.78,
  "https://iotcart.in/product/holybro-kakute-h7-v13-flight-controller", "Probots (H7 v1.5 stack)", 19699,
  "https://probots.co.in/holybro-kakute-h7-v1-5-stack-tekko32-metal-65a.html",
  "In stock at IoTCart 2026-10-30; no in-stock backup (Robu and Probots OUT, Zbotic H7 v1.5 stack back-order). "
  "Cheaper H743 board: DAKEFPV H743 Pro, Rs 7,299 at Anubis RC (check its Betaflight target before switching)")
R(d, "Propulsion", "AIKON AK32PIN V2 35A 6S 4-in-1 32-bit ESC (bidirectional DShot RPM telemetry)", 2, 2, RCM, 4769,
  "https://rcmumbai.com/products/aikon-ak32pin-v2-4-in-1-35a-6s", note="Only verified in-stock source (Robu 4-in-1s OUT)")
R(d, "Propulsion", "T-Motor Slatts 2306.3 1700KV (6S)", "8 + 1 spare", 9, RCM, 1899,
  "https://rcmumbai.com/products/t-motor-slatts-2306-3-1700kv-fpv-drone-motor-grey", "Robu", 2969,
  "https://robu.in/product/t-motor-slattfpv-2306-3-fpv-motor-grey-1700kv/",
  "Confirm 9 in stock before ordering. Cheaper same-size option: T-Motor Velox V2306 V3 1750KV, Rs 1,499 at Quadkart "
  "(in stock 2026-10-30, saves Rs 3,600); the stand fit absorbs the motor change")
R(d, "Airframe", "5\" carbon frame (Mini Long Range Ultralight) + printed prop guards (lab P1S)", 2, 2, RCM, 2799,
  "https://rcmumbai.com/products/mini-long-range-frame-5-ultralight-fpv", RCM + " (Gordo 5X)", 4999,
  "https://rcmumbai.com/products/shendrones-gordo-5x")
R(d, "Airframe", "HQ Durable 5x4.8x3 props (2CW+2CCW)", 6, 6, RCM, 199,
  "https://rcmumbai.com/products/hq-durable-prop-new-5x4-8x3v1s-2cw-2ccw-color-light-red-poly-carbonate")
R(d, "Power", "6S 1300 mAh 120-160C LiPo", 4, 4, "Anubis RC (Tattu R-Line V6 160C)", 3399,
  "https://anubisrc.com/product/tattu-r-line-v6-1300mah-6s-160c-22-2v-st-lipo-battery-xt60u-f/", "Robu (Orange 130C)", 4159,
  "https://robu.in/product/orange-1300mah-6s-130c-22-2v-ultra-light-lithium-polymer-battery-pack-li-po/",
  "Tattu R-Line V6 is a higher-rated pack for less. CNHL MiniStar 120C (Rs 3,199 RC Mumbai, Rs 2,999 Quadkart) OUT 2026-10-30")
R(d, "Power", "LiPo balance charger (2-6S)", 1, 1, "Quartz Components", 1719,
  "https://quartzcomponents.com/products/imax-b6-80w-6a-charger-discharger-1-6-cells", RCM + " (iCharger 106B+)", 7999,
  "https://rcmumbai.com/products/icharger-106b", "Same charger model as the Desi power line")
R(d, "Power", "XT60 current sensor", 1, 1, RCM, 600, "https://rcmumbai.com/products/hglrc-amass-xt60-current-sensor-1pc")
R(d, "Radio", "RadioMaster Pocket (ExpressLRS)", 1, 1, "Anubis RC (ELRS, charcoal)", 7999,
  "https://anubisrc.com/product/radiomaster-elrs-2-4ghz-pocket-radio-charcoal/", RCM + " (ELRS variant)", 8179.99,
  "https://rcmumbai.com/products/radiomaster-pocket",
  note="ELRS version only: the CC2500 version (Rs 5,600 at RC Mumbai) cannot bind the ELRS receivers")
R(d, "Radio", "RadioMaster XR1 Nano ELRS receiver", 2, 2, "Anubis RC", 1599,
  "https://anubisrc.com/product/radiomaster-xr1-nano-dual-band-expresslrs-receiver/", RCM, 1839,
  "https://rcmumbai.com/products/radiomaster-xr1-nano-multi-frequency-expresslrs-receiver-dual-band")
R(d, "Companion", "Raspberry Pi Zero 2 W", 2, 2, "element14 India", round(1719.56 * GST, 2),
  "https://in.element14.com/raspberry-pi/raspberry-pi-zero-wh-v2/sbc-rpi-zero-2-w-512mb-1ghz/dp/4531088", "Agarwal Electronics (price on request)", None,
  "https://www.agarwalelectronics.com/product/raspberry-pi-zero-2-w/",
  "Rs 1,719.56 + GST, back-order 2026-10-30 (also OUT at Robu, Quartz, Robocraze; Amazon has only the older Zero W). "
  "Option 2 lists it in stock, price on request: phone them", status="BACK-ORDER")
R(d, "Tracking / motion capture", "OV9281 1MP mono global-shutter USB camera (120 fps at 1280x720, M12 lens)", 4, 4, "ThinkRobotics", 3349.99,
  "https://thinkrobotics.com/products/ov9281-1mp-mono-usb-camera-a", "", None, "",
  "4 cameras (2026-11-06; sim: 0.25 cm max error vs 2.9 cm with 3). No C270 alternative: tracking needs the 120 fps global shutter. Overhead AprilTag tracking (drone ground truth) + multi-view human motion capture for Desi imitation data. Replaces the "
  "Arducam OV9281 (Rs 6,963, unavailable on Amazon 2026-10-30), same sensor. Fit the 2.8 mm lenses below")
R(d, "Tracking / motion capture", "M12 2.8 mm board lens (~69 deg horizontal FOV on the OV9281)", 4, 4, "Amazon.in (CALANDIS)", 783,
  "https://www.amazon.in/dp/B0F37M3C8H", "Amazon.in", 816, "https://www.amazon.in/dp/B077P2GVGL",
  "The camera's stock 1.65 mm lens gives ~99 deg; deploy/lab_mocap found 70 deg tracks better than 90 deg. The listed 120 deg is for larger CCTV sensors")
R(d, "Tracking / motion capture", "Camera light stand, 9 ft aluminium (1/4\" screw); AprilTags printed in-house", 4, 4, "Amazon.in (Digitek DLS-9FT)", 599,
  "https://www.amazon.in/dp/B088GXTJM3", "Amazon.in (Sonia LS-250)", 783, "https://www.amazon.in/dp/B078FVPLM2")
R(d, "Test stand", "Thrust/latency stand: 5 kg load cell, HX711, optical RPM sensor", 1, 1, "Quartz / Robocraze", 300,
  "https://quartzcomponents.com/products/hx711-load-cell-amplifier-module", note="Shares the Desi bench-rig design")
R(d, "Safety", "Nylon net 6x10 ft, 30-ply (4 panels = indoor flight cage)", 4, 4, "Amazon.in (Essoti)", 303,
  "https://www.amazon.in/dp/B0BYJY2TDG")
R(d, "Safety", "XT60 pairs + 14 AWG silicone wire", 1, 1, "Quartz Components", 504, WIRE14,
  note="Bundle estimate: 14 AWG wire Rs 139/m + XT60 pigtails Rs 62 each (Quartz; the Robu wire is OUT 2026-10-30)")

# ---------------- humanoid: lower body (Amir) ----------------
L, U = "lower", "upper"
D8108 = ("Robu", 9239, "https://robu.in/product/pro-range-d8108-100kv-cww-brushless-drone-motor/", "Robu (CW listing)", 9239,
         "https://robu.in/product/pro-range-d8108-100kv-cw-brushless-drone-motor")
M5010 = ("Robodo", 1435, "https://robodo.in/products/5010-360kv-high-torque-brushless-motor-for-drone",
         "Robu", 2239, "https://robu.in/product/5010-360kv-high-torque-brushless-motors-multicopter-quadcopter-multi-axis-aircraft/")
# element14 is the only in-stock source on 2026-10-30, at Rs 3,724.07 + GST; Evelta's Rs 2,790.70 (incl. GST) is sold out
ESC = ("element14 India", round(3724.07 * GST, 2),
       "https://in.element14.com/stmicroelectronics/b-g431b-esc1/discovery-kit-electronic-speed/dp/3247670", "Evelta (sold out)", 2790.70,
       "https://evelta.com/b-g431b-esc1-esc-with-stm32g431cb-mcu-pwm-can-uart/")
AS = ("Sharvi", 135.91, "https://sharvielectronics.com/product/as5600-12-bit-magnetic-encoder-sensor-module/", "Robu", 159,
      "https://robu.in/product/magnetic-encoder-sensor-module-as5600/")
CAN = ("Robu", 2086, "https://robu.in/product/usb-to-can-adapter-model-a-stm32-chip-solution-multiple-working-modes-multi-system-compatible/",
       "Robocraze", 2124, "https://robocraze.com/products/waveshare-usb-to-can-a-adapter-stm32-chip-solution-with-multi-working-modes")
MR_Q = ("Quartz Components", 60, "https://quartzcomponents.com/products/m10r5-zz-miniature-deep-groove-ball-bearing-5-10-4-mm-double-metal-shielded-copy",
        "Amazon.in (10-pack)", 730, "https://www.amazon.in/dp/B0H5X4P7J3")
MR_A = ("Amazon.in (XERFU 10-pack)", 730, "https://www.amazon.in/dp/B0H5X4P7J3", "Amazon.in (uxcell 20-pack)", 2542,
        "https://www.amazon.in/dp/B0CM6JWCWP")
B6701 = ("Amazon.in (10-pack)", 1540, "https://www.amazon.in/uxcell-6701-2RS-Groove-Bearings-Double/dp/B082PQ8DC2", "Amazon.in (FastEddy 10-pack)", 3030,
         "https://www.amazon.in/FastEddy-Bearings-12x18x4-Shielded-Bearing/dp/B00LN4F8F4")
B6811 = ("MISUMI India", 1714.27, "https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6811ZZ", "IndustryBuying", 1769,
         "https://www.industrybuying.com/deep-groove-ball-bearings-ntn-PO.BE.DE.182036")
B6809 = ("MISUMI India", 1234.56, "https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6809ZZ", "", None, "")
B6803 = ("MISUMI India", 557.16, "https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6803ZZ", "", None, "")
PLA = ("Robodo", 750, "https://robodo.in/products/black-pla-plus-3d-printer-filament-1-75mm-3d-printing-filaments-1-kg-spool-dimensional-accuracy-0-02-mm",
       "Quartz Components", 785, "https://quartzcomponents.com/products/3d-printing-filaments-pla-1kg-1-75mm-bottel-green")
INS = ("Quartz Components", 43, "https://quartzcomponents.com/products/m3-x-4mm-brass-heat-set-threaded-round-insert-nut-10-pcs",
       "ThinkRobotics", 49.99, "https://thinkrobotics.com/products/brass-heat-set-inserts-for-plastic")
M3K = ("Quartz Components", 252, "https://quartzcomponents.com/products/bolts-and-nuts-kit-m3", "MakerBazar", 289,
       "https://www.makerbazar.in/products/100pcs-assorted-m3-nut-bolt-washer-screw-pack-kits-ss304")


def RR(proj, sect, item, qty, buy, src, note="", status="IN-STOCK"):
    R(proj, sect, item, qty, buy, *src, note=note, status=status)


RR(L, "Actuators", "Pro-Range D8108 100KV motor (knee + ankle pitch)", "4 + 1 spare", 5, D8108,
   "Robu shows no count; Stage 1 buys 2, confirm 3 more before Stage 2")
RR(L, "Actuators", "5010 360KV motor (hips + ankle roll)", "8 + 1 spare", 9, M5010, "Robodo in stock 2026-10-30 (Robu rose to Rs 2,239); XYZ Hobby also IN")
RR(L, "Actuators", "ST B-G431B-ESC1 FOC driver (CAN)", "12 + 1 spare", 13, ESC, "element14 in stock (UK, 4-6 days) at Rs 3,724.07 + GST; Evelta Rs 2,790.70 sold out 2026-10-30 -- buy there if it restocks")
RR(L, "Sensing", "AS5600 magnetic encoder", 13, 13, AS)
R(L, "Sensing", "BNO085 9-DOF IMU", 1, 1, "Robocraze", 2089,
  "https://robocraze.com/products/bno085-9-dof-orientation-imu-sensor-fusion-nano-breakout-board", "Robocraze (7Semi)", 2320,
  "https://robocraze.com/products/bno085-imu-9-dof-orientation-qwiic-fusion-breakout-7semi")
RR(L, "Sensing", "USB-CAN adapter (leg bus + bench)", 2, 2, CAN)
RR(L, "Gearbox bearings", "MR106ZZ 6x10x3 (Quartz singles, 81 in stock)", 81, 81, MR_Q)
RR(L, "Gearbox bearings", "MR106ZZ 6x10x3 (10-packs, remainder)", 90, 9, MR_A, "171 total = 12 joints x 13 + spares")
RR(L, "Gearbox bearings", "6701 12x18x4", 30, 3, B6701)
RR(L, "Gearbox bearings", "6811ZZ 55x72x9 (D8108 joints)", 10, 10, B6811, "MISUMI ships <= 5 days")
RR(L, "Gearbox bearings", "6809ZZ 45x58x7 (5010 joints)", 18, 18, B6809, "Berkeley BOM: 6809 on the 5010 actuator")
RR(L, "Gearbox bearings", "6803ZZ 17x26x5 (leg pitch linkages)", 6, 6, B6803)
RR(L, "Printing & fasteners", "PLA+ filament 1 kg", 5, 5, PLA)
RR(L, "Printing & fasteners", "M3 brass heat-set inserts (pack of 10)", 360, 36, INS)
RR(L, "Printing & fasteners", "M3 fastener assortment kit", 3, 3, M3K)
R(L, "Printing & fasteners", "6 mm steel dowel pins, pack of 10 (output rollers)", 20, 2, "ThinkRobotics", 149.99,
  "https://thinkrobotics.com/products/dowel-pins-assembly-pins", "ThinkRobotics (SS)", 149.99,
  "https://thinkrobotics.com/products/stainless-steel-dowel-pins-assembly-pins-pack-of-10")
R(L, "Power (whole robot)", "24V 10A 240W SMPS (tethered trials)", 2, 2, "Robodo", 885,
  "https://robodo.in/products/maxicom-24v-10a-switching-switch-power-supply", "Sharvi", 935,
  "https://sharvielectronics.com/product/24v-10a-smps-240w-dc-metal-power-supply-non-water-proof/")
R(L, "Power (whole robot)", "6S 5200 mAh 35C LiPo (robot battery, Orange)", 1, 1, "Robu", 6819, "https://robu.in/product/orange-5200mah-6s-35c-22-2-v-lithium-polymer-battery-pack-li-po-copy/")
R(L, "Power (whole robot)", "LiPo balance charger", 1, 1, "Quartz Components", 1719, "https://quartzcomponents.com/products/imax-b6-80w-6a-charger-discharger-1-6-cells")
R(L, "Power (whole robot)", "Emergency stop button (22 mm)", 1, 1, "Quartz Components", 67, "https://quartzcomponents.com/products/emergency-off-22-5-mm-new", "", None, "")
R(L, "Power (whole robot)", "XT60 pairs + 14 AWG silicone wire", 1, 1, "Quartz Components", 678, WIRE14,
  note="Bundle estimate: 14 AWG wire Rs 139/m + XT60 pigtails Rs 62 each (Quartz; the Robu wire is OUT 2026-10-30)")
R(L, "Safety gantry", "4040 aluminium T-slot profile (1 m)", 6, 6, "Robokits (black)", 1114,
  "https://robokits.co.in/mechanical-parts/aluminium-profile-accessories/astro-black-anodized-heavy-duty-industrial-aluminium-alloy-4040-t-slot-profile",
  "Robokits (silver)", 1177,
  "https://robokits.co.in/mechanical-parts/aluminium-profile-accessories/astro-anodized-heavy-duty-industrial-grade-aluminium-4040-t-slot-profile")
R(L, "Safety gantry", "T-nuts (pack of 10)", 4, 4, "ThinkRobotics", 120, "https://thinkrobotics.com/products/hammer-drop-in-t-nut")
R(L, "Bench torque rig", "5 kg load cell + HX711 + Arduino Nano", 1, 1, "Robodo / Quartz", 328,
  "https://quartzcomponents.com/products/hx711-load-cell-amplifier-module")

# ---------------- humanoid: upper body (Neel) ----------------
RR(U, "Actuators", "Pro-Range D8108 100KV motor (shoulder pitch)", 2, 2, D8108)
RR(U, "Actuators", "5010 360KV motor (shoulder roll/yaw, elbow)", "8 + 1 spare", 9, M5010)
RR(U, "Actuators", "ST B-G431B-ESC1 FOC driver (CAN)", 10, 10, ESC,
   "No separate spare: the lower body's spare covers both halves (same robot); keeps the upper body inside its approved budget")
RR(U, "Sensing", "AS5600 magnetic encoder", 11, 11, AS)
RR(U, "Gearbox bearings", "MR106ZZ 6x10x3 (10-packs)", 140, 14, MR_A)
RR(U, "Gearbox bearings", "6701 12x18x4", 20, 2, B6701)
RR(U, "Gearbox bearings", "6811ZZ 55x72x9 (shoulder pitch)", 4, 4, B6811)
RR(U, "Gearbox bearings", "6809ZZ 45x58x7 (5010 arm joints)", 16, 16, B6809)
R(U, "Compute & bus", "Raspberry Pi 5 8 GB (onboard computer)", 1, 1, "Robu", 19999, "https://robu.in/product/raspberry-pi-5-model-8gb/",
  "Robodo", 19750, "https://robodo.in/products/raspberry-pi-5-model-8gb")
R(U, "Compute & bus", "Raspberry Pi 5 active cooler", 1, 1, "Quartz Components", 452, "https://quartzcomponents.com/products/official-raspberry-pi-5-active-cooler")
RR(U, "Compute & bus", "USB-CAN adapter (arm bus + spare)", 2, 2, CAN)
R(U, "Compute & bus", "USB 3.0 hub, 4-port", 2, 2, "Sharvi", 192.45, "https://sharvielectronics.com/product/4-port-usb-hub-3-0-usb/",
  "Robocraze", 245, "https://robocraze.com/products/smartelex-usb-hub-with-4x-usb-2-0-ports")
R(U, "Grippers", "Metal gripper claw (MG995/MG996 size)", 2, 2, "Robodo", 385, "https://robodo.in/products/metal-mechanical-arm-gripper-claw-for-mg995-sg5010-servo")
R(U, "Grippers", "MG996R metal-gear servo", 2, 2, "Quartz Components", 259, "https://quartzcomponents.com/products/mg996",
  "MakerBazar", 239, "https://www.makerbazar.in/products/towerpro-mg996r-digital-high-torque-servo-motor")
R(U, "Torso frame", "2020 V-slot profile 1 m", 2, 2, "Robokits", 414,
  "https://robokits.co.in/robot-parts/aluminium-profile-accessories/black-anodized-aluminium-2020-v-slot-profile-1meter")
R(U, "Torso frame", "2020 cast corner bracket (pack of 4)", 24, 6, "Robu (EasyMech)", 239, "https://robu.in/product/easymech-cast-corner-bracket-for-20x20-aluminium-profile-silver-4-pcs/", "Robu (L-plate)", 125, "https://robu.in/product/easymech-l-shape-corner-bracket-plate-for-2020-series-aluminium-profile/",
  "L-plate OUT 2026-10-30")
R(U, "Torso frame", "M5 drop-in T-nut (pack of 10)", 3, 3, "Robocraze", 125, "https://robocraze.com/products/hammer-drop-in-t-nut-m5-10-6-t")
R(U, "Power distribution", "24V/12V-to-5V 5A converter (XY-3606)", 2, 2, "Robocraze", 139,
  "https://robocraze.com/products/24v-12v-to-5v-5a-power-module-dc-dc-xy-3606-step-down-converter-with-usb-fast-charging",
  "Zbotic", 132.16, "https://zbotic.in/product/12v-24v-to-5v-5a-power-module-dc-dc-xy-3606-power-converter/")
R(U, "Power distribution", "100V/50A volt-amp meter", 1, 1, "Robodo", 369, "https://robodo.in/products/0-28-inch-digital-voltmeter-ammeter-dc-100v-50a-led-amp-volt-meter-1-pcs")
R(U, "Power distribution", "ACS712 20A current sensor", 1, 1, "Zbotic", 81.42, "https://zbotic.in/product/acs712-20a-range-current-sensor-module/",
  "Quartz Components (30A)", 71, "https://quartzcomponents.com/products/acs712-30a-current-sensor-module")
RR(U, "Printing & fasteners", "PLA+ filament 1 kg", 4, 4, PLA)
RR(U, "Printing & fasteners", "M3 brass heat-set inserts (pack of 10)", 240, 24, INS)
RR(U, "Printing & fasteners", "M3 fastener assortment kit", 2, 2, M3K)

# The same part on voltomni.com: BOM item (substring, first match wins) -> voltomni SKU
VOLTOMNI_SKU = [
    ("Bambu Lab P1S", "BBL-P1S"), ("Arduino Nano", "NANO-CH340"), ("NEMA17", "NEMA17-40"), ("TMC2209", "TMC2209"),
    ("AS5600", "AS5600"), ("608ZZ", "BRG-608"), ("flexible shaft coupling", "COUPLING-5X8"), ("12V 5A SMPS", "SMPS-12V-5A"),
    ("MGN12", "MGN12-400"), ("GT2 open timing belt", "GT2-BELT-1M"), ("GT2 20T", "GT2-PULLEY-20T"), ("2020 V-slot", "VSLOT-2020-1M"),
    ("Limit switch", "LIMIT-KW10"), ("M3 fastener", "M3-KIT"), ("PLA+ filament", "PLAP-1KG-BLACK"), ("SO-101 arm kit", "SO101-KIT"),
    ("STEVAL-EDUKIT01", "STEVAL-EDUKIT01"), ("Logitech C270", "WEBCAM-C270"), ("Kakute H7", "KAKUTE-H7"), ("AIKON", "ESC-AK32-35A"),
    ("Slatts", "MOTOR-2306-1700"), ("5\" carbon frame", "FRAME-5-MLR"), ("HQ Durable", "PROP-5X48X3-4"), ("6S 1300", "LIPO-6S-1300"),
    ("LiPo balance charger", "CHG-IMAX-B6"), ("XT60 current sensor", "XT60-CURRENT"), ("RadioMaster Pocket", "RM-POCKET-ELRS"),
    ("XR1 Nano", "RX-XR1-NANO"), ("Raspberry Pi Zero 2 W", "RPI-ZERO2W"), ("OV9281", "CAM-OV9281-USB"), ("M12 2.8 mm", "LENS-M12-2.8"),
    ("Camera light stand", "STAND-9FT"), ("load cell", "LOADCELL-5KG"), ("Nylon net", "NET-6X10"), ("XT60 pairs", "XT60-PAIR"),
    ("D8108", "MOTOR-D8108"), ("5010 360KV", "MOTOR-5010-360KV"), ("B-G431B-ESC1", "ESC-BG431B"), ("BNO085", "BNO085-BRK"),
    ("USB-CAN", "USB-CAN-A"), ("MR106ZZ 6x10x3 (Quartz singles", "BRG-MR106"), ("MR106ZZ", "BRG-MR106-10"), ("6701", "BRG-6701-10"),
    ("6811ZZ", "BRG-6811"), ("6809ZZ", "BRG-6809"), ("6803ZZ", "BRG-6803"), ("heat-set inserts", "INSERT-M3-10"),
    ("24V 10A", "SMPS-24V-10A"), ("6S 5200", "LIPO-6S-5200"), ("Emergency stop", "ESTOP-22"), ("4040 aluminium", "TSLOT-4040-1M-BLK"),
    ("T-nuts (pack of 10)", "TNUT-4040-M5-10"), ("Raspberry Pi 5 8 GB", "RPI5-8GB"), ("Raspberry Pi 5 active cooler", "RPI5-COOLER"),
    ("USB 3.0 hub", "USB3-HUB-4P"), ("gripper claw", "GRIPPER-MG995"), ("MG996R", "MG996R"), ("corner bracket", "BRACKET-2020-4"),
    ("M5 drop-in T-nut", "TNUT-2020-M5-10"), ("XY-3606", "BUCK-XY3606"), ("volt-amp meter", "VAMETER-100V50A"), ("ACS712", "ACS712-20A"),
]

# ---------------- options L1, L2, L3 ----------------
# Every line lists its three cheapest options and voltomni.com is always one of them. Options are compared on what
# the line costs delivered: GST-inclusive price x listings + shipping to Palanpur (GJ 385001) for that line ordered
# on its own, in stock first. Candidates: the BOM's own two listings, the other same-item listings voltomni tracks
# (voltomni_listings.tsv, from its live supplier database) and voltomni itself (voltomni_products.tsv).
# The estimate uses L1, shipping included.
VOLTOMNI = {sku: (slug, float(price), stock == "IN", int(grams)) for sku, slug, price, stock, grams in
            (l.rstrip("\n").split("\t") for l in open("voltomni_products.tsv") if not l.startswith("#"))}
STOCK = {}   # url -> IN / OUT / ?; the live checks first, then voltomni's fresher listing data
for l in open(f"verified_final_{DATE}.tsv"):
    f = l.rstrip("\n").split("\t")
    if len(f) >= 4:
        STOCK[f[3]] = f[0]
VLIST = {}
for l in open("voltomni_listings.tsv"):
    if l.startswith("#"):
        continue
    sku, store, url, price, pack, avail, _ = l.rstrip("\n").split("\t")
    VLIST.setdefault(sku, []).append((store, float(price), url, float(pack)))
    STOCK[url] = avail
# Robokits' MGN12 page says "Pre Order" (2026-10-30) although its stock reader counts it as available
STOCK["https://robokits.co.in/mechanical-parts/cnc-router-xyz-axis-part/astro-lm-guide-rail-block/lm-guideways-miniature-linear-guide-linear-slider-400mm-mgn12-mgn12h"] = "PRE-ORDER"
# Shipping: real cart quotes (Shopify and WooCommerce stores; shipping_quotes_<DATE>.tsv), else the store's rule:
# (free at or above Rs, fee below, assumed?). Assumed fees are marked "~" in the outputs.
QUOTES = {}
for l in open(f"shipping_quotes_{DATE}.tsv"):
    f = l.rstrip("\n").split("\t")
    if not l.startswith("#") and f[2] != "":
        QUOTES[(f[0], f[1])] = float(f[2])
SHIP_RULES = {
    "Robu": (999, 99, True),             # "Free Delivery Above ₹999" on its product pages; the fee below is not published
    "Amazon.in": (499, 40, True),        # Amazon-fulfilled free delivery from Rs 499
    "MISUMI India": (0, 0, False),       # free ground delivery anywhere in India
    "element14 India": (0, 0, True), "Mouser India": (0, 0, True), "IndustryBuying": (0, 0, True),
    "Quartz Components": (500, 50, False), "Robocraze": (999, 0, False), "ThinkRobotics": (1999, 95, False),
    "MakerBazar": (999, 60, False), "Sharvi": (None, 85, False), "Sharvi Electronics": (None, 85, False),
    "RC Mumbai": (None, 150, False),     # by weight; 150-300 quoted
    "Robokits": (None, 150, True),       # by weight at checkout
}
SHIP_DEFAULT = (None, 100, True)
VOLTOMNI_GJ = (500, 49, 500, 25)        # voltomni Gujarat standard: Rs 49 up to 500 g, Rs 25 per further 500 g


def shipping(store, url, buy, line_cost):
    if (url, str(buy)) in QUOTES:
        return QUOTES[(url, str(buy))], False
    free, fee, assumed = SHIP_RULES.get(store.split(" (")[0], SHIP_DEFAULT)
    return (0.0 if free is not None and line_cost >= free else float(fee)), assumed


def voltomni_shipping(grams):
    base_g, base, slab_g, slab = VOLTOMNI_GJ
    return float(base + -(-max(0, grams - base_g) // slab_g) * slab)


# Robokits and MISUMI list before GST (voltomni's supplier check, 2026-10-09); element14 and Mouser are already +18% above
EX_GST = ("Robokits", "MISUMI")
UNITS = {"GT2 open timing belt": 2}                    # voltomni units per BOM listing (it sells the belt by the metre)
BUNDLES = {"XT60 pairs": [("XT60-PAIR", 2), ("SIL-14AWG-RED", 1), ("SIL-14AWG-BLK", 1)]}   # as voltomni's project lists it
NO_ALTS = ("XT60 pairs", "load cell")                  # bundle lines: no single-item alternatives
DROP = (("Quartz singles", "Amazon.in"), ("2020 V-slot", "Amazon.in"),   # pack listings that are not one BOM listing
        ("GT2 open timing belt", "Robodo (1 m)"))                        # half the length the line needs
# Third sources found 2026-10-30 for lines that had a single supplier: (store, price per listing incl. GST, url,
# BOM units per listing; a pack listing is bought ceil(units / pack) times)
EXTRA = {
    "GT2 open timing belt": [("Amazon.in (2 m)", 299, "https://www.amazon.in/dp/B0FBLF71KQ", 1)],
    "MR106ZZ 6x10x3 (Quartz singles": [("Amazon.in (Invento 10-pack)", 660, "https://www.amazon.in/dp/B07HKQS8F1", 10)],
    "6809ZZ": [("Amazon.in (generic, not NSK)", 650, "https://www.amazon.in/dp/B0GMXZ6D75", 1)],
    "6803ZZ": [("Amazon.in (XERFU 10-pack, not NSK)", 650, "https://www.amazon.in/dp/B0HCM8KDG1", 10)],
    "gripper claw": [("Amazon.in (Robodo)", 545, "https://www.amazon.in/dp/B07DDHMXBT", 1)],
    "M5 drop-in T-nut": [("Amazon.in (10 T-nuts + screws)", 293, "https://www.amazon.in/dp/B08QVJQPLH", 1)],
    "Raspberry Pi 5 active cooler": [("Sharvi", 469.67, "https://sharvielectronics.com/product/official-raspberry-pi-5-active-cooler/", 1),
                                     ("Robocraze", 518, "https://robocraze.com/products/raspberry-pi-active-cooler", 1)],
    "LiPo balance charger": [("Sharvi", 1800, "https://sharvielectronics.com/product/imax-b6-80w-6a-charger-discharger-1-6-cells/", 1)],
    "volt-amp meter": [("Zbotic", 139.24, "https://zbotic.in/product/0-28-100v-50a-dual-led-voltmeter-ammeter-bluered/", 1)],
    "Emergency stop": [("Sharvi (LAY37)", 175, "https://sharvielectronics.com/product/660vac-10a-lay37-dpst-emergency-stop-push-button-switch/", 1)],
    "6S 5200": [("Robocraze (Bonka 35C)", 9030, "https://robocraze.com/products/bonka-5200mah-35c-6s1p-22-2v-lipo-battery", 1)],
}
RANK = {"IN": 0, "?": 1, "PRE-ORDER": 1, "OUT": 2}
TAG = {"IN": "", "?": " (unverified)", "PRE-ORDER": " (pre-order)", "OUT": " (out of stock)"}

for r in ROWS:
    r["opts"], r["vurl"] = [], ""
    if r["status"] == "CONTINGENCY":
        continue
    item, buy = r["item"], r["buy"]
    cands = []                          # (store, price per listing, url, stock, shipping, assumed, listings to buy)

    def add(s, p, u, per=1):
        n = -(-buy // per)
        ship, assumed = shipping(s, u, n, p * n)
        cands.append((s, p, u, STOCK.get(u, "?"), ship, assumed, n))

    for s, p, u in ((r["s1"], r["p1"], r["u1"]), (r["s2"], r["p2"], r["u2"])):
        if not p or any(k in item and s.startswith(st) for k, st in DROP):
            continue
        add(s, round(p * GST, 2) if s.startswith(EX_GST) else p, u)
    sku = next((k_sku for k, k_sku in VOLTOMNI_SKU if k.lower() in item.lower()), None)
    factor = next((n for k, n in UNITS.items() if k in item), 1)
    if sku and not any(k in item for k in NO_ALTS):
        seen = {c[2] for c in cands}
        for store, price, url, pack in VLIST.get(sku, []):
            if pack * factor == 1 and url not in seen:
                add(store, price, url)
                seen.add(url)
    for k, extras in EXTRA.items():
        if k in item:
            for s, p, u, per in extras:
                add(s, p, u, per)
    key = lambda c: (RANK[c[3]], c[1] * c[6] + c[4])
    opts = sorted(cands, key=key)[:2]
    if sku:
        slug, vprice, buyable, grams = VOLTOMNI[sku]
        grams *= factor * buy
        bundle = next((b for k, b in BUNDLES.items() if k in item), None)
        if bundle:
            vprice = sum(VOLTOMNI[s][1] * n for s, n in bundle)
            buyable = all(VOLTOMNI[s][2] for s, _ in bundle)
            grams = sum(VOLTOMNI[s][3] * n for s, n in bundle) * buy
        # voltomni is only as available as the suppliers behind it (its stock reader counts pre-orders as stock)
        vstock = "IN" if buyable else "OUT"
        if vstock == "IN" and VLIST.get(sku) and not bundle:
            vstock = min((STOCK.get(u, "?") for _, _, u, _ in VLIST[sku]), key=RANK.get)
        r["vurl"] = f"https://voltomni.com/p/{slug}"
        opts = sorted(opts + [("Voltomni", vprice * factor, r["vurl"], vstock, voltomni_shipping(grams), False, buy)], key=key)
    r["opts"] = opts
    r["est"] = round(opts[0][1] * opts[0][6] + opts[0][4])

# spares/contingency lines to land each humanoid project at its v4 total
for proj, target in (("lower", 205000), ("upper", 150000)):
    tot = sum(r["est"] for r in ROWS if r["proj"] == proj)
    if tot > target:   # 2026-10-30: the ESC price rise used up the contingency; show the real total, never a negative line
        print(f"WARNING {proj}: line items Rs {tot:,.0f} exceed the v4 total Rs {target:,}; contingency set to 0")
    R(proj, "Spares & contingency", "Spare drivers/bearings, re-prints, connectors, fall damage", 1, 1, "various", max(target - tot, 0), "",
      status="CONTINGENCY")

# 2026-11-06: no 3D printer under a POC grant (it belongs to a separate SSIP equipment grant, which takes longer): printed
# parts go to a print vendor, paid from Darshan's grant, and the filament lines go too. Estimate: ~4 kg of humanoid parts
# (0.12 kg per actuator x 14 + ~2 kg structure, DESIGN.md) + ~2 kg of re-prints after fit tests, ~0.7 kg testbeds
# (pendulum set 142 cm3 each, cart-pole cart), ~0.3 kg drone guards and mounts = ~7 kg at ~Rs 5-6/g with order fees.
ROWS[:] = [r for r in ROWS if not ("Bambu Lab P1S" in r["item"] or "PLA+ filament" in r["item"])]
R("drone", "Shared pool", "3D printing by a vendor for all four projects (~7 kg PLA/PETG incl. fit-test re-prints)", 1, 1,
  "vendor (quote with STLs)", 45000, "", note="Humanoid gearboxes and links, pendulum and cart-pole parts, drone guards; "
  "first a fit-test batch (bearing seats, insert holes, the pendulum tip-mass pocket)", status="CONTINGENCY")

# 2026-11-06: Darshan's grant is Rs 1,00,500 above the estimate used since v2; the committee lets a team buy parts useful
# to other SSIP projects, so the rest is held for the humanoid until the actuator bench test says what it needs.
R("drone", "Shared pool", "Drone crash spares: props, motors, arms, batteries (estimate)", 1, 1, "various", 15000, "", status="CONTINGENCY")
tot = sum(r["est"] for r in ROWS if r["proj"] == "drone")
R("drone", "Shared pool", "Humanoid joint reserve for imitation-learning trials: extra actuators or spare joints, by bench result", 1, 1,
  "various", BUDGET["drone"] - tot, "", note="Released after the Stage 1 bench test; shared with the lower- and upper-body projects",
  status="CONTINGENCY")

for r in ROWS:                                         # contingency lines are added after the options
    r.setdefault("opts", []); r.setdefault("vurl", "")

# ---------------- outputs ----------------
COLS = ["Project", "Section", "Item", "Qty needed", "Listings to buy", "Status"] + \
       [f"L{i} {c}" for i in (1, 2, 3) for c in ("store", "price (Rs/listing, GST incl.)", "shipping for the line (Rs)", "link", "stock")] + ["Est. cost (Rs)", "Notes"]
with open(f"BOM_final_{DATE}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(COLS)
    for r in ROWS:
        cells = []
        for i in range(3):
            s, p, u, st, sh, assumed, n = r["opts"][i] if i < len(r["opts"]) else ("", None, "", "", None, False, 0)
            cells += [s, f"{p:.2f}" if p else "", "" if sh is None else f"{'~' if assumed else ''}{sh:.0f}", u, st]
        w.writerow([TITLE[r["proj"]], r["sect"], r["item"], r["qty"], r["buy"], r["status"]] + cells + [r["est"], r["note"]])


def opt_text(o):
    s, p, u, st, sh, assumed, n = o
    ship = f"{'~' if assumed else ''}free ship." if sh == 0 else f"+ {'~' if assumed else ''}Rs {sh:,.0f} ship."
    return f"{s} Rs {p:,.0f} {ship}{TAG[st]}"


def inr(n):
    s = str(int(round(n)))
    if len(s) <= 3:
        return s
    h, t = s[:-3], s[-3:]
    p = []
    while len(h) > 2:
        p.insert(0, h[-2:]); h = h[:-2]
    return ",".join(([h] if h else []) + p + [t])


totals = {p: sum(r["est"] for r in ROWS if r["proj"] == p) for p in TITLE}
md = [f"# Final BOM -- all four SSIP projects (stock verified {DATE})", "",
      "Prices per listing, GST included (element14, Mouser, MISUMI and Robokits list before GST: +18% applied). Each line: L1-L3 = its three cheapest options by delivered cost (price x listings + shipping to Palanpur for that line on its own; real cart quotes where available, ~ = store rule or assumed), in stock first; voltomni.com is always one of them. Estimates use L1 incl. shipping. Stock changes daily: re-run `verify_stock.py` on order day.", "",
      "| Project | Estimated (Rs) | Approved (Rs) |", "|---|---|---|"]
md += [f"| {TITLE[p]} | {inr(totals[p])} | {inr(BUDGET[p])} |" for p in TITLE]
md += [f"| **Total** | **{inr(sum(totals.values()))}** | **{inr(sum(BUDGET.values()))}** |", ""]
for p in TITLE:
    md += [f"## {TITLE[p]} -- Rs {inr(totals[p])} of {inr(BUDGET[p])}", "",
           "| Section | Item | Qty | Buy | L1 | L2 | L3 | Est. (Rs) | Notes |", "|---|---|---|---|---|---|---|---|---|"]
    for r in ROWS:
        if r["proj"] != p:
            continue
        ls = [f"[{opt_text(o)}]({o[2]})" if o[2] else opt_text(o) for o in r["opts"]] + ["--"] * (3 - len(r["opts"]))
        md.append(f"| {r['sect']} | {r['item']} | {r['qty']} | {r['buy']} | {ls[0]} | {ls[1]} | {ls[2]} | {inr(r['est'])} | {r['note']} |")
    md.append("")
open("BOM_final.md", "w").write("\n".join(md) + "\n")


def tex(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}"), ("·", r"$\cdot$"), ("≤", r"$\le$")):
        s = s.replace(a, b)
    return s


def href(u, t):
    return r"\href{" + u.replace("%", r"\%").replace("#", r"\#") + "}{" + tex(t) + "}" if u else tex(t)


T = [r"""\documentclass[9pt,a4paper,landscape]{extarticle}
\usepackage[margin=1.2cm]{geometry}\usepackage{longtable,booktabs,array}\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}\usepackage{fontspec}\setmainfont{DejaVu Sans}\renewcommand{\arraystretch}{1.15}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\begin{document}""",
     r"{\Large\textbf{Final Bill of Materials -- four SSIP projects}}\\[2pt] GP Palanpur RL Lab \quad stock verified " + DATE +
     r" \quad (prices incl.\ GST; element14, Mouser, MISUMI and Robokits list before GST: +18\% applied; stock changes daily -- re-check on order day)\\[2pt]",
     r"L1, L2, L3: each line\textquotesingle s three cheapest options, sorted by delivered cost (price incl.\ GST x listings + shipping to Palanpur"
     r" for that line on its own; in stock first). One is always voltomni.com (project kits: \href{https://voltomni.com/projects}{voltomni.com/projects})."
     r" Shipping is a real cart quote where the store gives one; \textasciitilde{} marks a fee from the store\textquotesingle s rule or assumed. Estimates use L1 incl.\ shipping.\\[6pt]",
     r"\begin{tabular}{@{}lrr@{}}\toprule Project & Estimated (Rs) & Approved (Rs)\\\midrule"]
T += [f"{tex(TITLE[p])} & {inr(totals[p])} & {inr(BUDGET[p])}\\\\" for p in TITLE]
T += [r"\midrule\textbf{Total} & \textbf{" + inr(sum(totals.values())) + r"} & \textbf{" + inr(sum(BUDGET.values())) +
      r"}\\\bottomrule\end{tabular}"]
for p in TITLE:
    T += [r"\clearpage\section*{" + tex(TITLE[p]) + " -- Rs " + inr(totals[p]) + "}",
          r"\begin{longtable}{@{}L{2.4cm}L{4.6cm}L{1.0cm}L{0.6cm}L{3.3cm}L{3.3cm}L{3.3cm}rL{3.4cm}@{}}\toprule",
          r"Section & Item & Qty & Buy & L1 & L2 & L3 & Est. & Notes\\\midrule\endhead"]
    for r in ROWS:
        if r["proj"] != p:
            continue
        ls = [href(o[2], opt_text(o)) for o in r["opts"]] + ["--"] * (3 - len(r["opts"]))
        T.append(f"{tex(r['sect'])} & {tex(r['item'])} & {tex(r['qty'])} & {r['buy']} & {ls[0]} & {ls[1]} & {ls[2]} & {inr(r['est'])} & {tex(r['note'])}\\\\")
    T += [r"\midrule\multicolumn{7}{r}{\textbf{Estimated total}} & \textbf{" + inr(totals[p]) + r"} & \\\bottomrule\end{longtable}"]
T.append(r"\end{document}")
open("SSIP_Final_BOM_All_Four_Projects.tex", "w", encoding="utf-8").write("\n".join(T) + "\n")
for p in TITLE:
    print(f"{p:9} Rs {inr(totals[p]):>9} / {inr(BUDGET[p]):>9}  ({sum(1 for r in ROWS if r['proj'] == p)} lines)")
print("total", inr(sum(totals.values())), "/", inr(sum(BUDGET.values())))
