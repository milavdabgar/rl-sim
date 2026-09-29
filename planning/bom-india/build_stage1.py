#!/usr/bin/env python3
"""stage1_desi_bench.tsv + verified_stage1_<date>.tsv -> STAGE1 order CSV + Markdown (Robu first, then cheapest)."""
import csv, sys
VER = sys.argv[1] if len(sys.argv) > 1 else "verified_stage1_2026-09-29.tsv"
DATE = sys.argv[2] if len(sys.argv) > 2 else "2026-09-29"
st = {}
for l in open(VER):
    f = l.rstrip("\n").split("\t")
    if len(f) >= 4:
        try: p = float(f[1]) if f[1] not in ("None", "") else None
        except ValueError: p = None
        st[f[3]] = (f[0], p)
st["https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6811ZZ"] = ("IN", 1714.27)  # headful-browser check
EST = {"https://in.element14.com/stmicroelectronics/b-g431b-esc1/discovery-kit-electronic-speed/dp/3247670": 2800.0}
STORE = {"robu.in": "Robu", "robodo.in": "Robodo", "xyzhobby.com": "XYZ Hobby", "in.element14.com": "element14 India",
         "sharvielectronics.com": "Sharvi", "quartzcomponents.com": "Quartz Components", "www.amazon.in": "Amazon.in",
         "in.misumi-ec.com": "MISUMI India", "www.industrybuying.com": "IndustryBuying", "thinkrobotics.com": "ThinkRobotics",
         "www.makerbazar.in": "MakerBazar", "robocraze.com": "Robocraze", "roboticsdna.in": "RoboticsDNA"}
items = {}
for l in open("stage1_desi_bench.tsv"):
    if l.startswith("#") or not l.strip(): continue
    item, qty, buy, note, url = l.rstrip("\n").split("\t")
    items.setdefault(item, {"qty": qty, "opts": []})["opts"].append((int(buy), note, url))
rows, total = [], 0
for item, v in items.items():
    ins = []
    for buy, note, url in v["opts"]:
        s, p = st.get(url, ("?", None))
        if s == "IN":
            p = p or EST.get(url)
            ins.append((0 if "robu.in" in url else 1, p or 9e9, p, buy, note, url))
    ins.sort()
    o1 = ins[0] if ins else None; o2 = ins[1] if len(ins) > 1 else None
    cost = (o1[2] or 0) * o1[3] if o1 else 0; total += cost
    rows.append(dict(item=item, qty=v["qty"], o1=o1, o2=o2, cost=cost))
with open(f"STAGE1_desi_bench_order_{DATE}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Item", "Qty needed", "Option 1 store", "Option 1 price (Rs/listing)", "Listings to buy", "Option 1 link",
                "Option 2 store", "Option 2 price", "Option 2 link", "Est. cost (Rs)", "Notes"])
    for r in rows:
        o1, o2 = r["o1"], r["o2"]
        w.writerow([r["item"], r["qty"], STORE[o1[5].split("/")[2]] if o1 else "", f"{o1[2]:.0f}" if o1 and o1[2] else "",
                    o1[3] if o1 else "", o1[5] if o1 else "", STORE[o2[5].split("/")[2]] if o2 else "",
                    f"{o2[2]:.0f}" if o2 and o2[2] else "", o2[5] if o2 else "", f"{r['cost']:.0f}", o1[4] if o1 else ""])
md = [f"# Stage 1 order: Desi-Lite bench kit (2 joints + torque rig) -- stock verified {DATE}", "",
      "Build one standard Berkeley 5010 joint and one D8108 joint (design: planning/desi-biped/cad), measure torque/"
      "backlash/latency, then order Stage 2. Prices per listing (some are packs), GST-inclusive as shown; re-check "
      "stock on order day (`verify_stock.py`). element14's price is estimated from Evelta's list price. The Bambu P1S "
      "is ordered with the testbeds project.", "", "| Item | Qty | Option 1 | Option 2 | Est. (Rs) |", "|---|---|---|---|---|"]
for r in rows:
    o1, o2 = r["o1"], r["o2"]
    c1 = f"[{STORE[o1[5].split('/')[2]]}]({o1[5]}) Rs {o1[2]:.0f} x{o1[3]}" if o1 else "**none**"
    c2 = f"[{STORE[o2[5].split('/')[2]]}]({o2[5]}) Rs {o2[2]:.0f}" if o2 else "*only one in-stock source*"
    md.append(f"| {r['item']} | {r['qty']} | {c1} | {c2} | {r['cost']:,.0f} |")
md += ["", f"**Estimated total: Rs {total:,.0f}**"]
open("STAGE1_desi_bench_order.md", "w").write("\n".join(md) + "\n")
print(f"total Rs {total:,.0f}, {len(rows)} lines")
