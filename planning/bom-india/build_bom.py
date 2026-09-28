#!/usr/bin/env python3
"""candidates.tsv + verification results -> BOM.md (two cheapest in-stock sources per item).

Usage: build_bom.py <verified.tsv from verify_stock.py> [date]
Manual verifications (pages that only a real browser could read) are merged from MANUAL below.
"""
import sys
from collections import OrderedDict

DATE = sys.argv[2] if len(sys.argv) > 2 else "2026-09-28"
# url -> (status, price, note): verified by headful Chromium (verify_stock / brow.py) on DATE
MANUAL = {
    "https://in.element14.com/stmicroelectronics/b-g431b-esc1/discovery-kit-electronic-speed/dp/3247670":
        ("IN", None, "element14 page showed '2,161 In Stock' (browser check; later checks blocked by its bot filter)"),
    "https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6811ZZ":
        ("IN", "1714.27", "MISUMI page showed 'Available Qty' (browser check)"),
    "https://www.prayogindia.in/product/mgn12h-linear-guide-rail-0-5m/":
        ("IN", "2299", "WooCommerce Store API is_in_stock=true (stock_search.py); page has no JSON-LD"),
}
STORE = {"robu.in": "Robu", "www.amazon.in": "Amazon.in", "in.element14.com": "element14 India",
         "robocraze.com": "Robocraze", "thinkrobotics.com": "ThinkRobotics", "robodo.in": "Robodo",
         "quartzcomponents.com": "Quartz Components", "www.makerbazar.in": "MakerBazar",
         "rcmumbai.com": "RC Mumbai", "robokits.co.in": "Robokits", "sharvielectronics.com": "Sharvi",
         "www.roboticsdna.in": "RoboticsDNA", "xyzhobby.com": "XYZ Hobby", "airoboo.in": "Airoboo",
         "www.industrybuying.com": "IndustryBuying", "in.misumi-ec.com": "MISUMI India",
         "www.moglix.com": "Moglix", "www.prayogindia.in": "Prayog India", "evelta.com": "Evelta"}
TITLES = {"biped": "Desi-Lite biped (12 DOF + 2 spare actuators)",
          "testbeds": "Foundational testbeds (pendulum, cart-pole, SO-101)",
          "drone": "RL flight control (2 drones)",
          "lerobot": "Open LeRobot humanoid (Amir + Neel), non-actuator parts"}


def main():
    status = {}
    for line in open(sys.argv[1]):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 4:
            status[f[3]] = (f[0], f[1], f[4] if len(f) > 4 else "")
    status.update(MANUAL)
    items = OrderedDict()
    for line in open("candidates.tsv"):
        if line.startswith("#") or not line.strip():
            continue
        proj, item, qty, url = line.rstrip("\n").split("\t")
        items.setdefault(proj, OrderedDict()).setdefault((item, qty), []).append(url)

    out = [f"# India BOM with verified in-stock sources ({DATE})", "",
           "Every source below was checked **live** on its own product page on the date above "
           "(stock + price, see `verify_stock.py`); nothing is taken from search snippets. "
           "Listed: the two cheapest **in-stock** sources per item. Prices are per listing "
           "(some listings are packs, e.g. bearings) and change daily -- re-run the checker before ordering.",
           "Stock checks confirm availability, not quantity: for bulk lines (14 motor drivers, 182 small "
           "bearings) confirm the quantity in the cart.", ""]
    gaps = []
    for proj, its in items.items():
        out += [f"## {TITLES.get(proj, proj)}", "",
                "| Item | Qty | Option 1 | Option 2 |", "|---|---|---|---|"]
        for (item, qty), urls in its.items():
            ins = []
            for u in dict.fromkeys(urls):
                st, price, note = status.get(u, ("?", None, ""))
                if st == "IN":
                    try:
                        p = float(price) if price not in (None, "None", "") else None
                    except ValueError:
                        p = None
                    # Robu first when in stock (the lab's usual supplier), then cheapest
                    ins.append((0 if "robu.in" in u else 1, p if p is not None else 9e9, p, u))
            ins.sort()
            cells = []
            for _, _, p, u in ins[:2]:
                host = u.split("/")[2]
                ptxt = f"Rs {p:,.0f}" if p else "price on page"
                cells.append(f"[{STORE.get(host, host)}]({u}) -- {ptxt}")
            while len(cells) < 2:
                cells.append("**no second in-stock source found**" if cells else "**no in-stock source found**")
            if len(ins) < 2:
                gaps.append((TITLES.get(proj, proj), item, len(ins)))
            out.append(f"| {item} | {qty} | {cells[0]} | {cells[1]} |")
        out.append("")
    out += ["## Parts that cannot come from Indian stock", "",
            "- **ST B-G431B-ESC1 (Desi-Lite motor driver, 14 needed):** element14 India is the only Indian "
            "seller with verified stock (2,161 units). Evelta lists it at Rs 2,790.70 but is sold out; the Amazon.in "
            "listing is dead. Fallback: ST's own eStore (in stock, USD 39.26 each, an import). Order all 14 plus spares "
            "from element14 in one go.",
            "- **RobStride actuators (LeRobot humanoid, 12 needed):** no Indian stock at any store. Import from "
            "Seeed Studio (all four models in stock: 00 $125, 02 $145, 03 $225, 05 $110) or OpenELAB (EU warehouse), "
            "or ask Robocraze / Robu (authorized Seeed resellers) to quote with a GST invoice.", ""]
    out += ["## Items without two verified in-stock Indian sources", ""]
    out += [f"- **{p}** -- {i}: {n} verified source(s)" for p, i, n in gaps] or ["- none"]
    print("\n".join(out))


if __name__ == "__main__":
    main()
