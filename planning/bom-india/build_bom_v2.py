#!/usr/bin/env python3
"""v2 SSIP projects -> shareable BOM: CSV + LaTeX (built to PDF with latexmk).

Inputs:  projects_v2.tsv (what each v2 project buys), candidates.tsv (store URLs per item),
         verified_<date>.tsv (live stock/price from verify_stock.py)
Outputs: BOM_v2_<date>.csv, bom_v2.tex (-> bom_v2.pdf)
Rules:   two in-stock sources per item (Robu first when in stock, then cheapest);
         cost estimate = option-1 listing price x listings_to_buy (GST-inclusive store prices).
Usage:   python3 build_bom_v2.py verified_2026-09-28.tsv 2026-09-28
"""
import csv
import sys
from collections import OrderedDict

VER, DATE = sys.argv[1], sys.argv[2]
LANDED = 118  # Rs per USD for imports: Rs 88/USD x ~1.28 (duty + IGST) + ~5% shipping
BUDGET = {"testbeds": 116000, "amir": 215000, "neel": 155000, "darshan": 110000}
TITLE = {
    "testbeds": "Foundational Sim-to-Real Control Testbeds (pendulum, cart-pole, SO-101)",
    "amir": "Open-Source Full-Body Humanoid: LeRobot build + SO-101 arms (Amir)",
    "neel": "Sim-to-Real RL Locomotion on the LeRobot Humanoid (Neel)",
    "darshan": "Sim-to-Real RL Flight Control: latency-robust hover + two drones (Darshan)",
}
IMPORTS = {  # model -> (usd, seeed url)
    "RobStride 00": (125, "https://www.seeedstudio.com/Robostride-00-Actuator-p-6664.html"),
    "RobStride 02": (145, "https://www.seeedstudio.com/Robostride-02-Actuator-p-6665.html"),
    "RobStride 03": (225, "https://www.seeedstudio.com/Robostride-03-Actuator-p-6774.html"),
    "RobStride 05": (110, "https://www.seeedstudio.com/Robostride-05-Actuator-p-6666.html"),
}
OPENELAB = "https://openelab.io/collections/brands-robstride-dynamics"
SERVICE_EST = {"SERVICE:Service printing of oversize parts (thigh halves 391 mm)": 8000}
MANUAL = {  # headful-browser verifications (see build_bom.py)
    "https://in.element14.com/stmicroelectronics/b-g431b-esc1/discovery-kit-electronic-speed/dp/3247670": ("IN", None),
    "https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6811ZZ": ("IN", 1714.27),
    "https://www.prayogindia.in/product/mgn12h-linear-guide-rail-0-5m/": ("IN", 2299.0),
}
STORE = {"robu.in": "Robu", "www.amazon.in": "Amazon.in", "in.element14.com": "element14 India",
         "robocraze.com": "Robocraze", "thinkrobotics.com": "ThinkRobotics", "robodo.in": "Robodo",
         "quartzcomponents.com": "Quartz Components", "www.makerbazar.in": "MakerBazar",
         "rcmumbai.com": "RC Mumbai", "robokits.co.in": "Robokits", "sharvielectronics.com": "Sharvi Electronics",
         "www.roboticsdna.in": "RoboticsDNA", "xyzhobby.com": "XYZ Hobby", "airoboo.in": "Airoboo",
         "www.industrybuying.com": "IndustryBuying", "in.misumi-ec.com": "MISUMI India",
         "www.moglix.com": "Moglix", "www.prayogindia.in": "Prayog India", "evelta.com": "Evelta",
         "zbotic.in": "Zbotic", "www.seeedstudio.com": "Seeed Studio (import)", "openelab.io": "OpenELAB (import)"}


def load():
    status = {}
    for line in open(VER):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 4:
            try:
                p = float(f[1]) if f[1] not in ("None", "") else None
            except ValueError:
                p = None
            status[f[3]] = (f[0], p)
    status.update(MANUAL)
    urls = {}
    for line in open("candidates.tsv"):
        if line.startswith("#") or not line.strip():
            continue
        _, item, _, url = line.rstrip("\n").split("\t")
        urls.setdefault(item, [])
        if url not in urls[item]:
            urls[item].append(url)
    return status, urls


def pick(item, status, urls):
    ins = []
    for u in urls.get(item, []):
        st, p = status.get(u, ("?", None))
        if st == "IN":
            ins.append((0 if "robu.in" in u else 1, p if p else 9e9, p, u))
    ins.sort()
    return [(STORE.get(u.split("/")[2], u.split("/")[2]), p, u) for _, _, p, u in ins[:2]]


def main():
    status, urls = load()
    rows = []
    for line in open("projects_v2.tsv"):
        if line.startswith("#") or not line.strip():
            continue
        proj, sect, item, qty, buy, note = (line.rstrip("\n").split("\t") + [""])[:6]
        qty, buy = int(qty), int(buy)
        r = dict(project=proj, section=sect, item=item, qty=qty, buy=buy, note=note, kind="IN-STOCK",
                 o1s="", o1p=None, o1u="", o2s="", o2p=None, o2u="", est=0.0)
        if item.startswith("IMPORT:"):
            name = item[7:]
            model = " ".join(name.split()[:2])
            usd, url = IMPORTS[model]
            r.update(item=name, kind="IMPORT", o1s=STORE["www.seeedstudio.com"], o1p=usd * LANDED, o1u=url,
                     o2s=STORE["openelab.io"], o2u=OPENELAB, est=usd * LANDED * buy,
                     note=f"USD {usd} each at Seeed (in stock); Rs figure = landed estimate at Rs {LANDED}/USD. "
                          "Or ask Robocraze/Robu (authorized Seeed resellers) for a GST-invoice quote.")
        elif item.startswith("SERVICE:"):
            r.update(item=item[8:], kind="SERVICE", est=SERVICE_EST.get(item, 0), o1s="Local 3D print service",
                     note=note + " (estimate)")
        elif item.startswith("DEFER:"):
            r.update(item=item[6:], kind="DEFERRED")
        else:
            opts = pick(item, status, urls)
            if len(opts) < 2:
                r["kind"] = "ONE-SOURCE" if opts else "NO-SOURCE"
            if opts:
                r.update(o1s=opts[0][0], o1p=opts[0][1], o1u=opts[0][2], est=(opts[0][1] or 0) * buy)
            if len(opts) > 1:
                r.update(o2s=opts[1][0], o2p=opts[1][1], o2u=opts[1][2])
        rows.append(r)

    csv_path = f"BOM_v2_{DATE}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Project", "Section", "Item", "Qty needed", "Listings to buy", "Status",
                    "Option 1 store", "Option 1 price (Rs, per listing)", "Option 1 link",
                    "Option 2 store", "Option 2 price (Rs, per listing)", "Option 2 link",
                    "Estimated cost (Rs, option 1)", "Notes", "Stock verified on"])
        for r in rows:
            w.writerow([TITLE[r["project"]], r["section"], r["item"], r["qty"], r["buy"], r["kind"],
                        r["o1s"], f"{r['o1p']:.0f}" if r["o1p"] else "", r["o1u"],
                        r["o2s"], f"{r['o2p']:.0f}" if r["o2p"] else "", r["o2u"],
                        f"{r['est']:.0f}" if r["est"] else "", r["note"], DATE])
    write_tex(rows)
    for p in BUDGET:
        tot = sum(r["est"] for r in rows if r["project"] == p)
        print(f"{p:9} est Rs {tot:>10,.0f}  budget Rs {BUDGET[p]:>9,}  "
              f"flags: {[r['item'][:30] + ':' + r['kind'] for r in rows if r['project'] == p and r['kind'] not in ('IN-STOCK','IMPORT','SERVICE')]}")
    print("wrote", csv_path, "bom_v2.tex")


def tex(s):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s.replace("×", r"$\times$").replace("≥", r"$\geq$")


def inr(x):
    s = f"{int(round(x))}"
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + parts + [tail])


def write_tex(rows):
    L = [r"""\documentclass[10pt]{article}
\usepackage[a4paper,landscape,margin=12mm]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{longtable,booktabs,array,xcolor}
\usepackage[colorlinks=true,urlcolor=blue!60!black,linkcolor=black]{hyperref}
\renewcommand{\arraystretch}{1.15}
\newcommand{\flag}[1]{\textcolor{red!70!black}{\textbf{#1}}}
\title{Bill of Materials --- SSIP 2026--27 projects (v2), GPP RL Lab}
\author{Online purchase links, stock verified live on """ + DATE + r"""}
\date{}
\begin{document}\maketitle
\noindent\textbf{How to read this.} Every link was opened by a script on the date above and its stock and price read
from the store's own product page (Robu first when in stock, then the cheapest). \textbf{Stock and prices change daily}:
re-check each link before ordering. Prices are per \emph{listing} (some listings are packs) and include GST as shown by
the store. \emph{Estimated cost} = option-1 price $\times$ listings to buy. \textbf{IMPORT} lines have no Indian stock;
their rupee figure is a landed estimate (Rs """ + str(LANDED) + r"""/USD incl.\ duty, GST, shipping). A CSV of this document
is provided alongside for spreadsheets.

\medskip
\begin{tabular}{@{}lrr@{}}\toprule Project & Estimated (Rs) & v2 budget (Rs)\\\midrule"""]
    for p in BUDGET:
        tot = sum(r["est"] for r in rows if r["project"] == p)
        L.append(f"{tex(TITLE[p])} & {inr(tot)} & {inr(BUDGET[p])}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    for p in BUDGET:
        L.append(r"\clearpage\section*{" + tex(TITLE[p]) + "}")
        L.append(r"""\begin{longtable}{@{}p{4.3cm}rr p{4.6cm} p{4.6cm} r p{5.2cm}@{}}
\toprule Item & Qty & Buy & Option 1 & Option 2 & Est.\ (Rs) & Notes\\\midrule\endhead""")
        sect = None
        for r in [r for r in rows if r["project"] == p]:
            if r["section"] != sect:
                sect = r["section"]
                L.append(r"\multicolumn{7}{@{}l}{\textbf{" + tex(sect) + r"}}\\")

            def cell(s, pr, u):
                if not s:
                    return ""
                if not u:
                    return tex(s)
                return r"\href{" + u.replace("%", r"\%").replace("#", r"\#") + "}{" + tex(s) + "}" + \
                    (f" --- Rs {inr(pr)}" if pr else "")
            o1 = cell(r["o1s"], r["o1p"], r["o1u"])
            o2 = cell(r["o2s"], r["o2p"], r["o2u"])
            if r["kind"] == "DEFERRED":
                o1 = r"\flag{Deferred}"
            elif r["kind"] == "NO-SOURCE":
                o1 = r"\flag{No in-stock source}"
            if r["kind"] == "ONE-SOURCE":
                o2 = r"\flag{Only one in-stock source}"
            name = tex(r["item"]) + (r" \flag{[IMPORT]}" if r["kind"] == "IMPORT" else "")
            L.append(f"{name} & {r['qty']} & {r['buy']} & {o1} & {o2} & "
                     f"{inr(r['est']) if r['est'] else '--'} & {tex(r['note'])}\\\\")
        tot = sum(r["est"] for r in rows if r["project"] == p)
        L.append(r"\midrule\multicolumn{5}{@{}r}{\textbf{Estimated total}} & \textbf{" + inr(tot) +
                 r"} & v2 budget Rs " + inr(BUDGET[p]) + r"\\\bottomrule\end{longtable}")
    L.append(r"\end{document}")
    open("bom_v2.tex", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
