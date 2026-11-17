# Voltomni 3D print pricing: market check and suggestion (rl-sim session, 17 Nov 2026)

Test parts: `base.stl` (pendulum base, 66.6 cm³, 87×87×70 mm) and `arm.stl` (pendulum arm, 38.2 cm³, 74×28×28 mm),
0.20 mm, 20% infill, one piece, **GST included**. "Instant" = I uploaded the file to the vendor's own quote page today.

## Market data

| Vendor (company, city) | How established | Data | base PLA | arm PLA | base PETG | arm PETG |
|---|---|---|---|---|---|---|
| Zbotic (Moxie Supply Pvt Ltd, Pune) | Large electronics retailer, in-house Bambu X1C/P1S | instant, sliced | 236 | 92 | 207 | 85 |
| Robu.in (Macfos Ltd, Pune; NSE-listed) | Largest Indian robotics store, 192 reviews on the print service | instant | 356 | 95 | 370 | 102 |
| Fabrilox (Negison India, Gurugram) | Small proprietorship, Diwali backlog to mid-Dec | instant | 571 | 253 | ~610 (est.) | ~265 (est.) |
| IamRapid (Bangalore / Delhi / Pune) | Industrial on-demand platform | published: from ₹6/g, ₹99/part min; own example ≈ ₹9.4/g incl. GST | ~500–650 (est.) | ~200 (est.) | – | – |
| Partwork (Pune) | Industrial on-demand platform | published: PLA/PETG ₹8–12/g + ₹200–500 setup per job | ~1,240 (est.) | ~670 (est.) | – | – |
| Voltomni, live (old engine) | – | instant | 636 | 300 | 709 | 326 |
| **Voltomni, your dev proposal** | – | your run | **373** | **159** | **424** | **177** |

Not quotable without a form or login: Makenica (Bengaluru), Think3D (Hyderabad), Imaginarium (Mumbai), ThinkRobotics (quote in 1 business day).

## Averages

* Firm instant quotes (Zbotic, Robu, Fabrilox), mean: **base PLA ₹388, arm PLA ₹147**; PETG ≈ ₹396 / ₹151.
  Median: ₹356 / ₹95 (Robu).
* Adding the published-rate estimates (IamRapid, Partwork) pushes the mean to about ₹600 / ₹280, but those are
  ranges, not quotes, and Partwork's setup fee dominates small parts.
* Effective rate on a large multi-part order (grams from a 4-wall estimate, quantity breaks applied): Zbotic
  ≈ ₹2.4–2.7/g, Robu ≈ ₹3.8/g, Voltomni live ≈ ₹5.8–6.5/g plus ₹117 per file.

## Suggestion

Your proposal sits right on the market average of the firm quotes. Keep it, with two small changes:

1. **PLA+**: keep ₹1.60/g → base ≈ ₹373, arm ≈ ₹159 (mean of the firm quotes: ₹388 / ₹147). Good.
2. **PETG**: ₹1.70/g instead of ₹1.80/g → base ≈ ₹400, arm ≈ ₹165, matching the PETG mean (≈ ₹396 / ₹151)
   rather than sitting 7–17% above it.
3. **Minimum ₹99 and setup ₹29 per file**: fine. Robu charges ₹95 for the small arm and Zbotic ₹92, so ₹99 is
   in line. Keep the setup per *file*, not per piece, so a 12-copy actuator order isn't penalised.
4. Keep the quantity breaks (5+ 5%, 10+ 10%, 25+ 15%, 50+ 20%); Zbotic uses the same schedule.

Targets to check after deploying: base PLA ₹360–400, arm PLA ₹140–165, base PETG ₹380–420, arm PETG ₹150–175.
At those prices Voltomni would sit between Robu and Fabrilox: above the cheapest retailer, below the small and
industrial services.

Tell rl-sim when it is live; I will re-quote base/arm on voltomni.com and update the SSIP comparison
(`planning/ssip-forms/print3d-comparison.tex`), listing vendors by how established they are as well as by price.
