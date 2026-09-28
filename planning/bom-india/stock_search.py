#!/usr/bin/env python3
"""Search Indian online robotics stores for a part and report ONLY in-stock listings.

Stock is read from each store's own live API, not from search-engine snippets:
  - Shopify stores:     /search/suggest.json (then /products/<handle>.js for per-variant stock)
  - WooCommerce stores: /wp-json/wc/store/v1/products (is_in_stock, prices)
  - robokits.co.in and evelta.com: product-page HTML (checked separately, see check_html()).
Robu.in, element14 India and Amazon.in block automated requests, so they can't be verified here
and are never listed as a verified source.

Usage: python3 stock_search.py "raspberry pi 5 8gb" ["another query" ...]
"""
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"
SHOPIFY = ["robocraze.com", "thinkrobotics.com", "robodo.in", "quartzcomponents.com",
           "www.makerbazar.in", "rcmumbai.com"]
WOO = ["zbotic.in", "sharvielectronics.com", "www.roboticsdna.in", "www.agarwalelectronics.com",
       "airoboo.in", "xyzhobby.com", "www.prayogindia.in"]


def get(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json,text/html"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def shopify(domain, q):
    out = []
    try:
        u = (f"https://{domain}/search/suggest.json?q={urllib.parse.quote(q)}"
             "&resources%5Btype%5D=product&resources%5Blimit%5D=8")
        for p in json.loads(get(u))["resources"]["results"]["products"]:
            handle = p["url"].split("/products/")[-1].split("?")[0]
            try:
                d = json.loads(get(f"https://{domain}/products/{handle}.js"))
                avail = [v for v in d["variants"] if v.get("available")]
                if avail:
                    price = min(v["price"] for v in avail) / 100
                    out.append((domain, d["title"], price, f"https://{domain}/products/{handle}"))
            except Exception:
                pass
    except Exception:
        pass
    return out


def woo(domain, q):
    out = []
    try:
        u = f"https://{domain}/wp-json/wc/store/v1/products?search={urllib.parse.quote(q)}&per_page=8"
        for p in json.loads(get(u)):
            if p.get("is_in_stock") and p.get("is_purchasable", True):
                pr = p.get("prices", {})
                minor = int(pr.get("currency_minor_unit", 2))
                price = int(pr.get("price", "0") or 0) / (10 ** minor)
                out.append((domain, re.sub("<[^>]+>", "", p["name"]), price, p["permalink"]))
    except Exception:
        pass
    return out


def check_html(url):
    """robokits / evelta product page -> (in_stock, price) best effort."""
    h = get(url)
    low = h.lower()
    if "evelta.com" in url:
        m = re.search(r'"price":\s*\{[^}]*"with_tax":\s*\{\s*"value":\s*([\d.]+)', h) or \
            re.search(r'data-product-price-with-tax[^>]*>\s*₹?([\d,\.]+)', h)
        sold = "sold out" in low and "add to cart" not in low
        return (not sold, m.group(1) if m else None)
    if "robokits.co.in" in url:
        m = re.search(r'productSpecialPrice">\s*₹([\d,\.]+)|₹([\d,]+\.\d\d)', h)
        oos = re.search(r"out of stock|currently not available|sold out", low) is not None
        price = (m.group(1) or m.group(2)) if m else None
        return (not oos, price)
    return (None, None)


def search(q):
    jobs = [(shopify, d) for d in SHOPIFY] + [(woo, d) for d in WOO]
    with ThreadPoolExecutor(len(jobs)) as ex:
        res = [r for rs in ex.map(lambda j: j[0](j[1], q), jobs) for r in rs]
    return sorted(res, key=lambda r: r[2])


def find(q, must=None, limit=10):
    """Search, then keep titles matching the regex `must` (case-insensitive)."""
    res = search(q)
    if must:
        res = [r for r in res if re.search(must, r[1], re.I)]
    return res[:limit]


if __name__ == "__main__":
    # args: "query" or "query::must-regex"
    for arg in sys.argv[1:]:
        q, _, must = arg.partition("::")
        print(f"\n### {q}" + (f"  [must: {must}]" if must else ""))
        for dom, title, price, url in find(q, must or None):
            print(f"  Rs {price:>10,.2f} | {dom:26} | {title[:70]} | {url}")
