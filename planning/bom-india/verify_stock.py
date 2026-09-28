#!/usr/bin/env python3
"""Verify live stock + price for product URLs on Indian stores, including the ones that block bots.

  robu.in, most WooCommerce/Shopify stores -> curl_cffi (Chrome TLS fingerprint) + the page's
                                               schema.org JSON-LD "offers" (price, availability)
  amazon.in                                 -> curl_cffi + #availability / a-price-whole
  in.element14.com                          -> real (headful) Chromium under Xvfb via Playwright;
                                               Akamai rejects both curl and headless browsers
Needs: pip install curl_cffi playwright && python -m playwright install chromium; xvfb-run.

Usage: verify_stock.py URL [URL ...]      (prints one TSV line per URL)
       verify_stock.py --file urls.txt
Output columns: status(IN/OUT/?) price_inr store url note
"""
import asyncio
import json
import re
import subprocess
import sys
from urllib.parse import urlparse

from curl_cffi import requests as cr


def jsonld_offer(html):
    for block in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', html, re.S):
        try:
            data = json.loads(block.strip())
        except Exception:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data])
        for it in items:
            if not isinstance(it, dict) or "offers" not in it:
                continue
            offers = it["offers"]
            offers = offers if isinstance(offers, list) else [offers]
            for o in offers:
                if o.get("@type") == "AggregateOffer":
                    return o.get("lowPrice") or o.get("price"), o.get("availability", "")
                return o.get("price"), o.get("availability", "")
    return None, ""


SHOPIFY = ("robocraze.com", "thinkrobotics.com", "robodo.in", "quartzcomponents.com", "makerbazar.in", "rcmumbai.com")


def check_shopify(url):
    base = url.split("?")[0].rstrip("/")
    r = cr.get(base + ".js", impersonate="chrome", timeout=40)
    if r.status_code != 200:
        return "?", None, f"http {r.status_code}"
    d = r.json()
    avail = [v for v in d["variants"] if v.get("available")]
    price = (min(v["price"] for v in (avail or d["variants"])) / 100) if d["variants"] else None
    return ("IN" if avail else "OUT"), price, f"{len(avail)}/{len(d['variants'])} variants available"


def check_generic(url):
    r = cr.get(url, impersonate="chrome", timeout=40)
    if r.status_code != 200:
        return "?", None, f"http {r.status_code}"
    price, avail = jsonld_offer(r.text)
    if not avail:
        low = r.text.lower()
        if "out-of-stock" in low or "sold out" in low:
            return "OUT", price, "page text"
        return "?", price, "no JSON-LD availability"
    status = "IN" if re.search(r"InStock|LimitedAvailability|OnlineOnly", avail) else "OUT"
    return status, price, avail.rsplit("/", 1)[-1]


def check_amazon(url):
    r = cr.get(url, impersonate="chrome", timeout=40)
    h = r.text
    if r.status_code != 200 or "captcha" in h.lower()[:20000]:
        return "?", None, f"http {r.status_code} / captcha"
    i = h.find('<div id="availability"')
    if i < 0:
        i = h.find('id="availability"')
    seg = re.sub(r"<style.*?</style>|<script.*?</script>", "", h[i:i + 5000], flags=re.S) if i >= 0 else ""
    seg = seg[seg.find(">") + 1:]  # drop the (possibly truncated) opening tag
    txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", seg))
    pr = re.search(r'class="a-price-whole">([\d,]+)', h)
    price = pr.group(1).replace(",", "") if pr else None
    low = txt.lower()
    if "currently unavailable" in low or "out of stock" in low:
        status = "OUT"
    elif low.startswith("quantity:") or " quantity: 1 " in f" {low} ":
        status = "IN"  # a quantity selector is only rendered for buyable listings
    elif "in stock" in low or "left in stock" in low:
        status = "IN"
    else:
        status = "?"
    return status, price, txt.strip()[:60]


E14_SCRIPT = r'''
import asyncio, re, sys, json
from playwright.async_api import async_playwright
async def main(urls):
    async with async_playwright() as p:
        b = await p.chromium.launch(headless=False, args=["--disable-blink-features=AutomationControlled"])
        ctx = await b.new_context(locale="en-IN", viewport={"width":1280,"height":900})
        await ctx.add_init_script("Object.defineProperty(navigator,'webdriver',{get:()=>undefined})")
        pg = await ctx.new_page()
        out = {}
        for u in urls:
            try:
                await pg.goto(u, timeout=60000, wait_until="domcontentloaded")
                await pg.wait_for_timeout(6000)
                t = await pg.inner_text("body")
                s = re.search(r"([\d,]+)\s+In Stock", t)
                p_ = re.search(r"₹\s?([\d,]+\.\d\d)", t)
                out[u] = ["IN" if s else ("OUT" if re.search(r"(?i)no longer stocked|out of stock|awaiting delivery", t) else "?"),
                          p_.group(1).replace(",", "") if p_ else None, (s.group(1) + " in stock") if s else ""]
            except Exception as e:
                out[u] = ["?", None, str(e)[:60]]
        await b.close()
        print(json.dumps(out))
asyncio.run(main(sys.argv[1:]))
'''


def check_element14(urls):
    res = subprocess.run(["xvfb-run", "-a", sys.executable, "-c", E14_SCRIPT, *urls],
                         capture_output=True, text=True, timeout=120 + 30 * len(urls))
    try:
        return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        return {u: ["?", None, "browser failed"] for u in urls}


def verify(urls):
    out = {}
    e14 = [u for u in urls if "element14.com" in u]
    if e14:
        out.update({u: tuple(v) for u, v in check_element14(e14).items()})
    for u in urls:
        if u in out:
            continue
        try:
            if "amazon." in u:
                out[u] = check_amazon(u)
            elif any(d in u for d in SHOPIFY):
                out[u] = check_shopify(u)
            else:
                out[u] = check_generic(u)
        except Exception as e:
            out[u] = ("?", None, str(e)[:60])
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--file"]:
        args = [l.strip() for l in open(args[1]) if l.strip() and not l.startswith("#")]
    for u, (st, price, note) in verify(args).items():
        print(f"{st}\t{price}\t{urlparse(u).netloc}\t{u}\t{note}")
