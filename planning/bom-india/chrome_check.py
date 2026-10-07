#!/usr/bin/env python3
"""Stock/price check with the system Google Chrome (Playwright channel="chrome", headful under xvfb-run) for
stores that block scripted clients (Amazon.in captcha, element14 India, MISUMI India).
Usage: xvfb-run -a .venv/bin/python chrome_check.py URL [URL ...]  -> status<TAB>price<TAB>url<TAB>note"""
import asyncio
import re
import sys

from playwright.async_api import async_playwright


def judge(url, t):
    low = t.lower()
    if "amazon." in url:
        if "enter the characters you see" in low or "captcha" in low:
            return "?", "", "captcha"
        if "currently unavailable" in low:
            return "OUT", "", "currently unavailable"
        m = re.search(r"₹\s?([\d,]+)", t)
        ok = "add to cart" in low or "in stock" in low or "buy now" in low
        return ("IN" if ok else "?"), (m.group(1) if m else ""), ("add-to-cart" if ok else "no buy button")
    if "element14" in url:
        m = re.search(r"Rs\.\s?([\d,]+\.\d+)", t)
        st = re.search(r"([\d,]+)\s+In Stock|In Stock|Out of Stock|No Longer Stocked|Awaiting Delivery", t, re.I)
        s = st.group(0) if st else ""
        return ("IN" if "in stock" in s.lower() else ("OUT" if s else "?")), (m.group(1) if m else ""), s or "no stock text"
    if "misumi" in url:
        prices = re.findall(r"₹\s?([\d,]+\.\d\d)", t)
        days = re.search(r"\d+ Day\(s\)[^\n]{0,20}", t)
        return ("IN" if prices else "?"), (prices[2] if len(prices) > 2 else ""), (days.group(0) if days else "")
    return "?", "", ""


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome", headless=False)
        ctx = await b.new_context(locale="en-IN")
        pg = await ctx.new_page()
        for u in sys.argv[1:]:
            try:
                await pg.goto(u, timeout=90000)
                await pg.wait_for_timeout(int(__import__("os").environ.get("WAIT_MS", "8000")))
                if "amazon." in u:
                    async def txt(sel):
                        e = await pg.query_selector(sel)
                        return (await e.inner_text()).strip() if e else ""
                    av = await txt("#availability")
                    pr = (await txt("#corePriceDisplay_desktop_feature_div .a-price-whole") or await txt("#corePrice_feature_div .a-price-whole")
                          or await txt(".priceToPay .a-price-whole")).rstrip(".")
                    cart = await pg.query_selector("#add-to-cart-button")
                    low = av.lower()
                    s = "OUT" if ("unavailable" in low or "out of stock" in low) else ("IN" if (cart or "in stock" in low) else "?")
                    note = av[:60].replace("\n", " ") or ("captcha" if "captcha" in (await pg.inner_text("body")).lower() else "no availability text")
                else:
                    s, pr, note = judge(u, await pg.inner_text("body"))
            except Exception as e:
                s, pr, note = "?", "", "ERR " + str(e)[:50]
            print(f"{s}\t{pr}\t{u}\t{note}", flush=True)
            await asyncio.sleep(6)
        await b.close()


asyncio.run(main())
