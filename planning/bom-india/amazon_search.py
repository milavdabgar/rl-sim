#!/usr/bin/env python3
"""Amazon.in search with the system Google Chrome (headful, xvfb-run): prints ASIN, price, title for the top results.
Amazon serves captchas to scripted HTTP clients. Usage: xvfb-run -a .venv/bin/python amazon_search.py "query" """
import asyncio
import sys

from playwright.async_api import async_playwright


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome", headless=False)
        pg = await (await b.new_context(locale="en-IN")).new_page()
        await pg.goto("https://www.amazon.in/s?k=" + sys.argv[1].replace(" ", "+"), timeout=90000)
        await pg.wait_for_timeout(8000)
        for c in (await pg.query_selector_all("div[data-asin][data-component-type='s-search-result']"))[:8]:
            asin = await c.get_attribute("data-asin")
            t = await c.query_selector("h2")
            pr = await c.query_selector(".a-price-whole")
            print(asin, (await pr.inner_text()).strip() if pr else "-", ((await t.inner_text()).strip() if t else "")[:90])
        await b.close()


asyncio.run(main())
