#!/usr/bin/env python3
"""Search robu.in with a real (headful) browser and print in-stock/out-of-stock product cards.
Robu's search page is client-rendered and blocks plain HTTP clients; one fresh browser per query avoids its
repeated-query block. Usage: xvfb-run -a .venv/bin/python robu_search.py "query" ["query" ...]"""
import asyncio
import sys

from playwright.async_api import async_playwright


async def main():
    async with async_playwright() as p:
        for q in sys.argv[1:]:
            b = await p.chromium.launch(headless=False)
            pg = await b.new_page()
            try:
                await pg.goto(f"https://robu.in/?s={q.replace(' ', '+')}&post_type=product", timeout=90000)
                await pg.wait_for_selector("div.product-block", timeout=30000)
                await pg.wait_for_timeout(2000)
                cards = await pg.query_selector_all("div.product-block")
                print(f"### {q} ({len(cards)} cards)")
                for c in cards[:8]:
                    a = await c.query_selector("h4 a")
                    title = (await a.inner_text()).strip() if a else "?"
                    href = await a.get_attribute("href") if a else ""
                    pr = await c.query_selector(".price")
                    price = (await pr.inner_text()).strip() if pr else "?"
                    out = await c.query_selector(".product-out-of-stock")
                    print(f"   {'OUT' if out else 'IN '} {price:>10} | {title[:80]} | https://robu.in{href}")
            except Exception as e:
                print(f"### {q} ERR {str(e)[:60]}")
            await b.close()
            await asyncio.sleep(5)


asyncio.run(main())
