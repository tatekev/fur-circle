#!/usr/bin/env python3
"""Headless Chrome verification of the LIVE Cloudflare Pages deployment."""
import json, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_chrome as tc
from playwright.sync_api import sync_playwright

LIVE = sys.argv[1] if len(sys.argv) > 1 else "https://fur-circle-demo.pages.dev/"
OUT = Path(__file__).resolve().parent.parent / "demo" / "live-screenshot.png"
http = {}
for path in ["", "app.js", "model.js", "model_bundle.js"]:
    codes = []
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(LIVE + path, headers={"User-Agent": "Mozilla/5.0 fur-circle-check"}), timeout=30) as r:
                codes.append(r.status)
        except Exception as e:
            codes.append(getattr(e, "code", str(e)))
    http[path or "/"] = codes
    tc.check(f"live HTTP 200 x3: /{path}", all(c == 200 for c in codes), str(codes))

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=tc.CHROME, headless=True)
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    page = ctx.new_page()
    tc.attach(page, "live")
    page.goto(LIVE, wait_until="networkidle")
    tc.check("live: model globals loaded", page.evaluate("!!window.FurCircle && !!window.FUR_CIRCLE_BUNDLE"))
    tc.check("live: hosting row shows live URL", "fur-circle-demo.pages.dev" in page.content())
    tc.exercise(page, "live", screenshot=OUT)
    Path("/tmp/fc_live_tabs").mkdir(exist_ok=True)
    for tb in tc.TABS:
        page.click(f'nav [data-tab="{tb}"]')
        if tb == "circle":
            page.select_option("#e_profile", "bot"); page.click("#e_do")
        if tb == "premium":
            page.click("#p_preview")
        page.evaluate("document.activeElement && document.activeElement.blur()")
        page.screenshot(path=f"/tmp/fc_live_tabs/{tb}.png", full_page=True)
    m = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True).new_page()
    tc.attach(m, "live-mobile")
    m.goto(LIVE, wait_until="networkidle")
    worst = 0
    for tb in tc.TABS:
        m.click(f'nav [data-tab="{tb}"]')
        worst = max(worst, m.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth"))
    tc.check("live mobile 390px: no horizontal overflow on any tab", worst <= 0, f"max overflow={worst}px")
    m.screenshot(path="/tmp/fc_live_tabs/mobile.png", full_page=True)
    browser.close()

tc.check("live: zero console errors, page errors, failed requests", len(tc.errors) == 0, "; ".join(tc.errors)[:800] or "none")
failed = [c for c in tc.checks if not c["pass"]]
res = {"url": LIVE, "http": http, "checks": tc.checks, "errors": tc.errors, "passed": len(tc.checks) - len(failed), "failed": len(failed)}
(Path(__file__).resolve().parent / "live_chrome_results.json").write_text(json.dumps(res, indent=2) + "\n")
print(f"SUMMARY: {res['passed']} passed, {res['failed']} failed")
sys.exit(1 if failed else 0)
