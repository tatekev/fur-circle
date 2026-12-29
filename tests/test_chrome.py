#!/usr/bin/env python3
"""
Headless Chrome check for demo/index.html.

Loads the demo over HTTP and from file://, clicks through all 5 tabs, changes
inputs on each interactive tab, and verifies:
  * zero console errors, page errors, or failed requests
  * model outputs really change when inputs change (and match a direct call
    to the same in-browser model, so the UI is showing real inference)
Saves demo/screenshot.png (HTTP, 1280x900) and writes tests/chrome_results.json.

Usage: python3 tests/test_chrome.py
"""
import functools
import os
import shutil
import http.server
import json
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
CHROME = os.environ.get("CHROME_PATH") or shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
TABS = ["coach", "donor", "circle", "premium", "cost"]

errors = []
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def attach(page, label):
    page.on("console", lambda m: errors.append(f"{label} console.{m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"{label} pageerror: {e}"))
    page.on("requestfailed", lambda r: errors.append(f"{label} requestfailed: {r.url} {r.failure}"))
    page.on("response", lambda r: errors.append(f"{label} HTTP {r.status}: {r.url}") if r.status >= 400 else None)


def active_panel(page):
    return page.evaluate("document.querySelector('section.panel.active') && document.querySelector('section.panel.active').id")


def exercise(page, label, screenshot=None):
    # --- tabs ---
    for tab in TABS:
        page.click(f'nav [data-tab="{tab}"]')
        sel = page.get_attribute(f'nav [data-tab="{tab}"]', "aria-selected")
        check(f"{label}: tab '{tab}' opens", active_panel(page) == tab and sel == "true",
              f"active={active_panel(page)} aria-selected={sel}")

    # --- campaign coach ---
    page.click('nav [data-tab="coach"]')
    before = page.inner_text("#c_prob")
    tips_before = page.inner_text("#c_tips")
    page.fill("#c_goal", "3000")
    page.fill("#c_photos", "6")
    page.select_option("#c_video", "1")
    page.fill("#c_words", "220")
    page.dispatch_event("#c_words", "change")
    after = page.inner_text("#c_prob")
    direct = page.evaluate("""() => {
        const d = window.FurCircleDemo; d.renderCoach();
        const row = {species: c_species.value, health: c_health.value, org_type: c_org.value, purpose: c_purpose.value,
          goal_myr: +c_goal.value, duration_days: +c_duration.value, photo_count: +c_photos.value,
          description_words: +c_words.value, has_video: +c_video.value, updates_planned: +c_updates.value,
          org_followers: +c_followers.value, share_channels: +c_channels.value, age_months: +c_age.value,
          org_prior_campaigns: +c_prior.value, launch_month: 12, state: 'Selangor'};
        return FurCircle.predict(row, FUR_CIRCLE_BUNDLE.campaign_success);
    }""")
    shown = float(page.get_attribute("#c_prob", "data-value"))
    check(f"{label}: coach output changes with new inputs", before != after and tips_before != page.inner_text("#c_tips"),
          f"{before} -> {after}")
    check(f"{label}: coach shows the model's own prediction", abs(shown - direct) < 1e-6,
          f"ui={shown:.6f} direct={direct:.6f}")
    # edge case: blank / out-of-range input must not break
    page.fill("#c_goal", "")
    page.fill("#c_photos", "999")
    blank = page.inner_text("#c_prob")
    check(f"{label}: coach handles blank and out-of-range inputs", blank.endswith("%") and blank != "–", blank)
    page.fill("#c_goal", "800")
    page.fill("#c_photos", "2")
    page.select_option("#c_video", "0")
    page.fill("#c_words", "60")

    # restore defaults, then capture the clean default view
    page.fill("#c_words", "60")
    if screenshot:
        page.evaluate("document.activeElement && document.activeElement.blur()")
        page.screenshot(path=str(screenshot), full_page=True)

    # --- donor match ---
    page.click('nav [data-tab="donor"]')
    d_before = (page.inner_text("#d_ask"), page.get_attribute("#d_match", "data-campaign"), page.inner_text("#d_match"))
    page.select_option("#d_persona", "generous")
    persona_vals = page.evaluate("[d_prior.value, d_gift.value, d_sincelast.value]")
    d_gen = (page.inner_text("#d_ask"), page.get_attribute("#d_match", "data-campaign"), page.inner_text("#d_match"))
    page.select_option("#d_species", "Cat")
    page.select_option("#d_channel", "email")
    d_cat = (page.inner_text("#d_ask"), page.get_attribute("#d_match", "data-campaign"), page.inner_text("#d_match"))
    bars = page.locator("#d_bars > div").count()
    check(f"{label}: persona fills visitor fields", persona_vals == ["9", "100", "7"], str(persona_vals))
    check(f"{label}: donor recommendation changes with visitor inputs",
          d_before != d_gen or d_gen != d_cat,
          f"new={d_before[0]}/{d_before[1]} generous={d_gen[0]}/{d_gen[1]} generous+cat={d_cat[0]}/{d_cat[1]}")
    check(f"{label}: donor ask curve draws 6 bars", bars == 6, f"bars={bars}")
    page.click("#d_give")
    check(f"{label}: simulated give shows receipt", "Simulated" in page.inner_text("#d_receipt"), page.inner_text("#d_receipt"))

    # --- community circle ---
    page.click('nav [data-tab="circle"]')
    page.click("#e_reset")
    human_preview = float(page.get_attribute("#e_result", "data-score"))
    page.click("#e_do")
    human_dec = page.get_attribute("#e_result", "data-decision")
    paws_after_human = page.inner_text("#k_paws")
    page.select_option("#e_profile", "bot")
    bot_preview = float(page.get_attribute("#e_result", "data-score"))
    page.click("#e_do")
    bot_dec = page.get_attribute("#e_result", "data-decision")
    paws_after_bot = page.inner_text("#k_paws")
    page.fill("#e_aph", "9")
    custom_profile = page.input_value("#e_profile")
    custom_score = float(page.get_attribute("#e_result", "data-score"))
    rows = page.locator("#e_log tr").count()
    check(f"{label}: bot filter scores a typical supporter as human", human_preview < 0.5 and human_dec == "credited",
          f"score={human_preview:.4f} decision={human_dec} paws={paws_after_human}")
    check(f"{label}: bot filter flags the automated-farm profile", bot_preview > 0.5 and bot_dec in ("review", "blocked"),
          f"score={bot_preview:.4f} decision={bot_dec} paws={paws_after_bot}")
    check(f"{label}: flagged action earns no paw", paws_after_bot == paws_after_human, f"{paws_after_human} -> {paws_after_bot}")
    check(f"{label}: custom edit switches profile and rescoring", custom_profile == "custom" and abs(custom_score - bot_preview) > 1e-6,
          f"profile={custom_profile} score {bot_preview:.4f} -> {custom_score:.4f}")
    check(f"{label}: activity log records both actions", rows == 2, f"rows={rows}")
    page.click("#e_reset")
    check(f"{label}: reset clears streak and paws", page.inner_text("#k_paws") == "0" and page.locator("#e_log tr").count() == 0)

    # --- listing priority (real official PetFinder.my adoption model), on the cost tab ---
    page.click('nav [data-tab="cost"]')
    a_before = page.inner_text("#a_prob")
    page.fill("#a_age", "96")
    page.select_option("#a_species", "1")
    page.dispatch_event("#a_age", "change")
    a_after = page.inner_text("#a_prob")
    a_direct = page.evaluate("""() => {
        const m = FUR_CIRCLE_BUNDLE.adoption_priority.prep.medians;
        const age = +a_age.value, fee = +a_fee.value, photos = +a_photos.value, type = a_species.value;
        const mixed = a_mixed.value === "1";
        const row = {Age: age, log_age: Math.log1p(age), Quantity: m.Quantity, Fee: fee, fee_free: fee === 0 ? 1 : 0,
          VideoAmt: m.VideoAmt, PhotoAmt: photos, desc_words: m.desc_words, desc_chars: m.desc_chars,
          has_name: m.has_name, has_video: m.has_video, has_second_breed: m.has_second_breed, n_colors: m.n_colors,
          sent_score: m.sent_score, sent_magnitude: m.sent_magnitude, sent_sentences: m.sent_sentences,
          has_sentiment: m.has_sentiment, meta_photos: photos, meta_top_label_score: m.meta_top_label_score,
          meta_second_label_score: m.meta_second_label_score, meta_label_count: m.meta_label_count,
          meta_crop_conf: m.meta_crop_conf, meta_brightness: m.meta_brightness,
          Type: type, Gender: "2", MaturitySize: "2", FurLength: "1", Vaccinated: "2", Dewormed: "1",
          Sterilized: a_ster.value, Health: "1", State: "41326", Color1: "1",
          Breed1: mixed ? "307" : (type === "2" ? "266" : "141")};
        return FurCircle.predict(row, FUR_CIRCLE_BUNDLE.adoption_priority);
    }""")
    a_shown = float(page.get_attribute("#a_prob", "data-value"))
    check(f"{label}: real-data listing priority changes with inputs", a_before != a_after and a_after.endswith("%"),
          f"{a_before} -> {a_after}")
    check(f"{label}: listing priority shows the real-data model's own prediction", abs(a_shown - a_direct) < 1e-6,
          f"ui={a_shown:.6f} direct={a_direct:.6f}")
    real_rows = page.inner_text("#cost_metrics tbody")
    check(f"{label}: cost table labels real vs synthetic training data",
          real_rows.count("Real official PetFinder.my") == 2 and real_rows.count("Synthetic benchmark") == 3,
          real_rows.replace("\n", " | ")[:400])
    page.fill("#a_age", "3")
    page.select_option("#a_species", "2")

    # --- premium story card ---
    page.click('nav [data-tab="premium"]')
    page.click("#p_preview")
    card1 = page.inner_text("#p_card")
    page.fill("#p_supporter", "Judge Test")
    page.select_option("#p_animal", "milo")
    page.select_option("#p_style", "Night sky")
    card2 = page.inner_text("#p_card")
    check(f"{label}: story card updates with new inputs",
          card1 != card2 and "Judge Test" in card2 and "Milo" in card2 and page.get_attribute("#p_card", "data-style") == "Night sky",
          card2.replace("\n", " | ")[:160])
    page.click("#p_buy")
    check(f"{label}: simulated purchase shows receipt", "Simulated purchase" in page.inner_text("#p_receipt"), page.inner_text("#p_receipt"))
    page.select_option("#p_style", "Sunrise")
    page.fill("#p_supporter", "Aisyah")
    page.select_option("#p_animal", "kicap")

    # --- cost & trust ---
    page.click('nav [data-tab="cost"]')
    mrows = page.locator("#cost_metrics tbody tr").count()
    size = page.inner_text("#cost_size")
    check(f"{label}: cost tab lists 5 models and bundle size", mrows == 5 and "KB" in size,
          f"rows={mrows}; {size}; " + page.inner_text("#cost_metrics tbody").replace("\n", " | "))


def main():
    handler = functools.partial(Quiet, directory=str(DEMO))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)
            ctx = browser.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=1)
            page = ctx.new_page()
            attach(page, "http")
            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
            check("http: model globals loaded", page.evaluate("!!window.FurCircle && !!window.FUR_CIRCLE_BUNDLE"))
            exercise(page, "http", screenshot=DEMO / "screenshot.png")

            page2 = ctx.new_page()
            attach(page2, "file")
            page2.goto((DEMO / "index.html").as_uri(), wait_until="load")
            check("file://: model globals loaded", page2.evaluate("!!window.FurCircle && !!window.FUR_CIRCLE_BUNDLE"))
            exercise(page2, "file")

            Path("/tmp/fc_tabs").mkdir(exist_ok=True)
            for tb in TABS:
                page.click(f'nav [data-tab="{tb}"]')
                if tb == "circle":
                    page.select_option("#e_profile", "bot")
                    page.click("#e_do")
                if tb == "premium":
                    page.click("#p_preview")
                page.evaluate("document.activeElement && document.activeElement.blur()")
                page.screenshot(path=f"/tmp/fc_tabs/{tb}.png", full_page=True)

            # mobile width sanity
            m = browser.new_context(viewport={"width": 390, "height": 844}).new_page()
            attach(m, "mobile")
            m.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
            overflow = m.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            check("mobile 390px: no horizontal overflow", overflow <= 0, f"overflow={overflow}px")
            browser.close()
    finally:
        srv.shutdown()

    check("zero console errors, page errors, failed requests", len(errors) == 0, "; ".join(errors)[:800] or "none")
    failed = [c for c in checks if not c["pass"]]
    result = {"checks": checks, "errors": errors, "passed": len(checks) - len(failed), "failed": len(failed),
              "screenshot": str(DEMO / "screenshot.png")}
    (ROOT / "tests" / "chrome_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"SUMMARY: {result['passed']} passed, {result['failed']} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
