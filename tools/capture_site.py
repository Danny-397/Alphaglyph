"""Recapture every picture of AlphaGlyph from the live site, in one visit.

Writes docs/hero.png, docs/screenshots/*.png and docs/demo.gif. Nothing is
mocked: one real backtest ("Ride the trend", SMA 20/50 on SPY and QQQ) runs on
the deployed site and every number was computed by the backend for it.

    python tools/capture_site.py             # everything
    python tools/capture_site.py scanner     # only some parts

Parts: home, backtest, scanner, optimizer. The GIF is rebuilt only when home and
backtest both run. A run wakes the sleeping Render backend once, so don't
schedule it. Update the numbers in README.md's alt text afterwards.

Needs: pip install playwright pillow && playwright install chromium
"""
import io
import sys
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

SITE = "https://alphaglyph.org"
API = "https://trading-bot-jy87.onrender.com"
DOCS = Path(__file__).resolve().parent.parent / "docs"
PARTS = ("home", "backtest", "scanner", "optimizer")

frames = []


def shoot(page, name=None, frame=False, settle=1500):
    page.mouse.move(0, 0)
    page.wait_for_timeout(settle)       # chart animations
    if page.locator("#conn-banner.show").count():
        raise SystemExit(f"{name or 'frame'}: the waking or offline banner is showing")
    img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    if name:
        img.save(DOCS / name, optimize=True)
    if frame:
        frames.append(img)
    print("captured", name or "frame", flush=True)


def to_top(page, selector, extra=0):
    page.eval_on_selector(selector, """(el, extra) => {
        el.scrollIntoView({block: 'start', behavior: 'instant'});
        window.scrollBy({top: extra, behavior: 'instant'}); }""", extra)


def home(page):
    hero = page.context.browser.new_page(viewport={"width": 1440, "height": 835}, device_scale_factor=2)
    hero.goto(f"{SITE}/", wait_until="networkidle")
    shoot(hero, "hero.png")
    hero.close()
    page.goto(f"{SITE}/", wait_until="networkidle")
    shoot(page, frame=True)


def backtest(page):
    page.goto(f"{SITE}/backtest.html", wait_until="networkidle")
    page.click('.preset-btn[data-preset="trend"]')      # fills the form and runs
    page.wait_for_timeout(1200)
    shoot(page, frame=True, settle=0)
    page.wait_for_selector("#results-container:not([hidden])", state="visible", timeout=150000)
    to_top(page, "#results-container")
    shoot(page, "screenshots/backtest.png", frame=True, settle=2500)
    for tab, name in (("mc-tab", "montecarlo"), ("research-tab", "verdict"), ("trades-tab", None)):
        page.click(f'.tab-btn[data-tab="{tab}"]')
        if tab == "research-tab":
            page.wait_for_function("() => /Fama-French/.test(document.getElementById('validation-report').innerText)",
                                   timeout=60000)
        to_top(page, "#results-container")
        shoot(page, name and f"screenshots/{name}.png", frame=True, settle=2500)


def scanner(page):
    page.goto(f"{SITE}/screener.html")
    page.wait_for_function("""() => document.querySelectorAll('#sig-tbody tr').length > 3
        && !/Scanning/.test(document.getElementById('sig-tbody').innerText)
        && document.getElementById('sig-regime-badge').innerText.trim() !== '—'""", timeout=120000)
    to_top(page, "#sig-regime", 8)
    shoot(page, "screenshots/scanner.png")


def optimizer(page):
    page.goto(f"{SITE}/portfolio.html", wait_until="networkidle")
    page.click("#opt-run-btn")
    page.wait_for_selector("#opt-results:not([hidden])", state="visible", timeout=120000)
    to_top(page, "#opt-results", 8)
    shoot(page, "screenshots/optimizer.png", settle=2500)


def write_gif(width=1000, ms=2800):
    out = [f.resize((width, round(f.height * width / f.width)), Image.LANCZOS)
           .quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    out[0].save(DOCS / "demo.gif", save_all=True, append_images=out[1:], duration=ms, loop=0, optimize=True)
    print(f"wrote demo.gif: {len(out)} frames")


def main():
    wanted = sys.argv[1:] or list(PARTS)
    urllib.request.urlopen(f"{API}/health", timeout=120).read()     # wake it before the pages ask
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 860}, device_scale_factor=1.5)
            for part in PARTS:
                if part in wanted:
                    globals()[part](page)
        finally:
            browser.close()
    if {"home", "backtest"} <= set(wanted):
        write_gif()


if __name__ == "__main__":
    main()
