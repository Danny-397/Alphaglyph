"""Record docs/demo.gif: a real backtest on the site, from preset to verdict.

Drives the frontend in headless Chromium against a running backend and stitches
one still per scene into a looping GIF. Every number in it was computed by the
backend during the capture; nothing is mocked.

Usage (backend running on :5000):
    python backend/app.py          # terminal 1
    python tools/make_demo.py      # terminal 2
Requires: pip install playwright pillow && playwright install chromium
"""
import functools
import http.server
import io
import os
import socketserver
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "docs", "demo.gif")
PORT = 8792


def serve():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.path.join(REPO, "frontend"))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()


def capture():
    from playwright.sync_api import sync_playwright

    shots = []
    with sync_playwright() as p:
        page = p.chromium.launch().new_page(viewport={"width": 1280, "height": 860})
        # An empty RENDER_URL makes app.js use the local backend on :5000.
        page.route("**/config.js", lambda r: r.fulfill(status=200, content_type="application/javascript",
                                                         body="window.RENDER_URL = '';"))

        def shot(label, ms=1200):
            time.sleep(ms / 1000)
            shots.append(page.screenshot())
            print("  captured:", label)

        page.goto(f"http://127.0.0.1:{PORT}/index.html", wait_until="networkidle")
        shot("home", 2500)
        page.goto(f"http://127.0.0.1:{PORT}/backtest.html", wait_until="networkidle")
        page.click('.preset-btn[data-preset="trend"]')
        shot("preset chosen")
        page.click("#run-btn")
        page.wait_for_selector("#results-container:not([hidden])", state="visible", timeout=180000)
        page.eval_on_selector("#results-container", "el => el.scrollIntoView({block: 'start'})")
        shot("performance", 2000)
        for tab, label in (("mc-tab", "monte carlo"), ("research-tab", "validation"), ("trades-tab", "trades")):
            page.click(f'.tab-btn[data-tab="{tab}"]')
            page.eval_on_selector("#results-container", "el => el.scrollIntoView({block: 'start'})")
            shot(label, 6000 if tab == "research-tab" else 2000)
    return shots


def write_gif(shots, width=1000, ms=2800):
    from PIL import Image

    frames = []
    for raw in shots:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=256))
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print(f"wrote {OUT} ({len(frames)} frames, {os.path.getsize(OUT) / 1e6:.2f} MB)")


if __name__ == "__main__":
    serve()
    write_gif(capture())
