"""Check the real trained Flask application in Chromium."""
from pathlib import Path
import base64
import subprocess
import sys
import time
from urllib.request import urlopen
from playwright.sync_api import sync_playwright, expect

OUT = Path("results/browser")
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:5000"

def capture(page, name):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2")
    image = page.screenshot(path=str(OUT / (name + ".jpg")), type="jpeg", quality=78, full_page=True)
    data = base64.b64encode(image).decode()
    for i in range(0, len(data), 6000):
        print(f"CAPTURE {name} {i} {data[i:i+6000]}")

def main():
    server = subprocess.Popen([sys.executable, "app.py"])
    try:
        for _ in range(80):
            try:
                with urlopen(URL, timeout=1):
                    break
            except OSError:
                time.sleep(.25)
        else:
            raise RuntimeError("Server unavailable")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(URL)
            expect(page.get_by_text("No message classified")).to_be_visible()
            page.get_by_role("button", name="Prize promotion").click()
            expect(page.locator(".verdict")).to_be_visible()
            expect(page.locator(".marker")).to_be_visible()
            assert "Claim your free prize" in page.locator("#message").input_value()
            capture(page, "classification")
            page.get_by_role("button", name="Everyday message").click()
            expect(page.locator(".verdict")).to_be_visible()
            capture(page, "everyday")
            page.set_viewport_size({"width": 390, "height": 844})
            capture(page, "mobile")
            page.get_by_role("link", name="Clear").click()
            expect(page.locator("#message")).to_have_value("")
            assert not errors, errors
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)

if __name__ == "__main__":
    main()
