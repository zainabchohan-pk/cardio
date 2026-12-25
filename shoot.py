"""Take UI screenshots of the running Streamlit app with headless Playwright.
Usage: start `streamlit run app.py --server.headless true` first, then run this file."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(__file__).resolve().parent / "screenshots"


def wait_ready(page):
    """Wait until Streamlit has finished rerunning the script."""
    page.wait_for_selector("text=Model comparison", timeout=90000)
    page.wait_for_timeout(1500)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60000)
    page.wait_for_timeout(1500)
    errors = page.locator('[data-testid="stException"]')
    if errors.count():
        raise RuntimeError("Streamlit error on page: " + errors.first.inner_text()[:500])


def set_threshold(page, value, current=0.50, step=0.05):
    """Move the threshold slider with the keyboard (one arrow press = one step)."""
    slider = page.get_by_role("slider", name="Decision threshold")
    if slider.count() == 0:
        slider = page.locator('[data-testid="stSidebar"] [role="slider"]').last
    slider.focus()
    presses = round(abs(current - value) / step)
    key = "ArrowLeft" if value < current else "ArrowRight"
    for _ in range(presses):
        page.keyboard.press(key)
        page.wait_for_timeout(100)
    page.wait_for_timeout(2500)
    wait_ready(page)


def scroll_to(page, text):
    """Scroll Streamlit's main container so the heading containing `text` is at the top."""
    page.get_by_role("heading", name=text).first.evaluate(
        "e => e.scrollIntoView({block: 'start'})")
    page.wait_for_timeout(2500)  # let matplotlib images finish re-rendering
    wait_ready(page)


def launch_browser(p):
    """Use Playwright's Chromium if installed, otherwise the system Edge or Chrome."""
    for kwargs in [{}, {"channel": "msedge"}, {"channel": "chrome"}]:
        try:
            return p.chromium.launch(**kwargs)
        except Exception as e:
            print("Browser launch failed", kwargs, type(e).__name__)
    raise RuntimeError("No usable browser for Playwright")


def main():
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = launch_browser(p)
        page = browser.new_page(viewport={"width": 1400, "height": 1000})
        page.goto(URL)
        wait_ready(page)
        page.screenshot(path=str(OUT / "ui_prediction.png"))
        scroll_to(page, "Test-set performance")
        page.screenshot(path=str(OUT / "ui_metrics.png"))
        set_threshold(page, 0.30)
        scroll_to(page, "Test-set performance")
        page.screenshot(path=str(OUT / "ui_threshold.png"))
        scroll_to(page, "Model comparison")
        page.screenshot(path=str(OUT / "ui_comparison.png"))
        browser.close()
    print("Screenshots saved to", OUT)


if __name__ == "__main__":
    main()
