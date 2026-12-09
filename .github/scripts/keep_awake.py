"""Visit the Streamlit app in a headless browser so Community Cloud keeps it awake.

If the app is asleep, press the wake-up button. Then wait until the app's own
title appears. Exits with an error if it never loads, so the workflow run fails
and GitHub sends a notification.
"""
import os
import sys
import time

from playwright.sync_api import sync_playwright

APP_URL = os.environ.get(
    "APP_URL", "https://ecommerce-customer-segmentation-churn-pratyusa.streamlit.app/"
)
APP_TEXT = "Customer Segmentation"
WAKE_BUTTON = "Yes, get this app back up"
TIMEOUT_S = 240


def frame_has(page, text):
    for frame in page.frames:
        try:
            if frame.get_by_text(text, exact=False).count() > 0:
                return frame
        except Exception:
            pass
    return None


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=90_000)

        deadline = time.time() + TIMEOUT_S
        woke = False
        while time.time() < deadline:
            if not woke:
                frame = frame_has(page, WAKE_BUTTON)
                if frame is not None:
                    print("App was asleep; pressing the wake-up button.")
                    frame.get_by_text(WAKE_BUTTON, exact=False).first.click()
                    woke = True
            # The app's heading lives in Streamlit's own markup; the sleep page never shows it.
            for frame in page.frames:
                try:
                    heading = frame.locator("h1").filter(has_text=APP_TEXT)
                    if heading.count() > 0:
                        print(f"App is awake: found '{heading.first.inner_text().strip()}'.")
                        time.sleep(10)  # stay connected briefly so the visit registers
                        browser.close()
                        return 0
                except Exception:
                    pass
            time.sleep(5)

        print(f"App did not load within {TIMEOUT_S}s.", file=sys.stderr)
        page.screenshot(path="streamlit-page.png", full_page=True)
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())
