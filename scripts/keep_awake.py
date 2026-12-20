"""Holder boten på Streamlit Community Cloud våken.

Gratisversjonen av Streamlit setter apper i dvale etter rundt 12 timer uten
besøk. Da må første besøkende vente opptil et minutt. Dette skriptet kjøres
av GitHub Actions med noen timers mellomrom (.github/workflows/keep-awake.yml):
det åpner appen i en ekte nettleser, trykker «vekk»-knappen hvis appen sover,
og venter til den har startet.

En vanlig HTTP-forespørsel holder ikke: den får 200 OK selv om appen sover,
fordi bare en ekte nettleser starter Python-prosessen bak appen.

Skriptet stiller ingen spørsmål til boten, så det bruker ingen AI-kvote.
"""

import sys

from playwright.sync_api import sync_playwright

APP_URL = "https://spor-shahi.streamlit.app/"
WAKE_BUTTON = "text=/get this app back up/i"


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(5_000)

        if page.locator(WAKE_BUTTON).count():
            print("Appen sov. Trykker på vekk-knappen.")
            page.locator(WAKE_BUTTON).first.click()

        # Selve appen kjører i en iframe. Vent til tittelen vises der.
        for attempt in range(24):  # opptil 2 minutter
            for frame in page.frames:
                try:
                    if frame.locator("text=Spør Shahi").count():
                        print("Appen er våken.")
                        browser.close()
                        return 0
                except Exception:
                    pass
            page.wait_for_timeout(5_000)

        print("Fant ikke appen etter 2 minutter. Sjekk spor-shahi.streamlit.app.")
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())
