"""Builds the presentation: all slides in one page (prezentacia.html) and a PDF (RehaPiano_prezentacia.pdf).

Run from anywhere:
    python docs/prezentacia/build_pdf.py            # HTML + PDF (needs Edge or Chrome)
    python docs/prezentacia/build_pdf.py --html     # only prezentacia.html; open it in a browser, Print -> Save as PDF
Slides are in slides/<id>.html, their order in deck.json, the shared look in deck.css, pictures in img/.
"""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "google-chrome", "chromium", "chromium-browser", "microsoft-edge"]
# <x-icon> is drawn only by the online deck (claude.ai); in the HTML/PDF it becomes this check mark.
CHECK = ('<svg width="48" height="48" viewBox="0 0 48 48" style="flex:none"><circle cx="24" cy="24" r="21" fill="none" '
         'stroke="#2A78D6" stroke-width="4"/><path d="M14 25l7 7 13-14" fill="none" stroke="#2A78D6" stroke-width="4" '
         'stroke-linecap="round" stroke-linejoin="round"/></svg>')
PAGE_CSS = """@page { size: 1920px 1080px; margin: 0 }
* { margin: 0 }
html, body { background: #FCFCFB }
body { font: 32px/1.2 'Source Sans 3', 'Segoe UI', Arial, sans-serif }
body > section { width: 1920px; height: 1080px; overflow: hidden; box-sizing: border-box; position: relative;
  break-after: page; -webkit-print-color-adjust: exact; print-color-adjust: exact }
aside { display: none !important }  /* speaker notes */
h1 { font-size: 96px } h2 { font-size: 64px } h3 { font-size: 44px }
.fragment { opacity: 1 !important; transform: none !important }  /* click steps: shown opened */
*, *::before, *::after { animation: none !important; transition: none !important }
.col > .grow { min-height: 0 }
@media screen { body > section { margin: 0 auto 24px } }
"""


def build_html():
    index = json.loads((HERE / "deck.json").read_text(encoding="utf-8"))
    fonts = "".join(f'<link rel="stylesheet" href="{face["href"]}">' for face in index["faces"].values())
    slides = [re.sub(r"<x-icon[^>]*></x-icon>", CHECK, (HERE / "slides" / f"{slide}.html").read_text(encoding="utf-8"))
              for slide in index["order"]]
    page = (f"<!doctype html><html lang='sk'><head><meta charset='utf-8'><title>{index['title']}</title>{fonts}"
            f"<style>{(HERE / 'deck.css').read_text(encoding='utf-8')}</style><style>{PAGE_CSS}</style></head>"
            "<body>" + "\n".join(slides) + "</body></html>")
    out = HERE / "prezentacia.html"
    out.write_text(page, encoding="utf-8")
    print(f"{out}  ({len(slides)} slides)")
    return out


def build_pdf(html):
    browser = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if browser is None:
        print("No Edge or Chrome found: open prezentacia.html in a browser and use Print -> Save as PDF.")
        return
    pdf = HERE / "RehaPiano_prezentacia.pdf"
    subprocess.run([shutil.which(browser) or browser, "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                    "--no-pdf-header-footer", "--virtual-time-budget=8000", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, capture_output=True)
    print(pdf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--html", action="store_true", help="only build prezentacia.html")
    arguments = parser.parse_args()
    page = build_html()
    if not arguments.html:
        build_pdf(page)
