"""Render synopsis.html to Synopsis.pdf with headless Chrome and check the page count.

    .venv\\Scripts\\python docs\\synopsis\\build_pdf.py [folder for page previews]
"""
import subprocess
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
PDF = HERE / "Synopsis.pdf"
CHROME = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
EXPECTED_PAGES = 10


def main():
    browser = next(p for p in CHROME if Path(p).exists())
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", (HERE / "synopsis.html").as_uri()],
                   check=True, capture_output=True, timeout=180)
    doc = pymupdf.open(PDF)
    print(f"{PDF.name}: {doc.page_count} pages, {PDF.stat().st_size / 1e6:.1f} MB")
    if len(sys.argv) > 1:  # page previews for a visual check
        out = Path(sys.argv[1])
        out.mkdir(parents=True, exist_ok=True)
        for i, page in enumerate(doc, 1):
            page.get_pixmap(dpi=80).save(out / f"page_{i:02d}.png")
    if doc.page_count != EXPECTED_PAGES:
        sys.exit(f"expected {EXPECTED_PAGES} pages")


if __name__ == "__main__":
    main()
