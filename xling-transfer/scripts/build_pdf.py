"""Render a Markdown file to PDF through HTML + headless Google Chrome.

Usage: python scripts/build_pdf.py report/report.md report.pdf [--style report|doc]
Images are resolved relative to the Markdown file. Prints the number of pages.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import markdown
import pymupdf

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 17mm 16mm 17mm 16mm; }
body { font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 9.6pt; line-height: 1.34; color: #1b1b1b; }
h1 { font-size: 17pt; margin: 0 0 4px 0; text-align: center; }
h2 { font-size: 12.5pt; margin: 14px 0 4px; border-bottom: 1px solid #bbb; padding-bottom: 2px; }
h3 { font-size: 10.6pt; margin: 10px 0 3px; }
p { margin: 4px 0 6px; text-align: justify; }
table { border-collapse: collapse; margin: 6px auto 8px; font-size: 7.6pt; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 2px 4px; text-align: center; }
th { background: #eee; }
td:first-child, th:first-child { text-align: left; }
img { max-width: 100%; display: block; margin: 6px auto; }
.cap, em.cap { font-size: 8.4pt; color: #444; display:block; text-align:center; }
code { font-family: Menlo, monospace; font-size: 8.3pt; background: #f3f3f3; padding: 0 2px; }
pre { background: #f3f3f3; padding: 6px; font-size: 7.8pt; overflow: hidden; white-space: pre-wrap; }
pre code { background: none; }
blockquote { margin: 4px 0 6px 10px; padding-left: 8px; border-left: 3px solid #ccc; color: #333; }
.center { text-align: center; }
.small { font-size: 8.4pt; }
ol.refs li, .refs p { font-size: 8.3pt; margin: 1px 0; text-align: left; }
"""


def build(md_path: Path, pdf_path: Path) -> int:
    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html", "sane_lists"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=md_path.parent, delete=False, encoding="utf-8") as f:
        f.write(html)
        tmp = Path(f.name)
    try:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf_path.resolve()}", tmp.resolve().as_uri()],
                       check=True, capture_output=True, timeout=180)
    finally:
        tmp.unlink(missing_ok=True)
    return len(pymupdf.open(pdf_path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("md"); ap.add_argument("pdf")
    a = ap.parse_args()
    print("pages:", build(Path(a.md), Path(a.pdf)))
