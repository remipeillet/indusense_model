"""Convertit un rapport Markdown en PDF (Markdown -> HTML -> PDF via xhtml2pdf).

Usage :
    uv run python scripts/rapport_to_pdf.py                  # RAPPORT_MODELE.md
    uv run python scripts/rapport_to_pdf.py RAPPORT_BOTTLE.md  # rapport au choix
"""
import os
import re
import sys

import markdown
from xhtml2pdf import pisa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_src_arg = sys.argv[1] if len(sys.argv) > 1 else "RAPPORT_MODELE.md"
SRC = _src_arg if os.path.isabs(_src_arg) else os.path.join(ROOT, _src_arg)
OUT = os.path.splitext(SRC)[0] + ".pdf"

# Caractères hors police PDF par défaut -> équivalents lisibles.
REPLACEMENTS = {
    "→": "->", "⇒": "=>", "–": "-", "—": "-", "…": "...",
    "≈": "~", "≫": ">>", "≤": "<=", "≥": ">=", "✅": "", "⚠️": "(!)", "⚠": "(!)",
}

CSS = """
@page { size: A4; margin: 1.6cm; }
body { font-family: Helvetica; font-size: 10.5pt; line-height: 1.4; color: #222; }
h1 { font-size: 19pt; color: #1a1a1a; }
h2 { font-size: 14pt; margin-top: 16px; border-bottom: 1px solid #cccccc; padding-bottom: 2px; }
h3 { font-size: 12pt; margin-top: 10px; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 8px 0; }
th, td { border: 1px solid #999999; padding: 3px 6px; }
th { background-color: #eeeeee; }
code { font-family: Courier; background-color: #f2f2f2; font-size: 9pt; }
img { width: 14cm; }
"""


def build_html() -> str:
    md = open(SRC, encoding="utf-8").read()
    for k, v in REPLACEMENTS.items():
        md = md.replace(k, v)
    body = markdown.markdown(md, extensions=["tables", "fenced_code"])
    # largeur fixe sur les images (mise à l'échelle proportionnelle par xhtml2pdf)
    body = re.sub(r"<img ", '<img style="width:14cm" ', body)
    html = f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>'
    # filet de sécurité : retire tout caractère hors Latin-1 restant
    return html.encode("latin-1", "ignore").decode("latin-1")


def link_callback(uri, rel):
    """Résout les chemins d'images relatifs vers des chemins absolus."""
    path = os.path.join(ROOT, uri)
    return path if os.path.exists(path) else uri


def main():
    html = build_html()
    with open(OUT, "wb") as f:
        status = pisa.CreatePDF(html, dest=f, link_callback=link_callback)
    if status.err:
        raise SystemExit(f"Échec de la génération PDF ({status.err} erreurs)")
    print(f"PDF généré : {OUT} ({os.path.getsize(OUT) // 1024} Ko)")


if __name__ == "__main__":
    main()
