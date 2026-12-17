"""Render selected PDF pages for visual verification."""
from __future__ import annotations

import sys
from pathlib import Path

import fitz


def main() -> None:
    out = Path(r"D:\Projects-practice\Rail-CRAG\docs\_pdf_pages")
    out.mkdir(parents=True, exist_ok=True)
    root = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards\originals\gb")
    specs = {
        "GB-T2585-2021": [1, 6, 7, 8, 10, 11],
        "GB-T5599-2019": [1, 11, 12],
        "GB-T16904.1-2006": [1, 3, 4],
        "GB-T16904.2-2025": [1, 8, 10, 13, 14],
        "GB-T37330-2019": [1, 4, 6, 7],
        "GB-T37439-2019": [1, 6, 7, 11, 12, 14, 21],
        "GB146.1-2020": [1, 3, 4],
        "GB146.2-2020": [1, 3, 4],
    }
    for std, pages in specs.items():
        pdf = fitz.open(root / f"{std}.pdf")
        for page in pages:
            if page < 1 or page > len(pdf):
                continue
            pix = pdf[page - 1].get_pixmap(dpi=150)
            target = out / f"{std}_p{page}.png"
            pix.save(target)
            print("rendered", target)


if __name__ == "__main__":
    main()
