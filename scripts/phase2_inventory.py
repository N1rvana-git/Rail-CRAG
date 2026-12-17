"""Inventory Phase 2 target tables and clause headings from the OCR markdown."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards\markdown")
OUT = Path(r"D:\Projects-practice\Rail-CRAG\docs\_table_inventory.json")

A_FILES = [
    "GB146.1-2020.md",
    "GB146.2-2020.md",
    "GB-T5599-2019.md",
    "GB-T2585-2021.md",
    "GB-T16904.1-2006.md",
    "GB-T16904.2-2025.md",
    "GB-T37330-2019.md",
    "GB-T37439-2019.md",
]
PAGE_RE = re.compile(r"<!-- page:(\d+) -->")
CLAUSE_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,4})\s+(\S.*)$")
CAPTION_RE = re.compile(r"^\s*表\s*[A-Z]?\d+(?:\.\d+)*(?:\s*\(续\)|\s*\(continued\))?\s*(.*)$")


def main() -> None:
    data = {}
    for name in A_FILES:
        text = (ROOT / name).read_text(encoding="utf-8")
        pages = []
        matches = list(PAGE_RE.finditer(text))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[m.end():end]
            caption_lines = []
            table_rows = 0
            for line in body.splitlines():
                if CAPTION_RE.match(line):
                    caption_lines.append(line.strip())
                if line.lstrip().startswith("|"):
                    table_rows += 1
            pages.append({"page": int(m.group(1)), "captions": caption_lines,
                          "md_table_rows": table_rows,
                          "chars": len(body)})
        # all clause-like lines with page
        clauses = []
        current_page = None
        for line in text.splitlines():
            pm = PAGE_RE.match(line.strip())
            if pm:
                current_page = int(pm.group(1))
                continue
            cm = CLAUSE_RE.match(line)
            if cm and current_page:
                clauses.append({"page": current_page, "clause": cm.group(1),
                                "title": cm.group(2)[:80]})
        data[name] = {"pages": pages, "clauses": clauses}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, info in data.items():
        print("==", name)
        for p in info["pages"]:
            if p["captions"]:
                print(p["page"], p["captions"], "md_rows", p["md_table_rows"])


if __name__ == "__main__":
    main()
