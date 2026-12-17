"""T1 fallback: compare PDF text-layer symbols with the old OCR markdown."""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import fitz

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
STD_ROOT = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards")
MARKDOWN = STD_ROOT / "markdown"
PDFS = STD_ROOT / "originals" / "gb"
OUT = STD_ROOT / "ocr_symbol_diff.json"

PAGE_RE = re.compile(r"<!-- page:(\d+) -->")
STANDARD_RE = re.compile(r"-\s*标准编号[：:]\s*([^\n]+)")
PRIMARY_SYMBOLS = ["‰", "≤", "≥", "±", "～"]
TRAP_TOKENS = ["%", "<", ">", "士", "碓", "W<", "u<", "αiy", "a_iy", "有碓", "有砟"]
HEADER_RE = re.compile(r"^(?:GB/T|GB|TB/T|TB)?\s*\d+(?:\.\d+)?\s*[—–-]\s*(?:19|20)\d{2}$")
PAGE_NUMBER_RE = re.compile(r"^[—–\-\s]*\d{1,3}[—–\-\s]*$")


def pages_of_markdown(text: str) -> dict[int, str]:
    matches = list(PAGE_RE.finditer(text))
    pages: dict[int, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        pages[int(match.group(1))] = text[match.end() : end]
    return pages


def counts(text: str, tokens: list[str]) -> dict[str, int]:
    return {token: text.count(token) for token in tokens}


def usable_text_layer(text: str) -> bool:
    """Whether the PDF's embedded text layer is readable enough to compare.

    Several originals use a subset font without a useful ToUnicode map.  Their
    text layer yields Latin placeholders or private-use glyphs rather than
    Chinese.  Such pages are recorded as unresolved instead of being treated as
    OCR differences.
    """
    if not text.strip():
        return False
    cjk = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return cjk >= 30 and cjk / max(1, len(text)) >= 0.20


def diff_key(text: str) -> str:
    """Character-only key used for the line-level PDF vs OCR comparison."""
    value = unicodedata.normalize("NFKC", text or "")
    lines = []
    for line in value.splitlines():
        line = line.strip()
        if not line or HEADER_RE.match(line) or PAGE_NUMBER_RE.match(line):
            continue
        lines.append(line)
    value = "".join(lines)
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", value).lower()


def text_diffs(pdf_text: str, md_text: str, *, min_len: int = 8) -> list[dict[str, str]]:
    """Return substantial fragments present on one side but not the other."""
    left = diff_key(pdf_text)
    right = diff_key(md_text)
    diffs: list[dict[str, str]] = []
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag in {"delete", "replace"}:
            fragment = left[i1:i2]
            if len(fragment) >= min_len:
                diffs.append({"side": "pdf_only", "text": fragment})
        if tag in {"insert", "replace"}:
            fragment = right[j1:j2]
            if len(fragment) >= min_len:
                diffs.append({"side": "markdown_only", "text": fragment})
    return diffs


def main() -> None:
    pages: list[dict[str, object]] = []
    summary: dict[str, dict[str, int]] = {}
    for markdown_path in sorted(MARKDOWN.glob("*.md")):
        pdf_path = PDFS / f"{markdown_path.stem}.pdf"
        if not pdf_path.exists():
            continue
        markdown = markdown_path.read_text(encoding="utf-8")
        standard_match = STANDARD_RE.search(markdown)
        standard_no = standard_match.group(1).strip() if standard_match else markdown_path.stem
        md_pages = pages_of_markdown(markdown)
        pdf = fitz.open(pdf_path)
        stats = {"pages": len(pdf), "usable_pages": 0, "symbol_diffs": 0,
                 "text_diffs": 0, "unresolved_pages": 0}
        for index, pdf_page in enumerate(pdf, start=1):
            pdf_text = pdf_page.get_text("text")
            md_text = md_pages.get(index, "")
            usable = usable_text_layer(pdf_text)
            pdf_counts = counts(pdf_text, PRIMARY_SYMBOLS + TRAP_TOKENS)
            md_counts = counts(md_text, PRIMARY_SYMBOLS + TRAP_TOKENS)
            symbol_diffs = [
                {"token": token, "pdf": pdf_counts[token], "markdown": md_counts[token]}
                for token in PRIMARY_SYMBOLS
                if pdf_counts[token] != md_counts[token]
            ]
            fragment_diffs = text_diffs(pdf_text, md_text) if usable else []
            unresolved_traps = [
                {"token": token, "markdown_count": md_counts[token]}
                for token in TRAP_TOKENS
                if md_counts[token] and not usable
            ]
            if usable:
                stats["usable_pages"] += 1
            else:
                stats["unresolved_pages"] += 1
            stats["symbol_diffs"] += len(symbol_diffs)
            stats["text_diffs"] += len(fragment_diffs)
            pages.append(
                {
                    "standard_no": standard_no,
                    "pdf": pdf_path.name,
                    "page": index,
                    "text_layer_usable": usable,
                    "chars": len(pdf_text),
                    "cjk": sum(1 for char in pdf_text if "\u4e00" <= char <= "\u9fff"),
                    "pdf_symbol_counts": {
                        token: pdf_counts[token] for token in PRIMARY_SYMBOLS
                    },
                    "markdown_symbol_counts": {
                        token: md_counts[token] for token in PRIMARY_SYMBOLS
                    },
                    "symbol_diffs": symbol_diffs,
                    "text_diffs": fragment_diffs,
                    "unresolved_traps": unresolved_traps,
                }
            )
        summary[standard_no] = stats

    payload = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "route": "1b-symbol-check",
        "method": (
            "PyMuPDF page text layer vs markdown anchor page; symbol counts and "
            "character-level fragments. Pages whose text layer has <30 CJK or "
            "<20% CJK are marked unresolved rather than treated as OCR errors."
        ),
        "primary_symbols": PRIMARY_SYMBOLS,
        "trap_tokens": TRAP_TOKENS,
        "summary": summary,
        "pages": pages,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total = {
        "pages": sum(item["pages"] for item in summary.values()),
        "usable_pages": sum(item["usable_pages"] for item in summary.values()),
        "symbol_diffs": sum(item["symbol_diffs"] for item in summary.values()),
        "text_diffs": sum(item["text_diffs"] for item in summary.values()),
        "unresolved_pages": sum(item["unresolved_pages"] for item in summary.values()),
    }
    print(json.dumps(total, ensure_ascii=False))


if __name__ == "__main__":
    main()
