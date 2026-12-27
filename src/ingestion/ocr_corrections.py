"""Verified OCR correction rules applied at ingestion time.

The rules live in ``data/ocr_corrections.json``.  Each rule is scoped by
``(file, page)`` so that identical OCR mistakes on other pages are not
silently changed.  A rule whose ``page`` is ``"all"`` applies to every page of
the named file.  Corrections are literal substring replacements by default;
an entry with ``"regex": true`` is interpreted as a regular expression (used
for pattern-wide repairs such as a table of misread comparison operators).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORRECTIONS_PATH = PROJECT_ROOT / "data" / "ocr_corrections.json"
_REQUIRED_FIELDS = (
    "file",
    "page",
    "clause",
    "pattern",
    "replacement",
    "verified_by",
    "verified_at",
    "pdf_path",
    "note",
)
_MASK_OPEN = "\ue000"
_MASK_CLOSE = "\ue001"


def validate_correction(entry: Dict[str, Any]) -> List[str]:
    """Return a list of problems with one correction entry."""
    problems: List[str] = []
    for field in _REQUIRED_FIELDS:
        if field not in entry:
            problems.append(f"missing field {field!r}")
    for field in ("file", "pattern", "replacement", "verified_by", "verified_at", "pdf_path"):
        if field in entry and not str(entry.get(field) or "").strip():
            problems.append(f"empty field {field!r}")
    page = entry.get("page")
    if not (isinstance(page, int) and page >= 1) and not (
        isinstance(page, str) and page.strip().lower() == "all"
    ):
        problems.append(f"page must be a positive integer or 'all', got {page!r}")
    if entry.get("pattern") == entry.get("replacement"):
        problems.append("pattern and replacement are identical")
    if entry.get("regex"):
        try:
            re.compile(str(entry.get("pattern") or ""))
        except re.error as exc:
            problems.append(f"invalid regex pattern: {exc}")
    for protected in entry.get("protect_patterns") or []:
        try:
            re.compile(str(protected))
        except re.error as exc:
            problems.append(f"invalid protect pattern: {exc}")
    return problems


@lru_cache(maxsize=4)
def load_corrections(path: Optional[str] = None) -> Tuple[Dict[str, Any], ...]:
    """Load and validate correction rules, returning an immutable tuple."""
    source = Path(path) if path else DEFAULT_CORRECTIONS_PATH
    if not source.exists():
        return ()
    payload = json.loads(source.read_text(encoding="utf-8"))
    entries: Iterable[Dict[str, Any]]
    if isinstance(payload, dict):
        entries = payload.get("corrections") or []
    elif isinstance(payload, list):
        entries = payload
    else:
        raise ValueError(f"{source} must contain a JSON array or an object with 'corrections'")
    validated: List[Dict[str, Any]] = []
    for index, raw in enumerate(entries):
        if not isinstance(raw, dict):
            raise ValueError(f"correction #{index} is not an object")
        entry = dict(raw)
        entry.setdefault("id", f"OCR-{index + 1:03d}")
        problems = validate_correction(entry)
        if problems:
            raise ValueError(
                f"invalid corrections entry {entry.get('id')}: " + "; ".join(problems)
            )
        validated.append(entry)
    return tuple(validated)


def _matches(entry: Dict[str, Any], file_name: str, page: Optional[int]) -> bool:
    if str(entry.get("file") or "") != file_name:
        return False
    rule_page = entry.get("page")
    if isinstance(rule_page, str) and rule_page.strip().lower() == "all":
        return True
    if page is None:
        return False
    return int(rule_page) == int(page)


def _mask_patterns(
    text: str,
    patterns: Sequence[str],
) -> Tuple[str, List[Tuple[str, str]], List[Tuple[int, int]]]:
    """Temporarily mask protected spans, retaining a source-position map.

    The returned mapping maps each character in the masked string to
    ``(original_start, original_end)``.  This lets callers find matches without
    exposing characters that the rule explicitly protects.
    """
    value = str(text or "")
    mapping: List[Tuple[int, int]] = [(index, index + 1) for index in range(len(value))]
    protected: List[Tuple[str, str]] = []
    for pattern in patterns:
        compiled = re.compile(str(pattern))
        pieces: List[str] = []
        new_mapping: List[Tuple[int, int]] = []
        cursor = 0
        for match in compiled.finditer(value):
            if match.end() <= match.start():
                continue
            token = f"{_MASK_OPEN}{chr(0xE100 + len(protected))}{_MASK_CLOSE}"
            protected.append((token, match.group(0)))
            pieces.append(value[cursor : match.start()])
            new_mapping.extend(mapping[cursor : match.start()])
            pieces.append(token)
            start_original = mapping[match.start()][0]
            end_original = mapping[match.end() - 1][1]
            new_mapping.extend([(start_original, end_original)] * len(token))
            cursor = match.end()
        pieces.append(value[cursor:])
        new_mapping.extend(mapping[cursor:])
        value = "".join(pieces)
        mapping = new_mapping
    return value, protected, mapping


def _apply_rule(value: str, entry: Dict[str, Any]) -> Tuple[str, int]:
    """Apply one matching rule to raw text, restoring protected spans."""
    pattern = str(entry.get("pattern") or "")
    replacement = str(entry.get("replacement") or "")
    if not pattern:
        return value, 0
    working, protected, _mapping = _mask_patterns(
        value, [str(item) for item in (entry.get("protect_patterns") or [])]
    )
    if entry.get("regex"):
        updated, count = re.subn(pattern, replacement, working)
    else:
        count = working.count(pattern)
        updated = working.replace(pattern, replacement) if count else working
    if not count:
        return value, 0
    for token, original in protected:
        updated = updated.replace(token, original)
    return updated, count


def rule_match_spans(
    text: str,
    entry: Dict[str, Any],
) -> List[Tuple[int, int]]:
    """Return source spans matched by one rule, excluding protected spans.

    This is a read-only helper for scanners that need to decide whether a
    suspect token is already covered by a verified rule.  It does not modify
    ``text``.
    """
    pattern = str(entry.get("pattern") or "")
    if not pattern:
        return []
    working, _protected, mapping = _mask_patterns(
        text, [str(item) for item in (entry.get("protect_patterns") or [])]
    )
    if not mapping:
        return []
    if entry.get("regex"):
        matches: Iterable[re.Match[str]] = re.finditer(pattern, working)
    else:
        matches = re.finditer(re.escape(pattern), working)
    spans: List[Tuple[int, int]] = []
    for match in matches:
        if match.end() <= match.start():
            continue
        spans.append((mapping[match.start()][0], mapping[match.end() - 1][1]))
    return spans


def apply_corrections(
    file_name: str,
    page: Optional[int],
    text: str,
    corrections: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, List[str]]:
    """Apply every matching verified rule and return (text, applied rule ids).

    Rules are applied in file order.  The returned list contains one id for
    each rule that actually replaced at least one occurrence.
    """
    rules = tuple(corrections) if corrections is not None else load_corrections()
    value = str(text or "")
    applied: List[str] = []
    for entry in rules:
        if not _matches(entry, Path(str(file_name)).name, page):
            continue
        value, count = _apply_rule(value, entry)
        if not count:
            continue
        applied.append(str(entry.get("id") or ""))
    return value, [item for item in applied if item]


__all__ = [
    "DEFAULT_CORRECTIONS_PATH",
    "apply_corrections",
    "load_corrections",
    "rule_match_spans",
    "validate_correction",
]
