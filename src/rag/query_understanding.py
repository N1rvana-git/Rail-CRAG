"""Query understanding for standard identification and controlled expansion.

Revision 2 explicitly keeps the ranking model unchanged.  This module only adds
deterministic query understanding:

* detect standard numbers mentioned in the question;
* detect standard titles (needed for cross-talk cases such as "铁路信号设计规范"
  vs "铁路通信设计规范");
* expand a small, provenance-controlled synonym set from
  ``data/aliases.json`` (glossary + manual with basis);
* compute an affinity factor for a candidate's ``standard_no``.  The factor
  implements the allowed filter: boost the named standard, down-weight other
  parts of the same family, and down-weight other standards of the same prefix
  when the question identified a standard by title only.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from .standard_ids import normalize, same_base_family, same_family

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STANDARDS_META = PROJECT_ROOT / "data" / "standards_meta.json"
ALIASES = PROJECT_ROOT / "data" / "aliases.json"

_STANDARD_ID_RE = re.compile(
    r"(?:GB/T|GB|TB/T|TB)\s*/?\s*\d+(?:\.\d+)?(?:\s*[—–−\-－]\s*\d{4})?",
    re.IGNORECASE,
)
_TITLE_CLEAN_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+")
_METADATA_INTENT_RE = re.compile(
    r"ICS|分类号|英文名|英文名称|标准名称|完整标准名称|中文名|"
    r"发布日期|实施日期|代替|替代",
    re.IGNORECASE,
)
_BASIS_CLAUSE_RE = re.compile(r"\d+(?:\.\d+){1,4}")
_CLAUSE_REFERENCE_RE = re.compile(r"第\s*(\d+(?:\.\d+){1,4})\s*条")
_TABLE_REFERENCE_RE = re.compile(r"表\s*([A-Z]?(?:\d+)(?:\.\d+)*)", re.IGNORECASE)


def _has_standard_or_clause_basis(basis: Any) -> bool:
    """Whether a manual alias carries a citable standard/clause basis."""
    text = str(basis or "")
    if not text.strip():
        return False
    return bool(
        _STANDARD_ID_RE.search(text)
        or _BASIS_CLAUSE_RE.search(text)
        or re.search(r"第\s*\d+\s*[章条]", text)
    )


def _has_standard_number(query: str) -> bool:
    """Whether the query explicitly names a numeric standard id."""
    return bool(_STANDARD_ID_RE.search(unicodedata.normalize("NFKC", query or "")))


def _variant_in_query(variant: str, folded_query: str) -> bool:
    """Match an alias variant without firing inside units such as ``km/h``.

    Pure Chinese variants are matched as substrings.  Variants containing
    ASCII letters or digits must stand as a separate token; a single ``H``
    must not be found inside ``km/h`` or ``HBW``.
    """
    value = _fold(variant)
    if not value:
        return False
    if not re.search(r"[a-z0-9]", value):
        return value in folded_query
    pattern = r"(?<![a-z0-9/])" + re.escape(value) + r"(?![a-z0-9/])"
    return bool(re.search(pattern, folded_query))


def _fold(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    return "".join(value.split())


def _title_key(text: Any) -> str:
    return _TITLE_CLEAN_RE.sub("", unicodedata.normalize("NFKC", str(text or "")).lower())


def _prefix(canonical: str) -> str:
    match = re.match(r"^(GB/T|GB|TB/T|TB)", canonical)
    if not match:
        return ""
    return "GB" if match.group(1).startswith("GB") else "TB"


def _part_specific(canonical: str) -> bool:
    match = re.search(r"\d+(\.\d+)", canonical)
    return bool(match)


@dataclass(frozen=True)
class StandardReference:
    """A standard identified in the user query."""

    canonical: str
    via_title: bool
    part_specific: bool


@lru_cache(maxsize=1)
def _title_index() -> tuple[tuple[str, str], ...]:
    path = STANDARDS_META
    if not path.exists():
        return ()
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    index: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        standard_no = entry.get("standard_no")
        if not standard_no:
            continue
        canonical = normalize(str(standard_no)) or str(standard_no)
        titles = [str(entry.get("title") or "")]
        titles.extend(str(alias) for alias in (entry.get("aliases") or []))
        for title in titles:
            key = _title_key(title)
            if len(key) < 4:
                continue
            pair = (key, canonical)
            if pair not in seen:
                seen.add(pair)
                index.append(pair)
    return tuple(index)


@lru_cache(maxsize=1)
def _synonyms() -> tuple[tuple[str, tuple[str, ...]], ...]:
    path = ALIASES
    if not path.exists():
        return ()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    result: list[tuple[str, tuple[str, ...]]] = []
    for entry in payload.get("param_synonyms") or []:
        # Revision 3 controlled expansion: only manual aliases with a concrete
        # standard/clause basis.  Glossary-derived entries and model guesses
        # are deliberately not used here.
        if str(entry.get("source") or "").lower() != "manual":
            continue
        if not _has_standard_or_clause_basis(entry.get("basis")):
            continue
        canonical = str(entry.get("canonical") or "").strip()
        variants = tuple(
            str(item).strip()
            for item in entry.get("variants") or []
            if str(item).strip()
        )
        if canonical:
            result.append((canonical, variants))
    return tuple(result)


def detect_standard_references(query: str) -> list[StandardReference]:
    """Identify standards mentioned by number or by official title."""
    text = unicodedata.normalize("NFKC", query or "")
    refs: dict[str, StandardReference] = {}
    for match in _STANDARD_ID_RE.finditer(text):
        canonical = normalize(match.group(0))
        if not canonical:
            continue
        refs[canonical] = StandardReference(
            canonical=canonical,
            via_title=False,
            part_specific=_part_specific(canonical),
        )
    query_key = _title_key(text)
    number_canonicals = set(refs)
    for title_key, canonical in _title_index():
        if title_key not in query_key:
            continue
        existing = refs.get(canonical)
        if existing is None:
            refs[canonical] = StandardReference(
                canonical=canonical,
                via_title=True,
                part_specific=_part_specific(canonical),
            )
        elif not existing.via_title:
            # Keep the stronger number-based signal.
            refs[canonical] = existing
        elif canonical in number_canonicals:
            refs[canonical] = existing
    return list(refs.values())


def expand_query_terms(query: str) -> list[str]:
    """Return controlled canonical terms whose manual aliases occur in the query.

    Expansion is skipped when the query already contains a numeric standard
    id, and only entries with ``source=manual`` plus a standard/clause basis
    are eligible.
    """
    text = unicodedata.normalize("NFKC", query or "")
    if _has_standard_number(text):
        return []
    folded = _fold(text)
    additions: list[str] = []
    for canonical, variants in _synonyms():
        if any(_variant_in_query(variant, folded) for variant in variants):
            if _fold(canonical) not in folded and canonical not in additions:
                additions.append(canonical)
    return additions


def detect_clause_references(query: str) -> list[str]:
    """Return explicit clause numbers such as ``第5.4.2条`` in first-seen order."""
    text = unicodedata.normalize("NFKC", query or "")
    found: list[str] = []
    for match in _CLAUSE_REFERENCE_RE.finditer(text):
        clause = match.group(1)
        if clause not in found:
            found.append(clause)
    return found


def detect_table_references(query: str) -> list[str]:
    """Return table numbers such as ``表1`` in first-seen order."""
    text = unicodedata.normalize("NFKC", query or "")
    found: list[str] = []
    for match in _TABLE_REFERENCE_RE.finditer(text):
        table = "表" + match.group(1).upper()
        if table not in found:
            found.append(table)
    return found


def normalize_table_no(value: Any) -> str:
    """Normalise ``表 1`` / ``表1（续）`` to a comparison key."""
    text = unicodedata.normalize("NFKC", str(value or "")).strip().upper()
    text = re.sub(r"\s+", "", text)
    text = text.split("(")[0]
    text = text.split("（")[0]
    if text and not text.startswith("表"):
        text = "表" + text
    return text


def metadata_intent(query: str) -> bool:
    """Whether the question asks for cover/metadata fields."""
    return bool(_METADATA_INTENT_RE.search(unicodedata.normalize("NFKC", query or "")))


def standard_affinity(
    references: Iterable[StandardReference],
    standard_no: Any,
) -> tuple[float, str]:
    """Return a deterministic boost/penalty for a candidate's standard."""
    refs = list(references)
    if not refs:
        return 1.0, ""
    actual = normalize(str(standard_no or ""))
    if not actual:
        return 1.0, ""
    if any(actual == ref.canonical for ref in refs):
        return 1.35, "exact"
    if any(
        ref.part_specific
        and same_base_family(actual, ref.canonical)
        and not same_family(actual, ref.canonical)
        for ref in refs
    ):
        return 0.35, "same_family_other_part"
    actual_prefix = _prefix(actual)
    if any(
        ref.via_title and actual_prefix and actual_prefix == _prefix(ref.canonical)
        for ref in refs
    ):
        return 0.4, "title_other_same_prefix"
    return 1.0, ""


__all__ = [
    "StandardReference",
    "detect_standard_references",
    "detect_clause_references",
    "detect_table_references",
    "expand_query_terms",
    "metadata_intent",
    "normalize_table_no",
    "standard_affinity",
]
