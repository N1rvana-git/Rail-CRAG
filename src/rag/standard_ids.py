"""Canonical railway standard identifiers.

The corpus mixes Chinese standard numbers, OCR variants and colloquial
references (``GB5599``, ``GB/T 5599``, ``GB/T5599—2019``, ``gb/t 5599-2019``).
Retrieval and citations need one canonical spelling, while comparison needs to
recognise that ``GB 5599`` and ``GB/T 5599-2019`` are the same family.

This module is intentionally dependency-free and side-effect-free so it can be
used by ingestion, retrieval, evaluation and tests without importing ChromaDB or
an LLM client.  Known identifiers are embedded (rather than read from disk) so
the pure functions behave identically in every working directory.  If the
corpus catalogue changes, refresh ``KNOWN_STANDARDS`` from
``data/standards_meta.json``.

Rules
-----
* full-width characters are NFKC-normalised; em/en/full-width dashes become
  ASCII ``-``;
* Chinese or English parentheses around a year are accepted;
* all whitespace is removed internally, so ``GB/T 5599 — 2019`` is valid;
* a known family without a year resolves to the version in standards_meta.json;
* a syntactically valid identifier with an explicit year is preserved even if
  it is not in ``KNOWN_STANDARDS`` (for example a superseded edition);
* an unknown identifier without a year cannot be canonicalised and returns
  ``None``.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterator

# Known current official identifiers from data/standards_meta.json (2026.12.16-1).
KNOWN_STANDARDS: tuple[str, ...] = (
    "GB 146.1-2020",
    "GB 146.2-2020",
    "GB/T 16904.1-2006",
    "GB/T 16904.2-2025",
    "GB/T 2585-2021",
    "GB/T 37330-2019",
    "GB/T 37439-2019",
    "GB/T 5599-2019",
    "TB 10001-2016",
    "TB 10002-2017",
    "TB 10003-2016",
    "TB 10006-2016",
    "TB 10007-2017",
    "TB 10008-2015",
    "TB 10009-2016",
    "TB 10012-2019",
    "TB 10020-2017",
    "TB 10025-2019",
    "TB 10035-2018",
    "TB 10038-2022",
    "TB 10063-2016",
    "TB 10064-2019",
    "TB 10074-2016",
    "TB 10077-2019",
    "TB 10089-2015",
    "TB 10091-2017",
    "TB 10092-2017",
    "TB 10093-2017",
    "TB 10100-2018",
    "TB 10120-2019",
    "TB 10301-2020",
    "TB 10303-2020",
    "TB 10304-2020",
    "TB 10305-2020",
    "TB 10424-2018",
    "TB 10450-2020",
    "TB 10505-2019",
    "TB 10621-2014",
    "TB 10623-2014",
    "TB 10625-2017",
    "GB 50012-2012",
    "GB 50111-2006",
    "GB 50216-2019",
    "GB/T 21562-2008",
    "GB/T 32592-2023",
    "GB/T 43790-2024",
    "GB/T 50262-2024",
    "GB/T 12817-2021",
    "GB/T 32357-2015",
    "GB/T 32593-2016",
    "GB/T 3317-2006",
    "TB/T 2344.1-2020",
    "TB/T 2710.1-2015",
    "TB/T 2710.2-2015",
    "TB/T 3027-2015",
    "TB/T 3275-2018",
    "TB/T 3355-2023",
)

_ID_RE = re.compile(r"^(?P<prefix>GB/T|TB/T|GB|TB)(?P<number>\d+(?:\.\d+)?)(?:-(?P<year>(?:19|20)\d{2}))?$")
_DASHES = str.maketrans({"—": "-", "–": "-", "−": "-", "－": "-", "﹣": "-", "‑": "-"})
_PAREN_YEAR_RE = re.compile(r"\(((?:19|20)\d{2})\)")

_PREFIXES = {"GB": "GB", "GB/T": "GB", "TB": "TB", "TB/T": "TB"}
_ALTERNATE_PREFIX = {"GB": "GB/T", "GB/T": "GB", "TB": "TB/T", "TB/T": "TB"}


def _clean(raw: str) -> str:
    """Return a compact uppercase identifier candidate."""
    text = unicodedata.normalize("NFKC", raw).strip().upper().translate(_DASHES)
    text = text.replace("（", "(").replace("）", ")")
    text = _PAREN_YEAR_RE.sub(r"-\1", text)
    return re.sub(r"\s+", "", text)


def _parse(raw: str) -> tuple[str, str, str | None] | None:
    """Parse a candidate into (prefix, number, year)."""
    if not isinstance(raw, str):
        return None
    text = _clean(raw)
    match = _ID_RE.match(text)
    if not match:
        return None
    return match.group("prefix"), match.group("number"), match.group("year")


def _family(parsed: tuple[str, str, str | None]) -> tuple[str, str]:
    """Family key: GB vs TB category plus number including any part."""
    prefix, number, _year = parsed
    return _PREFIXES[prefix], number


def _known_by_family() -> dict[tuple[str, str], list[tuple[str, str, str]]]:
    index: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for standard_no in KNOWN_STANDARDS:
        parsed = _parse(standard_no)
        if parsed is None:
            continue
        prefix, number, year = parsed
        assert year is not None
        index.setdefault(_family(parsed), []).append((prefix, number, year))
    return index


_KNOWN = _known_by_family()


def normalize(raw: str) -> str | None:
    """Normalise a standard identifier to ``PREFIX NUMBER-YEAR``.

    Args:
        raw: User/corpus spelling such as ``GB5599`` or ``gb/t 5599—2019``.

    Returns:
        Canonical identifier, or ``None`` when the input is not recognisable.
    """
    parsed = _parse(raw)
    if parsed is None:
        return None
    prefix, number, year = parsed
    known = _KNOWN.get(_family(parsed))
    if known:
        # Prefer the spelling type from the official record for this family.
        known_prefix = known[0][0]
        prefix = known_prefix if prefix != known_prefix else prefix
        if year is None:
            # There is normally exactly one catalogue version per family.  If a
            # future catalogue includes several, stay deterministic and use the
            # first year in publication order from KNOWN_STANDARDS.
            year = known[0][2]
    elif year is None:
        return None
    if year is None:
        return None
    return f"{prefix} {number}-{year}"


def expand(raw: str) -> list[str]:
    """Return lexical variants for BM25/query expansion.

    Variants cover spacing, prefix type, presence of the year, and punctuation
    around the year.  The order is deterministic and begins with the canonical
    form.

    Args:
        raw: Standard identifier or family reference.

    Returns:
        list[str]: Unique variants; empty when ``raw`` cannot be normalised.
    """
    canonical = normalize(raw)
    if canonical is None:
        return []
    parsed = _parse(canonical)
    if parsed is None or parsed[2] is None:
        return [canonical]
    prefix, number, year = parsed
    base = f"{prefix} {number}"
    compact = f"{prefix}{number}"
    alternate = _ALTERNATE_PREFIX[prefix]
    variants: list[str] = [
        canonical,
        f"{prefix}{number}-{year}",
        base,
        compact,
        f"{alternate} {number}-{year}",
        f"{alternate}{number}-{year}",
        f"{alternate} {number}",
        f"{alternate}{number}",
    ]
    # OCR and Chinese printed standards commonly use an em dash before the year.
    variants.extend(
        [
            f"{prefix} {number}—{year}",
            f"{prefix}{number}—{year}",
            f"{alternate} {number}—{year}",
        ]
    )
    return list(dict.fromkeys(variants))


def same_family(a: str, b: str) -> bool:
    """Whether two identifiers belong to the same number/part family.

    Prefix type (``GB`` vs ``GB/T``, ``TB`` vs ``TB/T``) and edition year are
    ignored; the status of a particular edition must come from
    ``data/standards_meta.json``.

    Args:
        a: First identifier.
        b: Second identifier.

    Returns:
        bool: ``True`` if both parse and share category, number and part.
    """
    left = _parse(a)
    right = _parse(b)
    if left is None or right is None:
        return False
    return _family(left) == _family(right)


def same_base_family(a: str, b: str) -> bool:
    """Whether two identifiers share category and base number, ignoring parts.

    Revision-1 ``same_family`` deliberately treats ``GB/T 16904.1`` and
    ``GB/T 16904.2`` as different families (a part is part of the family key).
    Revision-2 disambiguation needs the opposite test for "other parts of the same
    standard" (GB 146.1 vs GB 146.2, GB/T 16904.1 vs GB/T 16904.2), so this
    helper compares only the part before the first dot.  Edition years and
    GB/GB-T or TB/TB-T prefix types are ignored as in ``same_family``.

    Args:
        a: First identifier.
        b: Second identifier.

    Returns:
        bool: ``True`` when both parse and share category plus base number.
    """
    left = _parse(a)
    right = _parse(b)
    if left is None or right is None:
        return False

    def base(parsed: tuple[str, str, str | None]) -> tuple[str, str]:
        prefix, number, _year = parsed
        return _PREFIXES[prefix], number.split(".", 1)[0]

    return base(left) == base(right)


def iter_known() -> Iterator[str]:
    """Yield known canonical identifiers (convenience for callers/tests)."""
    yield from KNOWN_STANDARDS


__all__ = [
    "KNOWN_STANDARDS",
    "normalize",
    "expand",
    "same_family",
    "same_base_family",
    "iter_known",
]
