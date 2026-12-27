"""Offline answer-contract gate for numeric claims and structured citations.

This module is deliberately a *structural and numeric* gate.  It rejects an
answer whose numbers, units, comparators or citation metadata do not match a
local relation in the cited evidence.  It cannot prove that prose without
numbers is entailed by the evidence, and it is not a semantic truth oracle.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

ANSWER_SECTIONS = ("结论", "依据", "适用条件", "版本状态", "未覆盖")
REFUSAL_SENTENCE = "抱歉，现行语料中无法确认该问题，请查阅原标准。"
REFUSAL_UNCOVERED_PREFIX = "本语料未收录该标准、条款或表格；相近的标准有："
UNSUPPORTED_COMPARATOR = "?"

# Only the five contract headings delimit sections, and only at the start of a
# line.  Evidence quotes legitimately contain labels such as 【标准名称】 (the
# generator's evidence header uses exactly that label); those are content, not
# answer-contract structure.  Restricting the delimiter here also keeps a
# canonical-looking label quoted inline from silently swallowing the rest of
# the 【依据】 section.
_SECTION_NAMES_PATTERN = "|".join(ANSWER_SECTIONS)
_SECTION_RE = re.compile(
    rf"(?m)^[ \t]*【(?P<name>{_SECTION_NAMES_PATTERN})】"
    rf"(?P<body>.*?)(?=^[ \t]*【(?:{_SECTION_NAMES_PATTERN})】|\Z)",
    re.S,
)
_CITATION_RE = re.compile(r"\[(\d+)\]")
_STANDARD_ID_RE = re.compile(
    r"(?:GB/T|GB|TB/T|TB)\s*/?\s*\d+(?:\.\d+)?(?:\s*[—–−\-－]\s*\d{4})?",
    re.IGNORECASE,
)
_CLAUSE_REF_RE = re.compile(r"第\s*\d+(?:\.\d+){0,4}\s*条?\s*")
_DATE_RE = re.compile(r"(?:19|20)\d{2}-\d{2}-\d{2}")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}(?=年)")
_STANDARD_TOKEN = (
    r"(?:GB/T|GB|TB/T|TB)\s*\d+(?:\.\d+)?"
    r"(?:\s*[—–−\-－]\s*(?:19|20)\d{2})?"
)
_CITATION_REF_RE = re.compile(
    r"\[(?P<id>\d+)\]\s*(?P<standard>" + _STANDARD_TOKEN + r")(?P<rest>.*)"
)
_REFERENCE_START_RE = re.compile(r"\[\d+\]\s*(?=" + _STANDARD_TOKEN + r")", re.I)
_PAGE_REF_RE = re.compile(r"第(\d+)页")
_CLAUSE_TOKEN_RE = re.compile(r"第([0-9a-z]+(?:\.[0-9a-z]+)*)条")
_TABLE_TOKEN_RE = re.compile(r"表([a-z]?\d+(?:[.\-]\d+)*(?:\(续\d*\))?)")
_REFERENCE_QUOTE_RE = re.compile(r"[「『“\"]")

# ---------------------------------------------------------------------------
# One comparator vocabulary.  Parser tokens, canonical directions and the
# evidence scanner are all derived from this table (longest phrase first).
# ---------------------------------------------------------------------------
_COMPARATOR_DEFINITIONS: tuple[tuple[str, str], ...] = (
    ("不应超过", "≤"),
    ("不得超过", "≤"),
    ("不超过", "≤"),
    ("不大于", "≤"),
    ("不应大于", "≤"),
    ("不得大于", "≤"),
    ("不高于", "≤"),
    ("不得高于", "≤"),
    ("不应高于", "≤"),
    ("不多于", "≤"),
    ("不得多于", "≤"),
    ("不应多于", "≤"),
    # “至少每 4 m” bounds the spacing between adjacent marks (maximum period
    # 4 m), not the magnitude as a lower bound.  It gets its own canonical
    # token so it can never be read as “≥4 m”; a plain upper bound (“≤4 m”)
    # does not support the periodic claim either.  Both sides must use the
    # same interval construction.
    ("至少每隔", "≤每"),
    ("至少每", "≤每"),
    ("小于等于", "≤"),
    ("小于或等于", "≤"),
    ("最多", "≤"),
    ("至多", "≤"),
    ("≤", "≤"),
    ("⩽", "≤"),
    ("≦", "≤"),
    ("不应小于", "≥"),
    ("不得小于", "≥"),
    ("不小于", "≥"),
    ("不少于", "≥"),
    ("不应少于", "≥"),
    ("不得少于", "≥"),
    ("大于等于", "≥"),
    ("大于或等于", "≥"),
    ("不低于", "≥"),
    ("不得低于", "≥"),
    ("不应低于", "≥"),
    ("至少", "≥"),
    ("≥", "≥"),
    ("⩾", "≥"),
    ("≧", "≥"),
    ("小于", "<"),
    ("<", "<"),
    ("大于", ">"),
    (">", ">"),
    ("±", "±"),
    ("等于", "="),
    ("=", "="),
)
_COMPARATORS = dict(_COMPARATOR_DEFINITIONS)
_COMPARATOR_PHRASES = tuple(
    sorted(_COMPARATORS, key=len, reverse=True)
)
_COMPARATOR_ALTERNATION = "|".join(
    re.escape(phrase) for phrase in _COMPARATOR_PHRASES
)
_COMPARATOR_RE = re.compile(_COMPARATOR_ALTERNATION)
# A chained comparison such as ``2.50<W≤2.75`` or ``250 m≤R≤400 m`` has a
# numeric endpoint on both sides.  Only a short symbolic variable (letters,
# Greek symbols, optional subscript digits, or a ratio such as ``Q/P``) may
# stand between the two comparators.  Prose, punctuation, and numeric
# endpoints intentionally do not match this narrow form.
_CHAIN_VARIABLE_PATTERN = (
    r"[a-z\u0370-\u03ff][a-z\u0370-\u03ff0-9_]{0,7}"
    r"(?:/[a-z\u0370-\u03ff][a-z\u0370-\u03ff0-9_]{0,7})?"
)
_CHAIN_VARIABLE_RE = re.compile(_CHAIN_VARIABLE_PATTERN)
_CHAIN_AFTER_RE = re.compile(
    r"^(?P<first>" + _COMPARATOR_ALTERNATION + r")"
    r"(?P<variable>" + _CHAIN_VARIABLE_PATTERN + r")"
    r"(?P<second>" + _COMPARATOR_ALTERNATION + r")"
    r"(?=[+\-−]?\d)"
)
_ALLOWED_TRAILING_RE = re.compile(r"^[为的是均有都约值应限可大约]*$")
# A comparator can govern a value introduced by a bounded attributive phrase,
# e.g. “不应超过预应力钢丝总数的 0.5%”.  The phrase before “的” is retained
# as a qualifier and must match the cited evidence relation as well, so the
# comparator cannot be borrowed from an unrelated “不应超过 0.5%” statement.
_ATTRIBUTIVE_TRAILING_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z]{1,24}的$")
_NEGATION_TAIL_RE = re.compile(r"(?:不[应得能可宜允]?|未|勿|非)$")
_NEGATED_COMPARISON_RE = re.compile(
    r"(?:不[应得能可宜允许]?|未|勿|非)"
    r"[^。；;，,、|\n]{0,4}"
    r"(?:超过|超出|大于|多于|高于|小于|少于|低于|短于|长于|至多|至少|达到|不足)"
)
_BOUNDARY_RE = re.compile(r"[。；;，,、|.\r\n]")

# ---------------------------------------------------------------------------
# Numeric/unit vocabulary.  The number pattern is shared by claim extraction
# and evidence scanning; unit conversion parses both sides with the same
# scientific-notation parser.
# ---------------------------------------------------------------------------
_UNSIGNED_NUMBER_CORE = r"\d+(?:[ \u00a0]\d{3})*(?:\.\d+)*"
_NUMBER_CORE = r"[+\-−]?" + _UNSIGNED_NUMBER_CORE
_EXPONENT = r"(?:\^?\s*[⁺+\-−⁻]?\s*(?:\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
_SCIENTIFIC = r"\s*[×xX]\s*10\s*" + _EXPONENT
_RANGE_TAIL = (
    r"(?:\s*[～~]\s*[+\-−]?\d+(?:[ \u00a0]\d{3})*(?:\.\d+)*(?:\s*"
    + r"(?:"
    + _SCIENTIFIC
    + r")"
    + r")?)?"
)
_TOLERANCE_TAIL = (
    r"(?:\s*/\s*[+\-−]?\d+(?:[ \u00a0]\d{3})*(?:\.\d+)*(?:\s*"
    + r"(?:"
    + _SCIENTIFIC
    + r")"
    + r")?)?"
)
_UNIT_PATTERN = (
    r"mm/mm|mm/1\.5\s*m|mm/3\s*m|mm/1\s*m|mm/300\s*mm|mm/全长|"
    r"m/s²|m/s2|m/s|km/h|ppm|PPM|kg/m|N/mm²|N/mm2|MPa|Pa|HBW|kN|kW|min|"
    r"mm²|μm|µm|um|微米|mm|℃|°|‰|%|km|cm|h|d|m|kg|t|毫米|厘米|"
    r"公里每小时|千米每小时|公里|千米|米|千克|兆帕|摄氏度|牛|个/m²|个/m2|"
    r"根|套|个|年|级|倍|轮|次|片|点|组|座"
)
_NUMBER_RE = re.compile(
    r"(?P<number>"
    + _NUMBER_CORE
    + r"(?:"
    + _SCIENTIFIC
    + r")?"
    + _RANGE_TAIL
    + _TOLERANCE_TAIL
    + r")\s*(?P<unit>" + _UNIT_PATTERN + r")?",
    re.IGNORECASE,
)


def _comparator_after_chain(text: str, end: int) -> Optional[str]:
    """Return the comparator directly after a chained-comparison endpoint.

    For ``2.50<W≤2.75`` the first endpoint is the lower bound and carries the
    ``<`` to its right.  Its comparator was previously read as an implicit
    ``=`` (or rejected because the next endpoint saw two comparators), which
    lost the direction of the lower bound.  The full ``number op variable op
    number`` chain is required; ordinary prose or a lone trailing comparator
    is not interpreted as a chain.
    """
    match = _CHAIN_AFTER_RE.match(text[end:])
    if match is None:
        return None
    return _COMPARATORS[match.group("first")]


def _is_single_chain_prefix(prefix: str) -> bool:
    """Whether ``prefix`` is exactly ``comparator + symbolic variable``."""
    for phrase in _COMPARATOR_PHRASES:
        if prefix.startswith(phrase):
            variable = prefix[len(phrase) :]
            return bool(variable and _CHAIN_VARIABLE_RE.fullmatch(variable))
    return False


# Convertible units grouped by dimension. Factors map to the dimension's base
# unit (metres, metres/second, fraction). Same-unit numeric literals are
# compared exactly (apart from float representation); only different units in
# the same dimension use the documented rounding tolerance below.
_UNIT_DIMENSIONS = {
    "mm": ("length", 0.001),
    "cm": ("length", 0.01),
    "m": ("length", 1.0),
    "km": ("length", 1000.0),
    "μm": ("length", 1e-6),
    "um": ("length", 1e-6),
    "微米": ("length", 1e-6),
    "km/h": ("speed", 1.0 / 3.6),
    "m/s": ("speed", 1.0),
    "‰": ("ratio", 0.001),
    "%": ("ratio", 0.01),
    "ppm": ("ratio", 1e-6),
}
_CONVERSION_REL_TOLERANCE = 0.01
_CONVERSION_ABS_TOLERANCE = 1e-12


def _fold(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    value = value.replace("～", "~").replace("⩽", "≤").replace("⩾", "≥")
    value = value.replace("−", "-")
    return "".join(value.split())


def _scan_fold(text: Any) -> str:
    """Normalize for scanning while keeping line breaks as local boundaries."""
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    value = value.replace("⩽", "≤").replace("⩾", "≥")
    value = value.replace("−", "-")
    value = re.sub(r"\r\n?|\n", "；", value)
    return "".join(value.split())


def _normalize_unit(unit: str) -> str:
    value = _fold(unit)
    aliases = {
        "毫米": "mm",
        "厘米": "cm",
        "米": "m",
        "千米": "km",
        "千米每小时": "km/h",
        "千克": "kg",
        "公里": "km",
        "微米": "μm",
        "um": "μm",
        "兆帕": "mpa",
        "摄氏度": "℃",
        "牛": "n",
    }
    return aliases.get(value, value)


def _normalize_comparator(value: Optional[str]) -> str:
    if not value:
        return "="
    folded = _fold(value)
    return _COMPARATORS.get(folded, folded)


def _quantity_values(number: str) -> Optional[list[float]]:
    """Parse a scalar/range quantity into finite floats, or ``None``."""
    text = _fold(number)
    if not text:
        return None
    parts = [part for part in re.split(r"[～~]", text) if part]
    if not parts or len(parts) > 2:
        return None
    values: list[float] = []
    for part in parts:
        match = re.fullmatch(
            r"([+\-]?\d+(?:\.\d+)?)(?:[×x]10\^?([+\-]?\d+))?", part
        )
        if not match:
            return None
        try:
            mantissa = float(match.group(1))
            exponent = int((match.group(2) or "0").replace("−", "-"))
            if abs(exponent) > 10000:
                return None
            value = mantissa * (10.0 ** exponent)
        except (OverflowError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        values.append(value)
    return values


def _quantity_value(number: str) -> float:
    """Parse one plain or scientific quantity.

    Kept as the single scalar helper; callers that may fail closed catch
    ``ValueError`` (or use :func:`_quantity_values` directly).
    """
    values = _quantity_values(number)
    if values is None or len(values) != 1:
        raise ValueError(f"unsupported numeric literal: {number!r}")
    return values[0]


def _is_token_only_number(number: str) -> bool:
    """Multidot codes and asymmetric tolerance pairs are exact tokens only."""
    text = _fold(number)
    return bool(
        re.fullmatch(r"[+\-]?\d+(?:\.\d+){2,}", text)
        or re.fullmatch(r"[+\-]?\d+(?:\.\d+)?/[+\-]?\d+(?:\.\d+)?", text)
    )


def _malformed_scientific_end(text: str, end: int) -> Optional[int]:
    """Return the consumed end of a malformed ``x10...`` suffix, if any."""
    tail = text[end:]
    if tail.startswith("^"):
        return end + 1
    if len(tail) >= 3 and tail[0] in "×x" and tail[1:3] == "10":
        cursor = end + 3
        if cursor < len(text) and text[cursor] == "^":
            cursor += 1
        if cursor < len(text) and text[cursor] in "+-−⁻⁺":
            cursor += 1
        while cursor < len(text) and (
            text[cursor].isdigit() or text[cursor] == "."
        ):
            cursor += 1
        return cursor
    return None


def _comparator_context(
    text: str, start: int, lower_bound: int = 0
) -> tuple[str, str]:
    """Resolve a comparator and an optional attributive qualifier.

    ``lower_bound`` is the end of the previous numeric expression, so a
    comparator that belonged to an earlier value cannot leak to this one.
    Unknown negative comparison wording is marked with the unsupported
    sentinel instead of being silently interpreted as exact equality.

    The qualifier is the bounded noun phrase between a known comparator and
    the value, for example ``预应力钢丝总数`` in
    ``不应超过预应力钢丝总数的 0.5%``.  It is not a free-form suffix: the
    phrase must end in ``的``, contain no digits/punctuation, and stay short.
    """
    start_of_window = max(lower_bound, start - 80)
    window = text[start_of_window:start]
    boundaries = list(_BOUNDARY_RE.finditer(window))
    if boundaries:
        window = window[boundaries[-1].end() :]
    segment = window
    if not segment:
        return "=", ""
    matches = list(_COMPARATOR_RE.finditer(segment))
    if not matches:
        if _NEGATED_COMPARISON_RE.search(segment):
            return UNSUPPORTED_COMPARATOR, ""
        return "=", ""
    last = max(matches, key=lambda item: item.end())
    trailing = segment[last.end() :]
    qualifier = ""
    if trailing:
        if _ATTRIBUTIVE_TRAILING_RE.fullmatch(trailing):
            qualifier = trailing[:-1]
        elif not _ALLOWED_TRAILING_RE.fullmatch(trailing):
            return UNSUPPORTED_COMPARATOR, ""
    prefix = segment[: last.start()]
    if prefix and not _is_single_chain_prefix(prefix):
        if _COMPARATOR_RE.search(prefix) or _NEGATION_TAIL_RE.search(prefix):
            return UNSUPPORTED_COMPARATOR, ""
    return _COMPARATORS[last.group(0)], qualifier


def _comparator_before(text: str, start: int, lower_bound: int = 0) -> str:
    """Compatibility helper returning only the comparator token."""
    return _comparator_context(text, start, lower_bound)[0]


@dataclass(frozen=True)
class Claim:
    """One numeric claim in the conclusion of the answer contract."""

    text: str
    number: str
    unit: str = ""
    comparator: str = "="
    qualifier: str = ""
    section: str = ""
    position: int = 0
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "number": self.number,
            "unit": self.unit,
            "comparator": self.comparator,
            "qualifier": self.qualifier,
            "section": self.section,
            "position": self.position,
            "error": self.error,
        }


@dataclass(frozen=True)
class _QuantityRelation:
    number: str
    unit: str
    comparator: str
    text: str
    start: int
    end: int
    qualifier: str = ""
    valid: bool = True
    error: str = ""

    def as_relation_text(self) -> str:
        unit = self.unit or ""
        return f"{self.comparator}{self.number}{unit}"


@dataclass(frozen=True)
class ClaimSupport:
    """The cited chunk and local relation that support one numeric claim."""

    claim: Claim
    citation_id: int
    chunk_id: str
    evidence_excerpt: str
    relation: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim.as_dict(),
            "citation_id": self.citation_id,
            "chunk_id": self.chunk_id,
            "evidence_excerpt": self.evidence_excerpt,
            "relation": self.relation,
        }


@dataclass
class CheckResult:
    """Result of checking claims against cited chunk content."""

    passed: bool
    claims: list[Claim] = field(default_factory=list)
    supported: list[Claim] = field(default_factory=list)
    unsupported: list[Claim] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    cited_count: int = 0
    supports: list[ClaimSupport] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "claims": [claim.as_dict() for claim in self.claims],
            "supported": [claim.as_dict() for claim in self.supported],
            "unsupported": [claim.as_dict() for claim in self.unsupported],
            "reasons": list(self.reasons),
            "cited_count": self.cited_count,
            "supports": [support.as_dict() for support in self.supports],
        }


@dataclass(frozen=True)
class CitationReference:
    """One structured ``[n] standard locator (第P页)`` citation line."""

    citation_id: int
    standard_no: str
    page: Optional[int] = None
    text: str = ""
    clause: Optional[str] = None
    table_no: Optional[str] = None


def _sections(answer: str) -> list[tuple[str, str]]:
    matches = list(_SECTION_RE.finditer(answer or ""))
    if not matches:
        return [("", answer or "")]
    return [(match.group("name").strip(), match.group("body")) for match in matches]


def _answer_bodies(answer: str) -> dict[str, str]:
    bodies: dict[str, str] = {}
    for name, body in _sections(answer):
        if name and name not in bodies:
            bodies[name] = body.strip()
    return bodies


def _structure_reasons(answer: str) -> list[str]:
    text = str(answer or "")
    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        return [
            "missing answer-contract sections: " + ", ".join(ANSWER_SECTIONS)
        ]
    reasons: list[str] = []
    heading_names = [match.group("name").strip() for match in matches]
    leading = text[: matches[0].start()]
    if leading.strip():
        reasons.append("unexpected text before the answer-contract sections")
    missing = [name for name in ANSWER_SECTIONS if name not in heading_names]
    if missing:
        reasons.append(
            "missing answer-contract sections: " + ", ".join(missing)
        )
    if tuple(heading_names) != ANSWER_SECTIONS:
        if not missing:
            reasons.append(
                "answer-contract sections must appear exactly once in order: "
                + ", ".join(ANSWER_SECTIONS)
            )
    return reasons


def _mask_non_claims(text: str) -> str:
    value = _CITATION_RE.sub(" ", text)
    value = _STANDARD_ID_RE.sub(" ", value)
    value = _CLAUSE_REF_RE.sub(" ", value)
    value = _DATE_RE.sub(" ", value)
    value = _YEAR_RE.sub(" ", value)
    return value


def _scan_quantities(text: str, *, default_unit: str = "") -> list[_QuantityRelation]:
    """Extract local number/unit/comparator relations from normalized text."""
    normalized = _scan_fold(text)
    fallback_unit = _normalize_unit(default_unit)
    relations: list[_QuantityRelation] = []
    position = 0
    previous_end = 0
    while position < len(normalized):
        match = _NUMBER_RE.search(normalized, position)
        if not match:
            break
        raw_number = re.sub(r"[\s\u00a0]+", "", match.group("number")).replace(
            "~", "～"
        )
        unit = _normalize_unit(match.group("unit") or fallback_unit)
        comparator, qualifier = _comparator_context(
            normalized, match.start(), previous_end
        )
        trailing_comparator = _comparator_after_chain(normalized, match.end())
        if trailing_comparator is not None:
            # This number is the left (lower-bound) endpoint of a chained
            # comparison.  Its direction is the comparator to its right.
            comparator = trailing_comparator
            qualifier = ""
        malformed_end = _malformed_scientific_end(normalized, match.end())
        if malformed_end is not None:
            relations.append(
                _QuantityRelation(
                    number=raw_number,
                    unit=unit,
                    comparator=comparator,
                    text=normalized[match.start() : malformed_end],
                    start=match.start(),
                    end=malformed_end,
                    qualifier=qualifier,
                    valid=False,
                    error="malformed scientific notation",
                )
            )
            previous_end = malformed_end
            position = max(malformed_end, match.end())
            continue
        values = _quantity_values(raw_number)
        parseable = values is not None or _is_token_only_number(raw_number)
        relations.append(
            _QuantityRelation(
                number=raw_number,
                unit=unit,
                comparator=comparator,
                text=normalized[match.start() : match.end()],
                start=match.start(),
                end=match.end(),
                qualifier=qualifier,
                valid=parseable,
                error="" if parseable else "unparseable numeric literal",
            )
        )
        previous_end = match.end()
        position = match.end()
    return relations


def extract_claims(answer: str) -> list[Claim]:
    """Extract numeric claims from the conclusion section only.

    The evidence quote, applicability and version sections are intentionally
    excluded: a conclusion must be supported by the cited original evidence,
    not merely by repeating its own evidence quote.
    """
    claims: list[Claim] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for section_name, body in _sections(answer):
        if section_name and section_name != "结论":
            continue
        masked = _mask_non_claims(body)
        for relation in _scan_quantities(masked):
            key = (
                relation.number,
                relation.unit,
                relation.comparator,
                relation.qualifier,
                section_name,
            )
            if key in seen:
                continue
            seen.add(key)
            claims.append(
                Claim(
                    text=relation.text,
                    number=relation.number,
                    unit=relation.unit,
                    comparator=relation.comparator,
                    qualifier=relation.qualifier,
                    section=section_name,
                    position=relation.start,
                    error=relation.error,
                )
            )
    return claims


def _chunk_id(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("id") or chunk.get("chunk_id") or "")
    return ""


def _chunk_relations(chunk: Any) -> list[_QuantityRelation]:
    """Parse bounded, same-chunk evidence snippets for local relations."""
    if isinstance(chunk, dict):
        content = str(chunk.get("content") or "")
        metadata = dict(chunk.get("metadata") or {})
        default_unit = str(metadata.get("unit") or "")
        snippets: list[tuple[str, str]] = []
        condition_snippets: list[str] = []
        if content and str(metadata.get("chunk_type") or "") == "table":
            # Semantic table rows are ``row | column | raw_cell``.  The raw
            # cell can contain several comma-separated values sharing one
            # column unit (e.g. 长度：≤20，深度：≤5 mm), so inherit a unique
            # unit only inside that same raw cell.  Never inherit across rows
            # or from a different column.
            #
            # The non-raw cells are the row/column conditions, for example
            # ``速度大于200 km/h`` or ``曲线半径250 m≤R≤400 m``.  They are
            # evidence too: a conclusion that repeats the condition must be
            # able to bind those numbers to the cited table.  Scan them as
            # separate cells with only their own explicit units.  Inheriting
            # the raw cell's unit here would misread a condition such as
            # ``9#`` as a length in millimetres.
            for line in content.splitlines():
                if "|" in line:
                    cells = line.split("|")
                    raw_cell = cells[-1].strip()
                    condition_snippets.extend(
                        cell.strip() for cell in cells[:-1] if cell.strip()
                    )
                    explicit = _scan_quantities(raw_cell)
                    units = {
                        relation.unit for relation in explicit if relation.unit
                    }
                    inherited = default_unit or (
                        next(iter(units)) if len(units) == 1 else ""
                    )
                    snippets.append((raw_cell, inherited))
                else:
                    snippets.append((line, default_unit))
        elif content:
            snippets.append((content, default_unit))
        # Explicit structured-cell fields (when present) belong to this same
        # chunk.  Do not mine standard numbers, clauses, titles or page numbers
        # as if they were numeric evidence for a claim.
        for key in ("raw", "value"):
            value = metadata.get(key)
            if value in (None, "") or isinstance(value, bool):
                continue
            text = str(value)
            if text.strip() and text.strip() not in {
                snippet.strip() for snippet, _unit in snippets
            }:
                snippets.append((text, default_unit))
        relations: list[_QuantityRelation] = []
        for snippet, inherited_unit in snippets:
            relations.extend(
                _scan_quantities(
                    snippet, default_unit=inherited_unit or default_unit
                )
            )
        for snippet in condition_snippets:
            relations.extend(_scan_quantities(snippet))
        return relations
    return _scan_quantities(str(chunk or ""))


def _exactly_equal(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=0.0)


def _relation_supports(claim: Claim, relation: _QuantityRelation) -> bool:
    if not relation.valid or claim.error:
        return False
    if claim.comparator == UNSUPPORTED_COMPARATOR:
        return False
    if relation.comparator != claim.comparator:
        return False
    if claim.qualifier != relation.qualifier:
        return False
    claim_unit = _normalize_unit(claim.unit)
    relation_unit = _normalize_unit(relation.unit)
    if (
        claim_unit == relation_unit
        and _is_token_only_number(claim.number)
        and _is_token_only_number(relation.number)
    ):
        return claim.number == relation.number
    claim_values = _quantity_values(claim.number)
    relation_values = _quantity_values(relation.number)
    if claim_values is None or relation_values is None:
        return False
    if len(claim_values) != len(relation_values):
        return False
    if claim_unit == relation_unit:
        return all(
            _exactly_equal(left, right)
            for left, right in zip(claim_values, relation_values)
        )
    target_spec = _UNIT_DIMENSIONS.get(claim_unit)
    source_spec = _UNIT_DIMENSIONS.get(relation_unit)
    if target_spec is None or source_spec is None:
        return False
    if target_spec[0] != source_spec[0]:
        return False
    for target_value, source_value in zip(claim_values, relation_values):
        target_base = target_value * target_spec[1]
        source_base = source_value * source_spec[1]
        tolerance = max(
            abs(source_base) * _CONVERSION_REL_TOLERANCE,
            _CONVERSION_ABS_TOLERANCE,
        )
        if abs(target_base - source_base) > tolerance:
            return False
    return True


def _unsupported_reason(
    claim: Claim, relations: Sequence[_QuantityRelation]
) -> str:
    if claim.error:
        return (
            f"number {claim.number!r} has a parse error ({claim.error}) "
            "in the stated unit/comparator relation"
        )
    if claim.comparator == UNSUPPORTED_COMPARATOR:
        return (
            f"comparator in claim {claim.text!r} is ambiguous or unsupported; "
            "failing closed instead of treating it as '='"
        )
    if _quantity_values(claim.number) is None and not _is_token_only_number(
        claim.number
    ):
        return (
            f"number {claim.number!r} cannot be parsed; unit/comparator "
            "support is withheld"
        )
    valid = [relation for relation in relations if relation.valid]
    same_comparator = [
        relation for relation in valid if relation.comparator == claim.comparator
    ]
    if not same_comparator:
        return (
            f"comparator {claim.comparator!r} for number {claim.number!r} "
            "has no locally bound evidence relation"
        )
    claim_unit = _normalize_unit(claim.unit)
    claim_values = _quantity_values(claim.number) or []
    same_number = [
        relation
        for relation in same_comparator
        if _quantity_values(relation.number) is not None
        and all(
            _exactly_equal(left, right)
            for left, right in zip(
                claim_values, _quantity_values(relation.number) or []
            )
        )
        and len(claim_values) == len(_quantity_values(relation.number) or [])
    ]
    if same_number:
        units_compatible = False
        for relation in same_number:
            relation_unit = _normalize_unit(relation.unit)
            if claim_unit == relation_unit:
                units_compatible = True
            else:
                target = _UNIT_DIMENSIONS.get(claim_unit)
                source = _UNIT_DIMENSIONS.get(relation_unit)
                if target is not None and source is not None and target[0] == source[0]:
                    units_compatible = True
        if not units_compatible:
            return (
                f"unit {claim.unit!r} for number {claim.number!r} is not bound "
                "to the same locally supported limit relation"
            )
    return (
        f"number {claim.number!r}, unit {claim.unit!r} and comparator "
        f"{claim.comparator!r} are not jointly supported by one local evidence relation"
    )


def check(
    claims: Sequence[Claim],
    cited_chunks: Iterable[Any],
    *,
    citation_ids: Optional[Sequence[int]] = None,
) -> CheckResult:
    """Check every claim against one local relation in a cited chunk.

    ``citation_ids`` optionally preserves the original 1-based answer numbers
    when only a subset of chunks was cited.  The first supporting chunk is
    recorded in :attr:`CheckResult.supports` for traceability.
    """
    chunks = list(cited_chunks)
    if citation_ids is None:
        ids = list(range(1, len(chunks) + 1))
    else:
        ids = list(citation_ids)
        if len(ids) != len(chunks):
            raise ValueError("citation_ids must have one entry per cited chunk")
    parsed_chunks: list[tuple[int, str, list[_QuantityRelation]]] = []
    for citation_id, chunk in zip(ids, chunks):
        parsed_chunks.append(
            (int(citation_id), _chunk_id(chunk), _chunk_relations(chunk))
        )
    all_relations = [
        relation
        for _citation_id, _chunk_id_value, relations in parsed_chunks
        for relation in relations
    ]
    supported: list[Claim] = []
    unsupported: list[Claim] = []
    supports: list[ClaimSupport] = []
    reasons: list[str] = []
    for claim in claims:
        found: Optional[ClaimSupport] = None
        for citation_id, chunk_id, relations in parsed_chunks:
            for relation in relations:
                if _relation_supports(claim, relation):
                    found = ClaimSupport(
                        claim=claim,
                        citation_id=citation_id,
                        chunk_id=chunk_id,
                        evidence_excerpt=relation.text,
                        relation=relation.as_relation_text(),
                    )
                    break
            if found is not None:
                break
        if found is not None:
            supported.append(claim)
            supports.append(found)
        else:
            unsupported.append(claim)
            reasons.append(_unsupported_reason(claim, all_relations))
    return CheckResult(
        passed=not unsupported,
        claims=list(claims),
        supported=supported,
        unsupported=unsupported,
        reasons=reasons,
        cited_count=len(chunks),
        supports=supports,
    )


def extract_citations(answer: str) -> list[int]:
    """Return all distinct citation numbers in order of first appearance."""
    ordered: list[int] = []
    for match in _CITATION_RE.finditer(answer or ""):
        value = int(match.group(1))
        if value not in ordered:
            ordered.append(value)
    return ordered


def _citation_source_text(answer: str) -> str:
    text = str(answer or "")
    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        return text
    for match in matches:
        if match.group("name").strip() == "依据":
            return match.group("body")
    return ""


def _extract_references_from_text(text: str) -> list[CitationReference]:
    references: list[CitationReference] = []
    for line in str(text or "").splitlines():
        starts = [match.start() for match in _REFERENCE_START_RE.finditer(line)]
        for position, start in enumerate(starts):
            end = starts[position + 1] if position + 1 < len(starts) else len(line)
            segment = line[start:end].strip()
            match = _CITATION_REF_RE.fullmatch(segment)
            if not match:
                continue
            rest = match.group("rest") or ""
            # The structured locator precedes the quoted evidence text.  Table
            # or clause numbers inside a quotation (e.g. a clause whose text
            # says "评定限值见表 4") are content, not locator metadata for
            # this citation.  Parse only the locator header before the quote;
            # a reference without a quote keeps the previous full-text path.
            quote_match = _REFERENCE_QUOTE_RE.search(rest)
            locator_text = rest[: quote_match.start()] if quote_match else rest
            folded_rest = _fold(locator_text)
            page_match = _PAGE_REF_RE.search(folded_rest)
            clause_match = _CLAUSE_TOKEN_RE.search(folded_rest)
            table_match = _TABLE_TOKEN_RE.search(folded_rest)
            references.append(
                CitationReference(
                    citation_id=int(match.group("id")),
                    standard_no=match.group("standard").strip(),
                    page=int(page_match.group(1)) if page_match else None,
                    text=segment,
                    clause=clause_match.group(1) if clause_match else None,
                    table_no=("表" + table_match.group(1)) if table_match else None,
                )
            )
    return references


def extract_citation_references(answer: str) -> list[CitationReference]:
    """Extract structured citation lines from 【依据】 (or bare helper text)."""
    return _extract_references_from_text(_citation_source_text(answer))


def _fold_standard(value: str) -> str:
    return (
        _fold(value)
        .replace("—", "-")
        .replace("–", "-")
        .replace("−", "-")
        .replace("－", "-")
    )


def _actual_page(metadata: dict[str, Any]) -> Any:
    page = metadata.get("page_start")
    return page if page not in (None, "") else metadata.get("page")


def _pages_equal(actual: Any, expected: int) -> bool:
    text = str(actual).strip()
    try:
        return int(text) == int(expected)
    except (TypeError, ValueError):
        return text == str(expected)


def check_citation_references(
    answer: str,
    cited_chunks: Iterable[Any],
) -> CheckResult:
    """Verify every structured citation against its numbered chunk metadata."""
    chunks = list(cited_chunks)
    references = extract_citation_references(answer)
    reasons: list[str] = []
    if not references:
        reasons.append("no parseable structured citation reference was found")
    for reference in references:
        index = reference.citation_id - 1
        if index < 0 or index >= len(chunks):
            reasons.append(
                f"citation [{reference.citation_id}] does not resolve to a cited chunk"
            )
            continue
        chunk = chunks[index]
        metadata = dict(chunk.get("metadata") or {}) if isinstance(chunk, dict) else {}
        actual_standard = str(metadata.get("standard_no") or "").strip()
        if not actual_standard:
            reasons.append(
                f"citation [{reference.citation_id}] target chunk has no standard_no metadata"
            )
        elif _fold_standard(actual_standard) != _fold_standard(reference.standard_no):
            reasons.append(
                f"citation [{reference.citation_id}] names {reference.standard_no} "
                f"but chunk standard is {actual_standard}"
            )
        actual_page = _actual_page(metadata)
        if actual_page in (None, ""):
            reasons.append(
                f"citation [{reference.citation_id}] target chunk has no page metadata"
            )
        elif reference.page is None:
            reasons.append(
                f"citation [{reference.citation_id}] must name the page of its chunk"
            )
        elif not _pages_equal(actual_page, reference.page):
            reasons.append(
                f"citation [{reference.citation_id}] names page {reference.page} "
                f"but chunk page is {actual_page}"
            )

        actual_table = _fold(str(metadata.get("table_no") or ""))
        actual_clause = _fold(str(metadata.get("clause") or ""))
        if reference.table_no is not None and (
            not actual_table or _fold(reference.table_no) != actual_table
        ):
            reasons.append(
                f"citation [{reference.citation_id}] names {reference.table_no} "
                f"but chunk table is {metadata.get('table_no') or 'missing'}"
            )
        if reference.clause is not None and (
            not actual_clause or _fold(reference.clause) != actual_clause
        ):
            reasons.append(
                f"citation [{reference.citation_id}] names clause {reference.clause} "
                f"but chunk clause is {metadata.get('clause') or 'missing'}"
            )
        if actual_table:
            if reference.table_no is None:
                reasons.append(
                    f"citation [{reference.citation_id}] must name table {metadata.get('table_no')}"
                )
        elif actual_clause:
            if reference.clause is None and actual_table == "":
                reasons.append(
                    f"citation [{reference.citation_id}] must name clause {metadata.get('clause')}"
                )
        elif str(metadata.get("chunk_type") or "") == "cover":
            if "封面" not in _fold(reference.text):
                reasons.append(
                    f"citation [{reference.citation_id}] must identify the chunk as 封面"
                )
        else:
            if "正文" not in _fold(reference.text):
                reasons.append(
                    f"citation [{reference.citation_id}] must identify a locator-less chunk as 正文"
                )
    return CheckResult(
        passed=not reasons,
        reasons=reasons,
        cited_count=len(chunks),
    )


def has_clause_or_table_evidence(chunks: Iterable[Any]) -> bool:
    """Whether any cited/retrieved chunk is clause, table or cover evidence."""
    for chunk in chunks:
        if not isinstance(chunk, dict):
            if re.search(r"第\s*\d+(?:\.\d+){1,4}\s*条", str(chunk or "")):
                return True
            continue
        metadata = chunk.get("metadata") or {}
        if str(metadata.get("doc_kind") or "") == "catalog":
            return True
        if metadata.get("clause") or metadata.get("clause_path") not in (None, "", "[]"):
            return True
        if str(metadata.get("chunk_type") or "") in {"table", "cover"}:
            return True
        if metadata.get("table_no") or metadata.get("parent_clause"):
            return True
        path = str(metadata.get("path") or metadata.get("section_path") or "")
        if re.search(r"(?<!\d)\d+(?:\.\d+){1,3}(?!\d)", path):
            return True
    return False


def decide(
    check_result: CheckResult,
    evidence: Any = None,
) -> str:
    """Return ``accept`` / ``retry`` / ``refuse``.

    ``evidence`` may be a boolean (clause/table evidence exists) or a dict with
    ``has_clause_or_table`` and ``attempt``.  The first unsupported check
    triggers one retry; a second failure refuses.
    """
    if isinstance(evidence, dict):
        has_evidence = bool(evidence.get("has_clause_or_table", True))
        attempt = int(evidence.get("attempt", 0))
    else:
        has_evidence = bool(evidence) if evidence is not None else True
        attempt = 0
    if not has_evidence:
        return "refuse"
    if check_result.passed:
        return "accept"
    return "retry" if attempt < 1 else "refuse"


def _refusal_shape_reasons(answer: str) -> list[str]:
    text = str(answer or "").strip()
    reasons = _structure_reasons(text)
    if reasons:
        return reasons
    bodies = _answer_bodies(text)
    if bodies.get("结论") != REFUSAL_SENTENCE:
        reasons.append("refusal conclusion must be exactly the fixed refusal sentence")
    if bodies.get("依据") != "无":
        reasons.append("refusal evidence section must be exactly 无")
    if bodies.get("适用条件") != "不适用":
        reasons.append("refusal applicability section must be exactly 不适用")
    if bodies.get("版本状态") != "不适用":
        reasons.append("refusal version section must be exactly 不适用")
    uncovered = bodies.get("未覆盖", "")
    if not re.fullmatch(
        re.escape(REFUSAL_UNCOVERED_PREFIX) + r"[^【\n]+。", uncovered
    ):
        reasons.append("refusal uncovered section does not match the fixed template")
    if _CITATION_RE.search(text):
        reasons.append("a refusal must not carry citation markers")
    return reasons


def is_refusal_template(answer: str) -> bool:
    """Whether ``answer`` has the exact deterministic refusal template shape."""
    return not _refusal_shape_reasons(answer)


def _refusal_result(
    *,
    passed: bool,
    reasons: list[str],
    attempt: int,
    evidence_count: int,
    trusted: bool,
) -> dict[str, Any]:
    return {
        "passed": passed,
        "claims": [],
        "supported": [],
        "unsupported": [],
        "reasons": reasons,
        "cited_count": 0,
        "supports": [],
        "decision": "refuse",
        "attempt": attempt,
        "cited_ids": [],
        "evidence_count": evidence_count,
        "refused": True,
        "code_generated_refusal": bool(passed and trusted),
        "refusal_exemption": "code_generated" if passed and trusted else None,
    }


def validate_answer(
    answer: str,
    evidence: Sequence[Any],
    *,
    attempt: int = 0,
    code_generated_refusal: bool = False,
) -> dict[str, Any]:
    """Run the shared answer-contract gate used by graph and answer chain.

    Only ``code_generated_refusal=True`` grants the trusted no-citation
    exemption and marks the result as code-generated.  A verbatim canonical
    template returned by a model is still classified as a refusal (never as a
    factual accept), but it carries no trusted marker and is replaced by the
    shared policy with the code-generated refusal.
    """
    evidence_list = list(evidence)
    if code_generated_refusal:
        reasons = _refusal_shape_reasons(answer)
        return _refusal_result(
            passed=not reasons,
            reasons=reasons,
            attempt=attempt,
            evidence_count=len(evidence_list),
            trusted=True,
        )

    text = str(answer or "")
    if is_refusal_template(text):
        # Defensive shape recognition for direct callers.  This is NOT the
        # trusted exemption: code_generated_refusal stays False, and the
        # shared policy only accepts decision == "accept" as a factual answer.
        return _refusal_result(
            passed=True,
            reasons=[],
            attempt=attempt,
            evidence_count=len(evidence_list),
            trusted=False,
        )
    claims = extract_claims(text)
    cited_ids = extract_citations(text)
    valid_ids = [index for index in cited_ids if 1 <= index <= len(evidence_list)]
    cited_chunks = [evidence_list[index - 1] for index in valid_ids]
    result = check(claims, cited_chunks, citation_ids=valid_ids)

    reference_result = check_citation_references(text, evidence_list)
    if not reference_result.passed:
        result.passed = False
        result.reasons.extend(reference_result.reasons)

    structure_reasons = _structure_reasons(text)
    if structure_reasons:
        result.passed = False
        result.reasons = structure_reasons + result.reasons

    out_of_range = [
        index for index in cited_ids if index < 1 or index > len(evidence_list)
    ]
    if out_of_range:
        result.passed = False
        for index in out_of_range:
            result.reasons.append(
                f"citation [{index}] is outside 1..{len(evidence_list)}"
            )
    if not cited_ids:
        result.passed = False
        result.reasons.append(
            "a non-refusal factual answer needs at least one real citation [n]"
        )

    parsed_ids = {
        reference.citation_id for reference in extract_citation_references(text)
    }
    missing_reference_lines = [
        index for index in cited_ids if index not in parsed_ids
    ]
    if missing_reference_lines and cited_ids:
        result.passed = False
        for index in missing_reference_lines:
            result.reasons.append(
                f"citation [{index}] has no parseable structured reference line in 【依据】"
            )

    if REFUSAL_SENTENCE in text:
        result.passed = False
        result.reasons.append(
            "the refusal sentence appeared in a non-exempt answer; "
            "only a code-generated refusal may use the exemption"
        )

    decision = decide(
        result,
        {
            "has_clause_or_table": has_clause_or_table_evidence(evidence_list),
            "attempt": attempt,
        },
    )
    return {
        **result.as_dict(),
        "decision": decision,
        "attempt": attempt,
        "cited_ids": cited_ids,
        "evidence_count": len(evidence_list),
        "refused": False,
        "code_generated_refusal": False,
        "refusal_exemption": None,
    }


__all__ = [
    "ANSWER_SECTIONS",
    "CheckResult",
    "Claim",
    "ClaimSupport",
    "CitationReference",
    "REFUSAL_SENTENCE",
    "UNSUPPORTED_COMPARATOR",
    "check",
    "check_citation_references",
    "decide",
    "extract_citations",
    "extract_citation_references",
    "extract_claims",
    "has_clause_or_table_evidence",
    "is_refusal_template",
    "validate_answer",
]
