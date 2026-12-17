"""Answer-contract citation checking (T6.2).

The functions in this module are pure and offline-testable.  Claims are the
numeric values (with optional comparator and unit) stated in the answer
conclusion and applicability section.  Evidence is the content of the chunks
that the answer cites via ``[n]`` markers.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

ANSWER_SECTIONS = ("结论", "依据", "适用条件", "版本状态", "未覆盖")
_SECTION_RE = re.compile(
    r"【(?P<name>[^】]+)】(?P<body>.*?)(?=【[^】]+】|$)", re.S
)
_CITATION_RE = re.compile(r"\[(\d+)\]")
_STANDARD_ID_RE = re.compile(
    r"(?:GB/T|GB|TB/T|TB)\s*/?\s*\d+(?:\.\d+)?(?:\s*[—–−\-－]\s*\d{4})?",
    re.IGNORECASE,
)
_CLAUSE_REF_RE = re.compile(r"第\s*\d+(?:\.\d+){0,4}\s*条?\s*")
_DATE_RE = re.compile(r"(?:19|20)\d{2}-\d{2}-\d{2}")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}(?=年)")
_CITATION_REF_RE = re.compile(
    r"\[(?P<id>\d+)\]\s*"
    r"(?P<standard>(?:GB/T|GB|TB/T|TB)\s*\d+(?:\.\d+)?(?:\s*[—–−\-－]\s*(?:19|20)\d{2})?)"
    r"(?P<rest>[^\n]*)"
)
_PAGE_REF_RE = re.compile(r"第\s*(\d+)\s*页")

_COMPARATORS = {
    "不大于": "≤",
    "不超过": "≤",
    "不得超过": "≤",
    "不得大于": "≤",
    "不应大于": "≤",
    "小于等于": "≤",
    "≥": "≥",
    "不小于": "≥",
    "不得小于": "≥",
    "不应小于": "≥",
    "大于等于": "≥",
    "小于": "<",
    "<": "<",
    "大于": ">",
    ">": ">",
    "±": "±",
    "等于": "=",
    "=": "=",
    "≤": "≤",
}
_COMPARATOR_RE = re.compile(
    r"(?P<cmp>不大于|不超过|不得超过|不得大于|不应大于|小于等于|"
    r"不小于|不得小于|不应小于|大于等于|小于|大于|等于|≤|≥|<|>|±|=)"
)
_NUMBER_RE = re.compile(
    r"(?P<number>\d+(?:[ \u00a0]\d{3})*(?:\.\d+)*"
    r"(?:\s*[×xX]\s*10\s*(?:\^?\s*[⁻−\-]?\s*(?:\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?"
    r"(?:\s*[～~]\s*\d+(?:[ \u00a0]\d{3})*(?:\.\d+)*)?)"
    r"\s*(?P<unit>mm/mm|mm/1\.5\s*m|mm/3\s*m|mm/1\s*m|mm/300\s*mm|mm/全长|"
    r"m/s²|m/s2|m/s|km/h|ppm|PPM|kg/m|N/mm²|N/mm2|MPa|Pa|HBW|kN|kW|min|mm²|"
    r"μm|µm|um|微米|mm|℃|°|‰|%|"
    r"h|d|m|kg|t|毫米|厘米|公里每小时|千米每小时|公里|千米|米|千克|兆帕|摄氏度|牛|"
    r"根|套|个|年|级|倍|轮|次|片|点|组|座)?"
)

# Convertible units grouped by dimension.  Factors map to the dimension's base
# unit (metres, metres/second, fraction).  Conversion support is deliberately
# narrow: only the unit families that appear in the standards and the frozen
# red-team set.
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
_QUANTITY_RE = re.compile(
    r"(?P<number>\d+(?:\.\d+)?(?:[×x]10\^?[-−]?\d+)?)"
    r"\s*(?P<unit>km/h|m/s|ppm|μm|µm|um|微米|mm|cm|km|m|‰|%)"
)


def _fold(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    value = value.replace("～", "~").replace("～", "~")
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
    return _COMPARATORS.get(value.strip(), value.strip())


def _quantity_value(number: str) -> float:
    """Parse a plain or ``2.5×10-4`` / OCR ``5x103`` quantity."""
    text = _fold(number)
    match = re.fullmatch(r"(\d+(?:\.\d+)?)[×x]10\^?([-−]?\d+)", text)
    if match:
        return float(match.group(1)) * (10.0 ** int(match.group(2).replace("−", "-")))
    return float(text)


def _conversion_supported(claim: Claim, evidence: str) -> bool:
    """Whether an evidence value converts to the claim's value within 1%."""
    unit = _normalize_unit(claim.unit)
    target_spec = _UNIT_DIMENSIONS.get(unit)
    if target_spec is None:
        return False
    try:
        target_value = float(claim.number) * target_spec[1]
    except ValueError:
        return False
    for match in _QUANTITY_RE.finditer(evidence):
        source_unit = _normalize_unit(match.group("unit"))
        source_spec = _UNIT_DIMENSIONS.get(source_unit)
        if source_spec is None or source_spec[0] != target_spec[0]:
            continue
        try:
            source_value = _quantity_value(match.group("number")) * source_spec[1]
        except ValueError:
            continue
        tolerance = max(abs(source_value) * 0.01, 1e-12)
        if abs(target_value - source_value) > tolerance:
            continue
        if claim.comparator != "=" and _fold(claim.comparator) not in evidence:
            continue
        return True
    return False


@dataclass(frozen=True)
class Claim:
    """One numeric claim in the conclusion/applicability sections."""

    text: str
    number: str
    unit: str = ""
    comparator: str = "="
    section: str = ""
    position: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "number": self.number,
            "unit": self.unit,
            "comparator": self.comparator,
            "section": self.section,
            "position": self.position,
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "claims": [claim.as_dict() for claim in self.claims],
            "supported": [claim.as_dict() for claim in self.supported],
            "unsupported": [claim.as_dict() for claim in self.unsupported],
            "reasons": list(self.reasons),
            "cited_count": self.cited_count,
        }


@dataclass(frozen=True)
class CitationReference:
    """One ``[n] standard ...（第P页）`` citation line."""

    citation_id: int
    standard_no: str
    page: Optional[int] = None
    text: str = ""


def _sections(answer: str) -> list[tuple[str, str]]:
    matches = list(_SECTION_RE.finditer(answer or ""))
    if not matches:
        return [("", answer or "")]
    return [(match.group("name").strip(), match.group("body")) for match in matches]


def _mask_non_claims(text: str) -> str:
    value = _CITATION_RE.sub(" ", text)
    value = _STANDARD_ID_RE.sub(" ", value)
    value = _CLAUSE_REF_RE.sub(" ", value)
    value = _DATE_RE.sub(" ", value)
    value = _YEAR_RE.sub(" ", value)
    return value


def extract_claims(answer: str) -> list[Claim]:
    """Extract numeric claims from the conclusion section.

    The evidence quote section (``【依据】``), the applicability section and
    the version-status section are intentionally excluded: the contract's
    claim rule applies to the conclusion, and a claim must be supported by the
    cited original text rather than by repeating the quote.
    """
    claims: list[Claim] = []
    seen: set[tuple[str, str, str, str]] = set()
    for section_name, body in _sections(answer):
        if section_name and section_name != "结论":
            continue
        masked = _mask_non_claims(body)
        for match in _NUMBER_RE.finditer(masked):
            number = re.sub(r"\s+", "", match.group("number"))
            if not number:
                continue
            unit = _normalize_unit(match.group("unit") or "")
            prefix = masked[max(0, match.start() - 12) : match.start()]
            comparator_match = list(_COMPARATOR_RE.finditer(prefix))
            comparator = (
                _normalize_comparator(comparator_match[-1].group("cmp"))
                if comparator_match
                else "="
            )
            text = match.group(0).strip()
            key = (number, unit, comparator, section_name)
            if key in seen:
                continue
            seen.add(key)
            claims.append(
                Claim(
                    text=text,
                    number=number,
                    unit=unit,
                    comparator=comparator,
                    section=section_name,
                    position=match.start(),
                )
            )
    return claims


def _evidence_text(chunks: Iterable[Any]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            parts.append(str(chunk.get("content") or ""))
            metadata = chunk.get("metadata") or {}
            for key in ("raw", "value", "unit", "clause", "standard_no", "title"):
                if metadata.get(key):
                    parts.append(str(metadata[key]))
        else:
            parts.append(str(chunk or ""))
    # Keep a non-whitespace separator: _fold removes whitespace, and without a
    # separator a unit at the end of one field would run into a digit at the
    # start of the next metadata field (mm + 6.1.2).
    evidence = _fold("；".join(parts))
    # Longest phrases first: "不应大于" must become ≤ before "大于" is
    # normalised, otherwise the evidence keeps "不应<" and a claim comparator
    # of ≤ fails to match.
    for source, target in (
        ("不得大于", "≤"),
        ("不得超过", "≤"),
        ("不应大于", "≤"),
        ("不应超过", "≤"),
        ("不大于", "≤"),
        ("不超过", "≤"),
        ("小于等于", "≤"),
        ("不得小于", "≥"),
        ("不应小于", "≥"),
        ("大于等于", "≥"),
        ("不小于", "≥"),
        ("小于", "<"),
        ("大于", ">"),
    ):
        evidence = evidence.replace(source, target)
    for source, target in (
        ("毫米", "mm"),
        ("厘米", "cm"),
        ("公里每小时", "km/h"),
        ("千米每小时", "km/h"),
        ("公里", "km"),
        ("千米", "km"),
        ("米", "m"),
        ("千克", "kg"),
        ("兆帕", "mpa"),
        ("摄氏度", "℃"),
        ("牛", "n"),
    ):
        evidence = evidence.replace(source, target)
    return evidence


def _number_parts(number: str) -> list[str]:
    return [part for part in re.split(r"[～~]", number) if part]


def _number_in_evidence(number: str, evidence: str) -> bool:
    """Match a number as a token, not as part of ``10.65`` or ``0.651``."""
    value = _fold(number).replace("×", "x").replace("−", "-")
    if not value:
        return True
    pattern = r"(?<![0-9.])" + re.escape(value) + r"(?![0-9.])"
    return bool(
        re.search(pattern, evidence.replace("×", "x").replace("−", "-"))
    )


def _unit_in_evidence(unit: str, evidence: str) -> bool:
    """Match a unit as an independent token (``m`` must not match ``km``/``mm``)."""
    value = _fold(unit)
    if not value:
        return True
    # A unit normally follows the number it belongs to, so a digit before the
    # unit is allowed.  A preceding Latin letter means the unit is part of a
    # larger token (m in km/mm); a trailing unit character means the same
    # (m in mm/mm², mm in mm/1.5m).
    pattern = (
        r"(?<![A-Za-z])"
        + re.escape(value)
        + r"(?![A-Za-z0-9²³%‰°℃/·])"
    )
    return bool(re.search(pattern, evidence))


def check(claims: Sequence[Claim], cited_chunks: Iterable[Any]) -> CheckResult:
    """Check every claim against the content of the cited chunks."""
    chunks = list(cited_chunks)
    evidence = _evidence_text(chunks)
    supported: list[Claim] = []
    unsupported: list[Claim] = []
    reasons: list[str] = []
    for claim in claims:
        reason_start = len(reasons)
        number = re.sub(r"\s+", "", claim.number)
        ok = True
        if number and not _number_in_evidence(number, evidence):
            ok = False
            reasons.append(f"number {claim.number!r} not found in cited chunks")
        unit = _normalize_unit(claim.unit)
        if ok and unit and not _unit_in_evidence(unit, evidence):
            ok = False
            reasons.append(f"unit {claim.unit!r} not found in cited chunks")
        if ok and claim.comparator != "=":
            if _fold(claim.comparator) not in evidence:
                ok = False
                reasons.append(
                    f"comparator {claim.comparator!r} not found in cited chunks"
                )
        if not ok and _conversion_supported(claim, evidence):
            ok = True
            del reasons[reason_start:]
        if ok:
            supported.append(claim)
        else:
            unsupported.append(claim)
    return CheckResult(
        passed=not unsupported,
        claims=list(claims),
        supported=supported,
        unsupported=unsupported,
        reasons=reasons,
        cited_count=len(chunks),
    )


def extract_citations(answer: str) -> list[int]:
    """Return citation numbers in order of first appearance."""
    ordered: list[int] = []
    for match in _CITATION_RE.finditer(answer or ""):
        value = int(match.group(1))
        if value not in ordered:
            ordered.append(value)
    return ordered


def extract_citation_references(answer: str) -> list[CitationReference]:
    """Extract [n] standard/page references from the evidence lines."""
    references: list[CitationReference] = []
    for match in _CITATION_REF_RE.finditer(answer or ""):
        rest = match.group("rest") or ""
        page_match = _PAGE_REF_RE.search(rest)
        references.append(
            CitationReference(
                citation_id=int(match.group("id")),
                standard_no=match.group("standard").strip(),
                page=int(page_match.group(1)) if page_match else None,
                text=match.group(0).strip(),
            )
        )
    return references


def check_citation_references(
    answer: str,
    cited_chunks: Iterable[Any],
) -> CheckResult:
    """Verify that each [n] citation names the standard/page of its chunk."""
    chunks = list(cited_chunks)
    references = extract_citation_references(answer)
    reasons: list[str] = []
    for reference in references:
        index = reference.citation_id - 1
        if index < 0 or index >= len(chunks):
            reasons.append(
                f"citation [{reference.citation_id}] does not resolve to a cited chunk"
            )
            continue
        chunk = chunks[index]
        metadata = dict(chunk.get("metadata") or {}) if isinstance(chunk, dict) else {}
        actual_standard = str(metadata.get("standard_no") or "")
        if actual_standard and _fold(actual_standard) != _fold(reference.standard_no):
            reasons.append(
                f"citation [{reference.citation_id}] names {reference.standard_no} "
                f"but chunk standard is {actual_standard}"
            )
        if reference.page is not None:
            actual_page = metadata.get("page_start", metadata.get("page"))
            if actual_page is not None and str(actual_page) != str(reference.page):
                reasons.append(
                    f"citation [{reference.citation_id}] names page {reference.page} "
                    f"but chunk page is {actual_page}"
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


def validate_answer(
    answer: str,
    evidence: Sequence[Any],
    *,
    attempt: int = 0,
) -> dict[str, Any]:
    """Run the answer-contract citation check used by the generate node.

    Kept in this pure module so the CLI evaluation scripts exercise exactly
    the same validation path as the CRAG graph.
    """
    evidence_list = list(evidence)
    claims = extract_claims(answer)
    cited_ids = extract_citations(answer)
    cited_chunks = [
        evidence_list[index - 1]
        for index in cited_ids
        if 1 <= index <= len(evidence_list)
    ]
    result = check(claims, cited_chunks)
    # [n] is an evidence index, not the n-th distinct cited chunk: pass the
    # full numbered evidence list so out-of-order or sparse citations resolve
    # to the right chunk.
    reference_result = check_citation_references(answer, evidence_list)
    if not reference_result.passed:
        result.passed = False
        result.reasons.extend(reference_result.reasons)
    missing_sections = [
        section
        for section in ANSWER_SECTIONS
        if f"【{section}】" not in answer
    ]
    if missing_sections:
        result.passed = False
        result.reasons.append(
            "missing answer-contract sections: " + ", ".join(missing_sections)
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
    }


__all__ = [
    "ANSWER_SECTIONS",
    "CheckResult",
    "Claim",
    "CitationReference",
    "check",
    "check_citation_references",
    "decide",
    "extract_citations",
    "extract_citation_references",
    "extract_claims",
    "has_clause_or_table_evidence",
    "validate_answer",
]
