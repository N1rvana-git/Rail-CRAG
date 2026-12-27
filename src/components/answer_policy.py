"""Shared trusted-answer policy for the graph and the direct answer chain.

Route A is deliberately small: retrieval evaluation does not trigger hidden
refinement or web-search work.  Only the ``correct`` evaluation label may use
numbered official evidence; ``ambiguous``/``incorrect``/empty evidence produce
the deterministic code refusal.  Both the LangGraph generate node and
``scripts.run_answers.answer_question`` call :func:`generate_trusted_answer`
so validation, retry and refusal cannot drift apart.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from ..rag.query_understanding import metadata_intent
from .citation_check import validate_answer


@dataclass(frozen=True)
class TrustedAnswerOutcome:
    """Result of one shared generation/validation/refusal attempt."""

    answer: str
    validation: dict[str, Any]
    attempts: int
    refused: bool
    evidence: list[dict[str, Any]]
    reason: str


def order_official_evidence(
    question: str,
    evidence: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Put the evidence type named by the question first (stable ordering).

    Nonempty chunk content is required.  Returned items are shallow copies;
    their order is the official answer numbering used in prompt and API.
    """
    ranked = [
        dict(item)
        for item in evidence
        if str(item.get("content") or "").strip()
    ]
    if len(ranked) <= 1:
        return ranked
    question = question or ""
    table_match = re.search(
        r"表\s*([A-Z]?\d+(?:\.\d+)*)", question, re.IGNORECASE
    )
    clause_match = re.search(
        r"(?:第\s*)?(\d+(?:\.\d+){1,3})\s*条", question
    )
    metadata_question = metadata_intent(question)

    def priority(item: dict[str, Any]) -> int:
        metadata = dict(item.get("metadata") or {})
        score = 10
        if table_match:
            wanted = table_match.group(1).lower()
            table_no = str(metadata.get("table_no") or "").lower()
            if table_no.replace("表", "") == wanted:
                score = 0
        if clause_match:
            wanted_clause = clause_match.group(1)
            clause = str(metadata.get("clause") or "")
            if clause == wanted_clause or clause.startswith(wanted_clause + "."):
                score = min(score, 1)
        if metadata_question and str(metadata.get("chunk_type") or "") == "cover":
            score = 0
        return score

    return sorted(ranked, key=priority)


def select_official_evidence(
    question: str,
    documents: Sequence[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Bound retrieval to top-k, drop blank content, then order for answer."""
    return order_official_evidence(question, list(documents)[: max(1, int(limit))])


def _compact(value: Any) -> str:
    return "".join(str(value or "").split()).lower()


def official_source_payloads(
    evidence: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Describe official evidence in ``[1]..[N]`` order for API/UI display."""
    sources: list[dict[str, Any]] = []
    for index, item in enumerate(evidence, start=1):
        metadata = dict(item.get("metadata") or {})
        page = metadata.get("page_start")
        if page in (None, ""):
            page = metadata.get("page")
        sources.append(
            {
                "index": index,
                "id": item.get("id"),
                "path": item.get("path"),
                "source": item.get("source"),
                "score": item.get("score"),
                "standard_no": str(metadata.get("standard_no") or ""),
                "clause": str(metadata.get("clause") or ""),
                "table_no": str(metadata.get("table_no") or ""),
                "page": page if page not in ("",) else None,
                "chunk_type": str(metadata.get("chunk_type") or ""),
            }
        )
    return sources


def _repeats_unknown_standard(
    answer: str, question: str, generator: Any
) -> bool:
    unknown = generator.unknown_question_standards(question)
    compact_answer = _compact(answer)
    return any(_compact(item) in compact_answer for item in unknown)


def _code_refusal(
    question: str,
    *,
    generator: Any,
    evidence: Sequence[dict[str, Any]],
    attempts: int,
    reason: str,
) -> TrustedAnswerOutcome:
    items = [dict(item) for item in evidence]
    answer = generator.refusal(question, items)
    validation = validate_answer(
        answer,
        items,
        attempt=max(0, min(attempts, 2) - 1),
        code_generated_refusal=True,
    )
    if not validation["passed"]:
        raise RuntimeError(
            "the code-generated refusal template failed its own shape check: "
            + "; ".join(validation.get("reasons") or [])
        )
    return TrustedAnswerOutcome(
        answer=answer,
        validation=validation,
        attempts=attempts,
        refused=True,
        evidence=items,
        reason=reason,
    )


def refuse_without_generation(
    question: str,
    *,
    generator: Any,
    evidence: Optional[Sequence[dict[str, Any]]] = None,
    reason: str = "insufficient_retrieval",
) -> TrustedAnswerOutcome:
    """Return the deterministic refusal without calling any generation service."""
    return _code_refusal(
        question,
        generator=generator,
        evidence=[dict(item) for item in (evidence or [])],
        attempts=0,
        reason=reason,
    )


def generate_trusted_answer(
    question: str,
    *,
    generator: Any,
    evidence: Sequence[dict[str, Any]],
) -> TrustedAnswerOutcome:
    """Generate, validate, retry at most once, then refuse through trusted code.

    There is no raw ``context`` parameter: only numbered official evidence is
    admitted.  An unknown standard number from the question repeated by the
    model forces the deterministic refusal on both graph and ``/ask`` chains.
    """
    items = [
        dict(item)
        for item in evidence
        if str(item.get("content") or "").strip()
    ]
    if not items:
        return _code_refusal(
            question,
            generator=generator,
            evidence=[],
            attempts=0,
            reason="no_official_evidence",
        )

    answer = generator.generate(question, "", evidence=items)
    attempts = 1
    validation = validate_answer(answer, items, attempt=0)
    refusal_reason = "citation_gate_refused"
    if validation["decision"] == "retry":
        answer = generator.generate(
            question, "", evidence=items, retry=True
        )
        attempts = 2
        validation = validate_answer(answer, items, attempt=1)

    if validation["passed"] and validation["decision"] == "accept":
        if _repeats_unknown_standard(answer, question, generator):
            refusal_reason = "unknown_question_standard"
        else:
            return TrustedAnswerOutcome(
                answer=answer,
                validation=validation,
                attempts=attempts,
                refused=False,
                evidence=items,
                reason="official_evidence_validated",
            )

    return _code_refusal(
        question,
        generator=generator,
        evidence=items,
        attempts=attempts,
        reason=refusal_reason,
    )


__all__ = [
    "TrustedAnswerOutcome",
    "generate_trusted_answer",
    "official_source_payloads",
    "order_official_evidence",
    "refuse_without_generation",
    "select_official_evidence",
]
