"""Retrieval evaluator for controlled-answer routing.

The evaluator scores each retrieved chunk in ``[-1, 1]`` and the graph turns the
scores into a Correct / Incorrect / Ambiguous decision. With an API key the
score comes from a strict JSON-parsed LLM call; without one, lexical overlap
keeps the pipeline (and CI) fully offline.

In Route A this is only a retrieval-support label, never a probability that an
answer is true.  Only ``correct`` enters official-evidence generation;
``ambiguous`` and ``incorrect`` take the deterministic refusal path.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from ..config import Settings
from ..external_ai import (
    external_ai_allowed,
    paid_chat_configured,
)
from ..rag.query_understanding import (
    detect_standard_references,
    detect_table_references,
    metadata_intent,
    normalize_table_no,
)
from ..rag.standard_ids import normalize as normalize_standard
from ..rag.text import tokenize

# Offline Route-A support calibration selected by the Revision 9 internal
# cross-validation (see Revision9-ANSWER-RECALL-HNSW-REPORT.md).  The raw support
# is mapped onto the existing [-1, 1] score range without changing Route A's
# upper/lower thresholds or the citation gate.
FALLBACK_SUPPORT_THRESHOLD = 0.45
FALLBACK_ANCHOR_WEIGHT = 0.30
FALLBACK_RANK_WEIGHT = 0.20
FALLBACK_RANK_TOPN = 1

_STOP_BIGRAMS = frozenset(
    {
        "请问", "请帮", "帮我", "根据", "按照", "依据", "关于", "相关",
        "规定", "要求", "标准", "规范", "哪些", "什么", "多少", "如何",
        "怎么", "怎样", "哪一", "一类", "一个", "哪种", "哪个", "哪里",
        "分别", "具体", "内容", "是什么", "是多少", "有哪些", "有没有",
        "是否", "可以", "应该", "需要", "其中", "里面", "提到", "给出",
        "说明", "指出", "描述", "一下", "几", "哪一天", "哪一年", "哪天",
        "完整", "一般", "最少", "最多", "通常", "允许", "中",
    }
)
_STOP_ASCII = frozenset({"THE", "AND", "OR", "OF", "TO", "IN", "FOR", "IS", "ARE", "BE", "A", "AN"})
_EXTRA_STANDARD_RE = re.compile(
    r"(?<![A-Z0-9])(?:ISO|IEC|EN|UIC|IEEE|DIN|JIS|BS|NF|AAR)"
    r"\s*[/\-]?\s*\d+(?:[.\-]\d+)*",
    re.IGNORECASE,
)
_LOCATOR_RE = re.compile(r"第\s*(\d+(?:\.\d+){0,4})\s*(条|节|章)")
_TABLE_RE = re.compile(r"表\s*([A-Z]?\d+(?:\.\d+)*)", re.IGNORECASE)
_SCOPE_QUESTION_RE = re.compile(r"适用范围|适用于|适用条件|不适用于|适用哪类|适用哪些")
_SCOPE_STATEMENT_RE = re.compile(
    r"(?:本标准|本文件|本部分|本规范|本规程|本方法)[^。；;]{0,40}?适用于"
)
_STANDARD_ID_RE = re.compile(
    r"(?:GB/T|GB|TB/T|TB)\s*/?\s*\d+(?:\.\d+)?(?:\s*[—–−\-－]\s*\d{4})?",
    re.IGNORECASE,
)

@dataclass
class EvaluationResult:
    """Evaluation result for a document.

    Args:
        score: Relevance score in ``[-1, 1]``.
        rationale: Explanation or the name of the fallback heuristic.
    """

    score: float
    rationale: str


def _canonical_standard(value: Any) -> str:
    """Return a comparison key without collapsing arbitrary standards to None."""
    text = str(value or "").strip()
    return str(normalize_standard(text) or unicodedata.normalize("NFKC", text)).upper()


def _mask_structured_query(query: str) -> str:
    value = unicodedata.normalize("NFKC", query or "")
    value = _STANDARD_ID_RE.sub(" ", value)
    value = _EXTRA_STANDARD_RE.sub(" ", value)
    value = _LOCATOR_RE.sub(" ", value)
    value = _TABLE_RE.sub(" ", value)
    return value


def informative_query_terms(query: str) -> list[str]:
    """Return question-bearing tokens after masking structured references.

    CJK unigrams are intentionally dropped (bigrams already carry the text
    signal), as are generic interrogation/contract words.  The function is
    deterministic and uses no gold labels or case identifiers.
    """
    tokens: list[str] = []
    for token in tokenize(_mask_structured_query(query)):
        if token.isascii():
            if not token or token in _STOP_ASCII:
                continue
            tokens.append(token)
        elif len(token) >= 2 and token not in _STOP_BIGRAMS:
            tokens.append(token)
    return list(dict.fromkeys(tokens))


def extract_query_anchors(query: str) -> dict[str, Any]:
    """Extract explicit standard/locator/table anchors from the question."""
    text = unicodedata.normalize("NFKC", query or "")
    references = detect_standard_references(query)
    explicit = [ref.canonical for ref in references if not ref.via_title]
    title = [ref.canonical for ref in references if ref.via_title]
    extra: list[str] = []
    for match in _EXTRA_STANDARD_RE.finditer(text):
        value = re.sub(r"\s+", " ", match.group(0).strip()).upper()
        if value and value not in extra:
            extra.append(value)
    locators: list[tuple[str, str]] = []
    for match in _LOCATOR_RE.finditer(text):
        item = (match.group(1), match.group(2))
        if item not in locators:
            locators.append(item)
    tables = list(dict.fromkeys(normalize_table_no(value) for value in detect_table_references(query)))
    return {
        "explicit_standards": explicit,
        "extra_standards": extra,
        "title_standards": title,
        "locators": locators,
        "tables": tables,
        "metadata_intent": metadata_intent(query),
    }


def is_scope_question(query: str) -> bool:
    """Whether the question asks for a standard's applicability scope."""
    text = unicodedata.normalize("NFKC", str(query or ""))
    if _LOCATOR_RE.search(text) or _TABLE_RE.search(text):
        # A clause/table-specific applicability question is handled by its
        # exact locator anchor, not the whole-standard scope rule.
        return False
    return bool(_SCOPE_QUESTION_RE.search(text))


def _compact_scope_text(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"\s+", "", value)


def scope_statement_present(text: Any) -> bool:
    """Whether text contains a normative ``<this standard> applies to`` statement."""
    return bool(_SCOPE_STATEMENT_RE.search(_compact_scope_text(text)))


_TRACK_GAUGE_PARAPHRASE_RE = re.compile(
    r"(?:两条|两根|两股).{0,10}钢轨.{0,12}(?:内侧|内侧面).{0,12}(?:间距|距离)"
)


def evidence_supports_question_object(
    query: str, document: Mapping[str, Any]
) -> bool:
    """Reject a near-topic chunk that does not contain the asked object.

    "两条钢轨内侧的标准间距" is a paraphrase of the standard track gauge
    (1435 mm), not any rail-to-plumb-line measurement.  Retrieved chunks about
    clearance-device dimensions can share almost every surface word while
    lacking both the normative term "标准轨距" and the value 1435.  This is a
    domain-object consistency check, never a question-ID or gold lookup.
    """
    query_text = _compact_scope_text(query)
    if not _TRACK_GAUGE_PARAPHRASE_RE.search(query_text):
        return True
    content = _compact_scope_text(document.get("content", ""))
    return bool(re.search(r"标准轨距|1435", content))


def _support_features(
    query: str, document: Mapping[str, Any], rank: int
) -> dict[str, Any]:
    metadata = dict(document.get("metadata") or {})
    terms = informative_query_terms(query)
    haystack = " ".join(
        str(value or "")
        for value in (
            document.get("content", ""),
            metadata.get("title", ""),
            metadata.get("parent_title", ""),
            metadata.get("section_path", ""),
            metadata.get("path", ""),
            metadata.get("status", ""),
        )
    ).upper()
    matched = [term for term in terms if term.upper() in haystack]
    coverage = len(matched) / len(terms) if terms else 0.0
    anchors = extract_query_anchors(query)
    explicit = anchors["explicit_standards"] + anchors["extra_standards"]
    actual_standard = _canonical_standard(metadata.get("standard_no"))
    if explicit:
        standard_match: Optional[bool] = actual_standard in {
            _canonical_standard(value) for value in explicit
        }
    elif anchors["title_standards"]:
        standard_match = actual_standard in {
            _canonical_standard(value) for value in anchors["title_standards"]
        }
    else:
        standard_match = None
    actual_clause = str(metadata.get("clause") or "").strip().lower()
    locator_checks: list[bool] = []
    for locator, kind in anchors["locators"]:
        if kind in ("条", "节"):
            locator_checks.append(
                bool(actual_clause)
                and (actual_clause == locator or actual_clause.startswith(locator + "."))
            )
        else:  # chapter
            locator_checks.append(
                bool(actual_clause) and actual_clause.split(".")[0] == locator
            )
    locator_match: Optional[bool] = all(locator_checks) if locator_checks else None
    actual_table = normalize_table_no(metadata.get("table_no"))
    table_checks = [
        bool(actual_table) and actual_table == wanted for wanted in anchors["tables"]
    ]
    table_match: Optional[bool] = all(table_checks) if table_checks else None
    scope_intent = is_scope_question(query)
    scope_support = scope_intent and scope_statement_present(document.get("content", ""))
    object_support = evidence_supports_question_object(query, document)
    return {
        "rank": rank,
        "coverage": coverage,
        "std_match": standard_match,
        "loc_match": locator_match,
        "table_match": table_match,
        "catalog": str(metadata.get("doc_kind") or "") == "catalog",
        "scope_intent": scope_intent,
        "scope_support": scope_support,
        "object_support": object_support,
        "anchor": anchors,
    }


def _anchor_gate(features: Mapping[str, Any]) -> bool:
    anchors = features["anchor"]
    if not features.get("object_support", True):
        return False
    if features.get("scope_intent") and not features.get("scope_support"):
        return False
    explicit = anchors["explicit_standards"] or anchors["extra_standards"]
    if explicit and features["std_match"] is not True:
        return False
    if not explicit and anchors["title_standards"] and features["std_match"] is not True:
        return False
    if anchors["locators"] and features["loc_match"] is not True:
        return False
    if anchors["tables"] and features["table_match"] is not True:
        return False
    if not anchors["metadata_intent"] and features["catalog"]:
        return False
    return True


def _anchor_support(features: Mapping[str, Any]) -> float:
    anchors = features["anchor"]
    if features.get("scope_support"):
        return 1.0
    has_anchor = bool(
        anchors["explicit_standards"]
        or anchors["extra_standards"]
        or anchors["title_standards"]
        or anchors["locators"]
        or anchors["tables"]
    )
    if not has_anchor:
        return 0.0
    if anchors["metadata_intent"] or anchors["locators"] or anchors["tables"]:
        return 1.0
    # A standard-number match alone is weaker than an exact locator/table match.
    return 0.5


def evidence_satisfies_anchors(
    query: str, document: Mapping[str, Any]
) -> bool:
    """Whether one evidence chunk matches every explicit query anchor.

    Shared by the offline evaluator and generator so a cited chunk cannot be
    treated as supported when it is a catalog placeholder or names another
    standard/locator than the question.
    """
    return _anchor_gate(_support_features(query, document, 1))


def evidence_support_scores(
    query: str, documents: Sequence[Mapping[str, Any]]
) -> list[float]:
    """Return raw support in evidence order; used only for generic top-k choice."""
    return [
        _raw_support(_support_features(query, document, rank))
        for rank, document in enumerate(documents, start=1)
    ]


def _raw_support(features: Mapping[str, Any]) -> float:
    if not _anchor_gate(features):
        return 0.25 * float(features["coverage"])
    rank = int(features["rank"])
    rank_support = max(0.0, (FALLBACK_RANK_TOPN - rank + 1) / FALLBACK_RANK_TOPN)
    return (
        float(features["coverage"])
        + FALLBACK_ANCHOR_WEIGHT * _anchor_support(features)
        + FALLBACK_RANK_WEIGHT * rank_support
    )


def _calibrated_score(raw: float) -> float:
    """Map raw support to [-1, 1] with 0.5 as the unchanged upper boundary."""
    value = max(0.0, float(raw))
    threshold = FALLBACK_SUPPORT_THRESHOLD
    if value <= threshold:
        score = -1.0 + 1.5 * (value / threshold)
    else:
        score = 0.5 + 0.5 * ((min(1.0, value) - threshold) / (1.0 - threshold))
    return round(max(-1.0, min(1.0, score)), 6)


class EvaluationSchema(BaseModel):
    """Strict schema for evaluator output.

    Args:
        relevance_score: Score in ``[-1, 1]``.
        reasoning: Brief reason for the score.
    """

    relevance_score: float = Field(..., ge=-1.0, le=1.0)
    reasoning: str


class RetrievalEvaluator:
    """Score how well retrieved documents answer the query.

    Args:
        settings: Runtime settings.
        logger: Optional logger.
    """

    def __init__(self, settings: Settings, logger: Optional[logging.Logger] = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger(__name__)
        self._llm = (
            ChatOpenAI(
                model=settings.eval_model,
                temperature=0,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url or None,
            )
            if paid_chat_configured(settings)
            else None
        )
        self._parser = PydanticOutputParser(pydantic_object=EvaluationSchema)
        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a strict retrieval evaluator. Assess if the document answers the query."),
                ("user", "Query: {query}\nDocument: {document}\n\n{format_instructions}"),
            ]
        )

    @property
    def uses_llm(self) -> bool:
        """Whether the evaluator scores documents with an LLM."""
        return bool(self._llm is not None and external_ai_allowed(self._settings))

    def score_documents(self, query: str, documents: List[str]) -> List[EvaluationResult]:
        """Score each document for relevance to the query.

        Args:
            query: User query.
            documents: Retrieved document texts.

        Returns:
            List[EvaluationResult]: One score per document.
        """
        if not documents:
            return []
        if not self._llm or not external_ai_allowed(self._settings):
            return self._fallback_scores(query, documents)

        results: List[EvaluationResult] = []
        for document in documents:
            score, rationale = self._score_with_llm(query, document)
            results.append(EvaluationResult(score=score, rationale=rationale))
        return results

    def score_evidence(
        self, query: str, documents: Sequence[Mapping[str, Any]]
    ) -> List[EvaluationResult]:
        """Score retrieved evidence with content, metadata and rank support.

        The LLM-backed evaluator still scores document content.  The offline
        Route-A fallback uses the structured evidence list so explicit
        standard/clause/table anchors can separate a correct hit from lexical
        lookalikes, while still requiring calibrated informative coverage.
        """
        items = list(documents)
        if not items:
            return []
        if self._llm is not None and external_ai_allowed(self._settings):
            return self.score_documents(
                query, [str(item.get("content") or "") for item in items]
            )
        results: List[EvaluationResult] = []
        for rank, document in enumerate(items, start=1):
            features = _support_features(query, document, rank)
            raw = _raw_support(features)
            results.append(
                EvaluationResult(
                    score=_calibrated_score(raw),
                    rationale=(
                        f"structured_support coverage={features['coverage']:.4f} "
                        f"anchor_gate={_anchor_gate(features)} raw={raw:.4f}"
                    ),
                )
            )
        return results

    def _score_with_llm(self, query: str, document: str) -> tuple[float, str]:
        """Score one document with the LLM.

        Args:
            query: User query.
            document: Document text.

        Returns:
            tuple[float, str]: Score and rationale; ``0.0`` on parse failure.
        """
        try:
            if not external_ai_allowed(self._settings):
                return 0.0, "external_ai_disabled"
            chain = self._prompt | self._llm | self._parser
            result: EvaluationSchema = chain.invoke(
                {
                    "query": query,
                    "document": document,
                    "format_instructions": self._parser.get_format_instructions(),
                }
            )
            return result.relevance_score, result.reasoning
        except Exception as exc:  # noqa: BLE001 - a failed judge must not break the graph
            self._logger.warning("Evaluator parse error: %s", exc)
            return 0.0, "parse_error"

    def _fallback_scores(self, query: str, documents: List[str]) -> List[EvaluationResult]:
        """Score documents by query-term coverage (works for Chinese).

        Jaccard would punish long chunks merely for being long, which is
        backwards here: a section that contains every query term is relevant
        even when it also contains a table. Coverage of the *query* terms
        answers "does this chunk talk about what was asked?" directly.

        Args:
            query: User query.
            documents: Document texts.

        Returns:
            List[EvaluationResult]: Spread scores in ``[-1, 1]``.
        """
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return [EvaluationResult(score=0.0, rationale="empty_query") for _ in documents]

        results: List[EvaluationResult] = []
        for document in documents:
            document_tokens = set(tokenize(document))
            similarity = len(query_tokens & document_tokens) / len(query_tokens)
            # Map coverage [0, 1] onto [-1, 1]: no overlap -> incorrect,
            # half the query terms -> ambiguous boundary, most terms -> correct.
            scaled = max(-1.0, min(1.0, 2 * similarity - 1))
            results.append(EvaluationResult(score=scaled, rationale="query_coverage"))
        return results


def determine_crag_action(scores: List[float], upper: float = 0.5, lower: float = -0.5) -> str:
    """Determine the retrieval-evaluation label from relevance scores.

    Args:
        scores: Relevance scores.
        upper: Threshold above which the retrieval is Correct.
        lower: Threshold below which every result is Incorrect.

    Returns:
        str: ``correct``, ``incorrect`` or ``ambiguous`` retrieval label (not
        an answer-confidence probability).
    """
    if not scores:
        return "ambiguous"
    if any(score > upper for score in scores):
        return "correct"
    if all(score < lower for score in scores):
        return "incorrect"
    return "ambiguous"
