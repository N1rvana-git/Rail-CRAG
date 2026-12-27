"""Retrieval evaluation: turn "did the RAG change help?" into numbers.

The project follows the CRAG paper, so the retrieval layer needs the same kind
of evidence as the generation layer. Metrics are the standard IR trio computed
per query with binary relevance (a hit is a result containing one of the
case's expected keywords):

* ``hit_rate@k``: share of queries with at least one hit in the top k;
* ``MRR``: mean reciprocal rank of the first hit;
* ``nDCG@k``: ranking quality, ``DCG = 1/log2(rank+1)`` for the first hit;
* ``latency_ms``: mean retrieval latency, including reranking.

Cases live in ``tests/data/retrieval_eval.json`` so the same suite runs in CI
and in the ablation CLI.
"""
from __future__ import annotations

import json
import math
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .standard_ids import normalize as normalize_standard

DEFAULT_CASES_PATH = Path(__file__).resolve().parents[2] / "tests" / "data" / "retrieval_eval.json"


@dataclass
class EvalReport:
    """Aggregated metrics for one retrieval configuration.

    Args:
        name: Configuration label.
        queries: Number of evaluated queries.
        top_k: Cut-off rank.
        hit_rate: ``hit_rate@k``.
        mrr: Mean reciprocal rank.
        ndcg: Mean nDCG@k.
        latency_ms: Mean latency.
        failures: Query ids with no hit.
    """

    name: str
    queries: int
    top_k: int
    hit_rate: float
    mrr: float
    ndcg: float
    latency_ms: float
    failures: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary.

        Returns:
            dict[str, Any]: Rounded metrics.
        """
        return {
            "name": self.name,
            "queries": self.queries,
            "top_k": self.top_k,
            "hit_rate": round(self.hit_rate, 4),
            "mrr": round(self.mrr, 4),
            "ndcg": round(self.ndcg, 4),
            "latency_ms": round(self.latency_ms, 1),
            "failures": list(self.failures),
        }


def load_eval_cases(path: Optional[Path] = None) -> list[dict[str, Any]]:
    """Load and validate retrieval evaluation cases.

    Args:
        path: Optional cases file.

    Returns:
        list[dict[str, Any]]: Evaluation cases.

    Raises:
        ValueError: If the file is not a list or a case is incomplete.
    """
    cases_path = path or DEFAULT_CASES_PATH
    raw = cases_path.read_text(encoding="utf-8")
    if cases_path.suffix.lower() == ".jsonl":
        cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        cases = json.loads(raw)
    if not isinstance(cases, list):
        raise ValueError(f"{cases_path} must contain a JSON array")
    for case in cases:
        query = case.get("query") or case.get("question")
        answerable = case.get("answerable", True)
        if not case.get("id") or not query:
            raise ValueError(f"{cases_path} has an incomplete case: {case!r}")
        if answerable and not case.get("expected_keywords"):
            raise ValueError(f"{cases_path} has an answerable case without keywords: {case!r}")
        if not answerable and case.get("expected_keywords") is None:
            case["expected_keywords"] = []
        case["query"] = query
        case["answerable"] = bool(answerable)
    return cases


def _fold(text: Any) -> str:
    """Normalise text for the Revision-2 strict hit rule.

    Whitespace is removed (OCR varies between ``ICS 45.080`` and
    ``ICS45.040``), full-width characters are folded to half-width and Latin
    letters are lower-cased.  Dashes are not changed because ``—`` is a
    meaningful edition separator in standard numbers; the standard-number
    comparison goes through :func:`standard_ids.normalize` instead.
    """
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = (
        value.replace("～", "~")
        .replace("（", "(")
        .replace("）", ")")
        .replace("：", ":")
    )
    return "".join(value.split()).lower()


def _is_hit(
    item: dict[str, Any],
    keywords: Sequence[str],
    *,
    expected_standard: Optional[str] = None,
    expected_clause: Optional[str] = None,
    category: Optional[str] = None,
    strict: bool = True,
) -> bool:
    """Whether a retrieval result satisfies the expected evidence.

    The legacy rule (``strict=False``) is the Revision-1 implementation: any
    expected keyword anywhere in ``path + content``.  It is kept for
    before/after comparisons only.

    The strict rule (default):

    * full-width/half-width, case and whitespace are normalised before any
      comparison;
    * when ``expected_standard`` is given, ``metadata.standard_no`` must
      normalise to the same identifier;
    * ``standard_lookup`` may match keywords in ``path`` or ``content``;
      other categories match only ``content``, or a chunk whose
      ``metadata.clause`` starts with ``expected_clause``.
    """
    if not strict:
        haystack = f"{item.get('path') or ''}\n{item.get('content') or ''}".lower()
        return any(str(keyword).lower() in haystack for keyword in keywords)

    metadata = dict(item.get("metadata") or {})
    if expected_standard:
        expected_no = normalize_standard(str(expected_standard))
        actual_no = normalize_standard(str(metadata.get("standard_no") or ""))
        if not expected_no or actual_no != expected_no:
            return False

    folded_keywords = [_fold(keyword) for keyword in keywords if _fold(keyword)]
    content = _fold(item.get("content") or "")
    path = _fold(item.get("path") or "")
    searchable = f"{path}\n{content}" if category == "standard_lookup" else content
    if any(keyword in searchable for keyword in folded_keywords):
        return True

    if not expected_clause:
        return False
    clause = _fold(metadata.get("clause") or "")
    expected = _fold(expected_clause)
    return bool(
        clause
        and expected
        and (clause == expected or clause.startswith(expected + "."))
    )


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Return a nearest-rank percentile for latency reporting."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * percentile / 100.0) - 1))
    return ordered[index]


def evaluate(
    retriever: Any,
    cases: Iterable[dict[str, Any]],
    *,
    name: str = "hybrid",
    top_k: int = 5,
    mode: str = "hybrid",
    rerank: Optional[bool] = None,
    strict: bool = True,
) -> EvalReport:
    """Evaluate one retrieval configuration.

    Args:
        retriever: Object exposing ``retrieve(query, top_k=..., mode=..., rerank=...)``.
        cases: Evaluation cases.
        name: Configuration label.
        top_k: Cut-off rank.
        mode: Retrieval mode.
        rerank: Rerank override.
        strict: Whether to use the Revision-2 strict hit rule.

    Returns:
        EvalReport: Aggregated metrics.
    """
    case_list = list(cases)
    hits = 0
    reciprocal_rank_sum = 0.0
    ndcg_sum = 0.0
    elapsed_total = 0.0
    failures: list[str] = []

    for case in case_list:
        started = time.perf_counter()
        results = retriever.retrieve(
            case["query"],
            top_k=top_k,
            mode=mode,
            rerank=rerank,
        )
        elapsed_total += (time.perf_counter() - started) * 1000

        first_hit_rank = next(
            (
                rank
                for rank, item in enumerate(results, start=1)
                if _is_hit(
                    item,
                    case["expected_keywords"],
                    expected_standard=case.get("expected_standard"),
                    expected_clause=case.get("expected_clause"),
                    category=case.get("category"),
                    strict=strict,
                )
            ),
            None,
        )
        if first_hit_rank is None:
            failures.append(str(case["id"]))
            continue

        hits += 1
        reciprocal_rank_sum += 1.0 / first_hit_rank
        ndcg_sum += 1.0 / math.log2(first_hit_rank + 1)

    total = max(1, len(case_list))
    return EvalReport(
        name=name,
        queries=len(case_list),
        top_k=top_k,
        hit_rate=hits / total,
        mrr=reciprocal_rank_sum / total,
        ndcg=ndcg_sum / total,
        latency_ms=elapsed_total / total,
        failures=failures,
    )


def compare_modes(
    retriever: Any,
    cases: Optional[Sequence[dict[str, Any]]] = None,
    *,
    top_k: int = 5,
    strict: bool = True,
) -> list[EvalReport]:
    """Run the four standard ablation configurations.

    Args:
        retriever: Hybrid retriever.
        cases: Optional cases (defaults to the bundled suite).
        top_k: Cut-off rank.
        strict: Whether to use the Revision-2 strict hit rule.

    Returns:
        list[EvalReport]: BM25, vector, hybrid and hybrid+rerank reports.
    """
    case_list = list(cases) if cases is not None else load_eval_cases()
    return [
        evaluate(
            retriever, case_list, name="BM25", top_k=top_k, mode="bm25", rerank=False, strict=strict
        ),
        evaluate(
            retriever,
            case_list,
            name="Vector",
            top_k=top_k,
            mode="vector",
            rerank=False,
            strict=strict,
        ),
        evaluate(
            retriever,
            case_list,
            name="Hybrid (RRF)",
            top_k=top_k,
            mode="hybrid",
            rerank=False,
            strict=strict,
        ),
        evaluate(
            retriever,
            case_list,
            name="Hybrid + Rerank",
            top_k=top_k,
            mode="hybrid",
            rerank=True,
            strict=strict,
        ),
    ]


def evaluate_negatives(
    retriever: Any,
    cases: Iterable[dict[str, Any]],
    *,
    top_k: int = 5,
    mode: str = "hybrid",
    rerank: Optional[bool] = None,
) -> dict[str, Any]:
    """Measure whether unanswerable questions still surface A-tier evidence.

    Revision 1 has no abstention policy yet.  The literal pre-condition for a
    false answer is therefore: retrieval puts at least one tier-A chunk into
    the context that would be handed to generation.  This is an exposure
    metric, not an answer-correctness metric.

    Args:
        retriever: Object exposing ``retrieve``.
        cases: Evaluation cases; only ``answerable == False`` are used.
        top_k: Number of retrieved chunks.
        mode: Retrieval mode.
        rerank: Optional rerank override.

    Returns:
        dict: Counts and rates for A-tier exposure.
    """
    negatives = [case for case in cases if not case.get("answerable", True)]
    a_hits: list[str] = []
    top1_a_hits: list[str] = []
    evidence_hits: list[str] = []
    for case in negatives:
        results = retriever.retrieve(
            case["query"],
            top_k=top_k,
            mode=mode,
            rerank=rerank,
        )
        tiers = [
            str((item.get("metadata") or {}).get("tier") or "").upper() for item in results
        ]
        if "A" in tiers:
            a_hits.append(str(case["id"]))
        if tiers and tiers[0] == "A":
            top1_a_hits.append(str(case["id"]))
        if any(tier in {"A", "B", "C"} for tier in tiers):
            evidence_hits.append(str(case["id"]))
    total = max(1, len(negatives))
    return {
        "queries": len(negatives),
        "top_k": top_k,
        "a_tier_hit_rate": round(len(a_hits) / total, 4),
        "top1_a_tier_rate": round(len(top1_a_hits) / total, 4),
        "evidence_hit_rate": round(len(evidence_hits) / total, 4),
        "a_tier_hits": a_hits,
        "top1_a_tier_hits": top1_a_hits,
        "evidence_hits": evidence_hits,
    }


def evaluate_suite(
    retriever: Any,
    cases: Iterable[dict[str, Any]],
    *,
    name: str = "Hybrid + Rerank",
    mode: str = "hybrid",
    rerank: Optional[bool] = True,
    cutoffs: Sequence[int] = (1, 3, 5),
    max_k: Optional[int] = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate answerable cases at several cut-offs with one retrieval pass.

    This is the Revision-1 reporting counterpart to :func:`evaluate`: it produces
    HitRate@1/3/5, MRR, nDCG@5, per-category slices and negative exposure in
    one structure.

    Args:
        retriever: Object exposing ``retrieve``.
        cases: All cases (answerable and negative).
        name: Configuration label.
        mode: Retrieval mode.
        rerank: Rerank override.
        cutoffs: Cut-offs to report.
        max_k: Retrieve at least this many; defaults to the largest cutoff.
        strict: Whether to use the Revision-2 strict hit rule.

    Returns:
        dict: Report suitable for JSON and Markdown generation.
    """
    case_list = list(cases)
    cutoffs = tuple(sorted(set(int(cutoff) for cutoff in cutoffs)))
    retrieve_k = max(max_k or 0, max(cutoffs))
    answerable = [case for case in case_list if case.get("answerable", True)]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in answerable:
        grouped[str(case.get("category") or "uncategorized")].append(case)

    # Retrieve once per case and reuse the ranking for overall, per-category
    # and negative metrics.  Running the retriever once per category would
    # re-embed and re-rerank the same query several times and makes CPU
    # cross-encoder ablations needlessly slow.
    retrieved: dict[str, tuple[list[dict[str, Any]], float]] = {}
    for case in case_list:
        started = time.perf_counter()
        results = retriever.retrieve(
            case["query"],
            top_k=retrieve_k,
            mode=mode,
            rerank=rerank,
        )
        elapsed = (time.perf_counter() - started) * 1000
        retrieved[str(case["id"])] = (results, elapsed)

    def metric_block(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        first_ranks: dict[str, Optional[int]] = {}
        failure_details: list[dict[str, Any]] = []
        ranking_failure_details: list[dict[str, Any]] = []
        elapsed = 0.0
        latencies: list[float] = []
        latencies_by_case: dict[str, float] = {}
        for case in subset:
            results, case_elapsed = retrieved[str(case["id"])]
            elapsed += case_elapsed
            latencies.append(case_elapsed)
            latencies_by_case[str(case["id"])] = round(case_elapsed, 1)
            first_rank = next(
                (
                    rank
                    for rank, item in enumerate(results, start=1)
                    if _is_hit(
                        item,
                        case.get("expected_keywords") or [],
                        expected_standard=case.get("expected_standard"),
                        expected_clause=case.get("expected_clause"),
                        category=case.get("category"),
                        strict=strict,
                    )
                ),
                None,
            )
            first_ranks[str(case["id"])] = first_rank
            if first_rank is None:
                top = results[0] if results else None
                top_metadata = dict((top or {}).get("metadata") or {})
                failure_details.append(
                    {
                        "id": str(case["id"]),
                        "category": str(case.get("category") or "uncategorized"),
                        "question": str(case["query"]),
                        "expected_standard": case.get("expected_standard"),
                        "expected_clause": case.get("expected_clause"),
                        "expected_page": case.get("expected_page"),
                        "expected_answer": case.get("expected_answer"),
                        "top1_standard_no": top_metadata.get("standard_no"),
                        "top1_clause": top_metadata.get("clause"),
                        "top1_page": top_metadata.get("page_start"),
                        "top1_tier": top_metadata.get("tier"),
                        "top1_source": top_metadata.get("source"),
                    }
                )
            elif first_rank > 1:
                top = results[0] if results else None
                top_metadata = dict((top or {}).get("metadata") or {})
                ranking_failure_details.append(
                    {
                        "id": str(case["id"]),
                        "category": str(case.get("category") or "uncategorized"),
                        "question": str(case["query"]),
                        "first_hit_rank": first_rank,
                        "expected_standard": case.get("expected_standard"),
                        "expected_clause": case.get("expected_clause"),
                        "expected_page": case.get("expected_page"),
                        "expected_answer": case.get("expected_answer"),
                        "top1_standard_no": top_metadata.get("standard_no"),
                        "top1_clause": top_metadata.get("clause"),
                        "top1_page": top_metadata.get("page_start"),
                        "top1_tier": top_metadata.get("tier"),
                    }
                )
        total = max(1, len(subset))
        hit_rates = {
            str(cutoff): round(
                sum(
                    1
                    for rank in first_ranks.values()
                    if rank is not None and rank <= cutoff
                )
                / total,
                4,
            )
            for cutoff in cutoffs
        }
        mrr = sum(
            1.0 / rank for rank in first_ranks.values() if rank is not None
        ) / total
        ndcg_cut = max(cutoffs)
        ndcg = sum(
            (1.0 / math.log2(rank + 1))
            for rank in first_ranks.values()
            if rank is not None and rank <= ndcg_cut
        ) / total
        failures = [
            case_id
            for case_id, rank in first_ranks.items()
            if rank is None or rank > retrieve_k
        ]
        return {
            "queries": len(subset),
            "hit_rates": hit_rates,
            "mrr": round(mrr, 4),
            "ndcg_at_max": round(ndcg, 4),
            "ndcg_cutoff": ndcg_cut,
            "latency_ms": round(elapsed / total, 1),
            "latency_p50_ms": round(_percentile(latencies, 50), 1),
            "latency_p95_ms": round(_percentile(latencies, 95), 1),
            "first_ranks": dict(first_ranks),
            "latencies_ms": latencies_by_case,
            "failures": failures,
            "failure_details": failure_details,
            "ranking_failure_details": ranking_failure_details,
        }

    overall = metric_block(answerable)
    by_category = {
        category: metric_block(category_cases)
        for category, category_cases in sorted(grouped.items())
    }
    negatives = [case for case in case_list if not case.get("answerable", True)]
    a_hits: list[str] = []
    top1_a_hits: list[str] = []
    evidence_hits: list[str] = []
    for case in negatives:
        results, _elapsed = retrieved[str(case["id"])]
        tiers = [
            str((item.get("metadata") or {}).get("tier") or "").upper()
            for item in results
        ]
        if "A" in tiers:
            a_hits.append(str(case["id"]))
        if tiers and tiers[0] == "A":
            top1_a_hits.append(str(case["id"]))
        if any(tier in {"A", "B", "C"} for tier in tiers):
            evidence_hits.append(str(case["id"]))
    negative_total = max(1, len(negatives))
    negative = {
        "queries": len(negatives),
        "top_k": retrieve_k,
        "a_tier_hit_rate": round(len(a_hits) / negative_total, 4),
        "top1_a_tier_rate": round(len(top1_a_hits) / negative_total, 4),
        "evidence_hit_rate": round(len(evidence_hits) / negative_total, 4),
        "a_tier_hits": a_hits,
        "top1_a_tier_hits": top1_a_hits,
        "evidence_hits": evidence_hits,
    }
    return {
        "name": name,
        "mode": mode,
        "rerank": rerank,
        **overall,
        "by_category": by_category,
        "negative": negative,
    }
