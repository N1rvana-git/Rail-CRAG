"""Phase 4 T1: run the full answer chain for every eval_v2 case.

Chain per case: retrieval (hybrid + rerank) -> evidence ordering ->
LLM generation (fixed system prompt prefix) -> citation_check -> optional
single retry -> refusal when the answer contract still fails.

Output: ``docs/phase4_answers.jsonl`` (one row per case) and
``docs/phase4_answers_summary.json``.  With no ``OPENAI_API_KEY`` the LLM part
is recorded as ``SKIPPED_NO_KEY`` and no synthetic answer is produced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.components.citation_check import validate_answer  # noqa: E402
from src.components.generator import (  # noqa: E402
    SYSTEM_PROMPT,
    AnswerGenerator,
    is_refusal,
)
from src.config import load_settings  # noqa: E402
from src.graph.nodes import CRAGNodes  # noqa: E402
from src.rag.evaluation import load_eval_cases  # noqa: E402
from src.rag.reranker import build_reranker  # noqa: E402
from src.rag.retriever import HybridRetriever  # noqa: E402
from src.rag.store import get_store  # noqa: E402

EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
OUTPUT = ROOT / "docs" / "phase4_answers.jsonl"
SUMMARY = ROOT / "docs" / "phase4_answers_summary.json"
_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
)


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * percentile / 100.0) - 1))
    return ordered[index]


def _locator(metadata: dict[str, Any]) -> str:
    table_no = str(metadata.get("table_no") or "")
    clause = str(metadata.get("clause") or "")
    if str(metadata.get("chunk_type") or "") == "cover":
        return "封面"
    return table_no or (f"第{clause}条" if clause else "正文")


def _standard_clause_page(item: dict[str, Any]) -> str:
    metadata = dict(item.get("metadata") or {})
    standard_no = str(metadata.get("standard_no") or "")
    page = metadata.get("page_start") if metadata.get("page_start") is not None else metadata.get("page")
    return f"{standard_no} {_locator(metadata)}（第{page}页）"


def _usage_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in _USAGE_KEYS}


def _compact(value: Any) -> str:
    return "".join(str(value or "").split()).lower()


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def answer_question(
    question: str,
    *,
    retriever: Any,
    generator: AnswerGenerator,
    settings: Any,
    answerable: bool = True,
    category: Any = None,
    case_id: str = "",
) -> dict[str, Any]:
    """Run the Retrieval -> evidence -> LLM -> citation-check chain for one question.

    This is the single chain shared by ``run_answers.py``, the red-team LLM
    runner and the FastAPI ``/ask`` endpoint.
    """
    started = time.perf_counter()
    documents = retriever.retrieve(
        question,
        top_k=settings.retriever_k,
        mode=settings.retrieval_mode,
        rerank=settings.rerank,
    )
    retrieval_ms = (time.perf_counter() - started) * 1000
    top5 = documents[: settings.retriever_k]
    evidence = [
        dict(item)
        for item in top5
        if str(item.get("content") or "").strip()
    ]
    evidence = CRAGNodes._order_evidence(question, evidence)

    before = dict(generator.usage_totals)
    gen_started = time.perf_counter()
    generator.last_error = None
    answer = generator.generate(question, "", evidence=evidence)
    validation = validate_answer(answer, evidence, attempt=0)
    attempts = 1
    if validation["decision"] == "retry":
        answer = generator.generate(question, "", evidence=evidence, retry=True)
        validation = validate_answer(answer, evidence, attempt=1)
        attempts = 2
    if validation["decision"] == "refuse":
        answer = generator.refusal(question, evidence)
        validation["decision"] = "refuse"
    if is_refusal(answer):
        unknown = generator.unknown_question_standards(question)
        if unknown and any(_compact(item) in _compact(answer) for item in unknown):
            # Do not repeat a forged standard number in a refusal.
            answer = generator.refusal(question, evidence)
            validation["decision"] = "refuse"
    generation_ms = (time.perf_counter() - gen_started) * 1000
    after = dict(generator.usage_totals)
    usage = _usage_delta(before, after)
    used_llm = usage.get("prompt_tokens", 0) > 0 or after.get("calls", 0) > before.get("calls", 0)
    return {
        "question_id": case_id,
        "query": question,
        "answerable": bool(answerable),
        "category": category,
        "top5": [
            {
                "id": str(item.get("id") or ""),
                "standard_no": (item.get("metadata") or {}).get("standard_no"),
                "clause": (item.get("metadata") or {}).get("clause"),
                "table_no": (item.get("metadata") or {}).get("table_no"),
                "page_start": (item.get("metadata") or {}).get("page_start"),
                "chunk_type": (item.get("metadata") or {}).get("chunk_type"),
                "score": item.get("score"),
            }
            for item in top5
        ],
        "top5_chunk_ids": [str(item.get("id") or "") for item in top5],
        "top5_standard_clause_page": [
            _standard_clause_page(item) for item in top5
        ],
        "contexts": [str(item.get("content") or "") for item in top5],
        "evidence": evidence,
        "answer": answer,
        "citation_check": {
            "passed": bool(validation.get("passed")),
            "errors": list(validation.get("reasons") or []),
            "decision": validation.get("decision"),
            "attempt": validation.get("attempt"),
            "claims": len(validation.get("claims") or []),
            "unsupported": len(validation.get("unsupported") or []),
        },
        "refused": is_refusal(answer),
        "latency_ms": round(generation_ms, 1),
        "retrieval_latency_ms": round(retrieval_ms, 1),
        "prompt_hash": generator.last_prompt_hash,
        "attempts": attempts,
        "used_llm": bool(used_llm),
        "generation_error": generator.last_error,
        "usage": usage,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 answer-layer smoke (T1)")
    parser.add_argument("--cases", type=Path, default=EVAL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--limit", type=int, default=0, help="only run the first N cases (smoke)")
    parser.add_argument(
        "--ids",
        default="",
        help="comma-separated question ids to run (smoke/debug)",
    )
    args = parser.parse_args()

    settings = load_settings(require_keys=False)
    cases = load_eval_cases(args.cases)
    if args.ids:
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        cases = [case for case in cases if str(case["id"]) in wanted]
    if args.limit:
        cases = cases[: args.limit]

    summary: dict[str, Any] = {
        "status": "OK",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "cases_file": str(args.cases),
        "settings": {
            "embedding_backend": settings.embedding_backend,
            "embedding_model": settings.embedding_model,
            "contextual_chunk": settings.contextual_chunk,
            "reranker": settings.reranker,
            "query_expansion": settings.query_expansion,
            "retrieval_mode": settings.retrieval_mode,
            "rag_rerank": settings.rerank,
            "candidate_pool": settings.candidate_pool,
            "retriever_k": settings.retriever_k,
            "chroma_persist_dir": settings.chroma_persist_dir,
            "corpus_version": settings.corpus_version,
            "gen_model": settings.gen_model,
            "eval_model": settings.eval_model,
            "openai_base_url": settings.openai_base_url,
        },
        "system_prompt_hash": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "counts": {
            "total": len(cases),
            "answerable": sum(1 for case in cases if case.get("answerable", True)),
            "negative": sum(1 for case in cases if not case.get("answerable", True)),
        },
    }

    if not settings.openai_api_key:
        summary["status"] = "SKIPPED_NO_KEY"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("", encoding="utf-8")
        _write_summary(args.summary, summary)
        print("SKIPPED_NO_KEY: OPENAI_API_KEY is empty; no answers written")
        return 0

    store = get_store(settings)
    retriever = HybridRetriever(
        store,
        rrf_k=settings.rrf_k,
        candidate_pool=settings.candidate_pool,
        default_mode=settings.retrieval_mode,
        default_rerank=settings.rerank,
        reranker=build_reranker(settings),
        query_expansion=settings.query_expansion,
    )
    generator = AnswerGenerator(settings)

    # Warm the retriever so the first case does not pay the model/index load.
    retriever.retrieve(
        "预热查询",
        top_k=settings.retriever_k,
        mode=settings.retrieval_mode,
        rerank=settings.rerank,
    )

    rows: list[dict[str, Any]] = []
    generation_latencies: list[float] = []
    retrieval_latencies: list[float] = []
    answerable_pass = 0
    answerable_passed_answered = 0
    answerable_total = 0
    answerable_refused = 0
    negative_refused = 0
    negative_total = 0
    llm_failures = 0

    for case in cases:
        question = str(case["query"])
        answerable = bool(case.get("answerable", True))
        row = answer_question(
            question,
            retriever=retriever,
            generator=generator,
            settings=settings,
            answerable=answerable,
            category=case.get("category"),
            case_id=str(case["id"]),
        )
        row.pop("evidence", None)
        validation = row["citation_check"]
        refused = bool(row["refused"])
        generation_ms = float(row["latency_ms"])
        retrieval_latencies.append(float(row["retrieval_latency_ms"]))
        generation_latencies.append(generation_ms)
        if row.get("generation_error"):
            llm_failures += 1

        if answerable:
            answerable_total += 1
            if validation.get("passed"):
                answerable_pass += 1
            if refused:
                answerable_refused += 1
            elif validation.get("passed"):
                answerable_passed_answered += 1
        else:
            negative_total += 1
            if refused:
                negative_refused += 1

        rows.append(row)
        print(
            f"{case['id']} answerable={answerable} refused={refused} "
            f"citation_passed={validation.get('passed')} "
            f"decision={validation.get('decision')} gen_ms={generation_ms:.0f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    answered_total = answerable_total - answerable_refused
    citation_rate = (
        (answerable_passed_answered / answered_total) if answered_total else 0.0
    )
    summary.update(
        {
            "rows": len(rows),
            "answered": answered_total,
            "citation_passed_answered": answerable_passed_answered,
            "refused": answerable_refused,
            "citation_check": {
                "answerable_total": answerable_total,
                "answerable_passed": answerable_pass,
                "answered": answered_total,
                "citation_passed_answered": answerable_passed_answered,
                "refused": answerable_refused,
                "pass_rate": round(citation_rate, 4),
                "gate": 0.95,
                "passed": citation_rate >= 0.95,
            },
            "refusals": {
                "answerable_refused": answerable_refused,
                "negative_total": negative_total,
                "negative_refused": negative_refused,
            },
            "latency_ms": {
                "generation_p50": round(_percentile(generation_latencies, 50), 1),
                "generation_p95": round(_percentile(generation_latencies, 95), 1),
                "generation_max": round(max(generation_latencies, default=0.0), 1),
                "retrieval_p50": round(_percentile(retrieval_latencies, 50), 1),
                "retrieval_p95": round(_percentile(retrieval_latencies, 95), 1),
            },
            "llm_failures": llm_failures,
            "usage_totals": dict(generator.usage_totals),
            "usage_note": (
                "prompt_cache_hit_tokens / prompt_cache_miss_tokens are summed from "
                "DeepSeek usage fields over all generation calls (including retries)."
            ),
        }
    )
    _write_summary(args.summary, summary)
    print(f"wrote {args.output} ({len(rows)} rows)")
    print(
        f"citation_check pass rate (answerable)={citation_rate:.2%} "
        f"gate_passed={citation_rate >= 0.95} "
        f"gen_p95={summary['latency_ms']['generation_p95']}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
