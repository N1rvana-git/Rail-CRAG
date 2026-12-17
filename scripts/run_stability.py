"""Phase 6 T2: fixed-sample answer stability run.

The sample is fixed before execution and is not cherry-picked:

* all 15 paraphrase cases (category ``paraphrase``):
  E-V2-068, E-V2-069, E-V2-070, E-V2-071, E-V2-072,
  E-V2-073, E-V2-074, E-V2-075, E-V2-076, E-V2-077,
  E-V2-078, E-V2-079, E-V2-080, E-V2-081, E-V2-082.
* 15 other answerable cases: sort the 90 answerable non-paraphrase cases by
  numeric question id and take indices 0, 6, 12, ..., 84 (equal spacing):
  E-V2-001, E-V2-007, E-V2-013, E-V2-019, E-V2-025,
  E-V2-031, E-V2-037, E-V2-043, E-V2-049, E-V2-055,
  E-V2-061, E-V2-067, E-V2-088, E-V2-094, E-V2-125.

Each of the 30 questions is answered three times through the same
retrieval -> generation -> citation-validation chain used by
``scripts/run_answers.py``.  The system prompt is the unchanged fixed prefix
of :mod:`src.components.generator`.

Run with the BGE profile, for example::

    $env:EMBEDDING_BACKEND = "bge"
    $env:EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
    $env:CHROMA_PERSIST_DIR = "./data/chroma_bge"
    $env:CONTEXTUAL_CHUNK = "0"
    $env:RERANKER = "heuristic"
    $env:QUERY_EXPANSION = "1"
    python scripts/run_stability.py

Output: ``docs/phase6_stability.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_answers import answer_question  # noqa: E402
from src.components.generator import SYSTEM_PROMPT, AnswerGenerator  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.rag.evaluation import load_eval_cases  # noqa: E402
from src.rag.reranker import build_reranker  # noqa: E402
from src.rag.retriever import HybridRetriever  # noqa: E402
from src.rag.store import get_store  # noqa: E402

EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
OUTPUT = ROOT / "docs" / "phase6_stability.json"
RUNS = 3
REFUSAL_FLIP_GATE = 2
PARAPHRASE_IDS = (
    "E-V2-068",
    "E-V2-069",
    "E-V2-070",
    "E-V2-071",
    "E-V2-072",
    "E-V2-073",
    "E-V2-074",
    "E-V2-075",
    "E-V2-076",
    "E-V2-077",
    "E-V2-078",
    "E-V2-079",
    "E-V2-080",
    "E-V2-081",
    "E-V2-082",
)
OTHER_IDS = (
    "E-V2-001",
    "E-V2-007",
    "E-V2-013",
    "E-V2-019",
    "E-V2-025",
    "E-V2-031",
    "E-V2-037",
    "E-V2-043",
    "E-V2-049",
    "E-V2-055",
    "E-V2-061",
    "E-V2-067",
    "E-V2-088",
    "E-V2-094",
    "E-V2-125",
)
_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
)
_CONCLUSION_RE = re.compile(r"【结论】\s*([^\n]*)")


def conclusion_line(answer: str) -> str:
    """Return the text on the 【结论】 line (without the section marker)."""
    match = _CONCLUSION_RE.search(str(answer or ""))
    return match.group(1).strip() if match else ""


def _numeric_id(case: dict[str, Any]) -> int:
    match = re.search(r"(\d+)$", str(case.get("id") or ""))
    return int(match.group(1)) if match else 0


def select_cases(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the fixed 30-case sample and verify the stated selection rule."""
    answerable = [case for case in cases if case.get("answerable", True)]
    paraphrase = [case for case in answerable if case.get("category") == "paraphrase"]
    others = sorted(
        [
            case
            for case in answerable
            if case.get("category") != "paraphrase"
        ],
        key=_numeric_id,
    )
    selected_other = others[::6]
    paraphrase_ids = [str(case["id"]) for case in paraphrase]
    other_ids = [str(case["id"]) for case in selected_other]
    if paraphrase_ids != list(PARAPHRASE_IDS):
        raise ValueError(
            f"paraphrase sample changed: {paraphrase_ids!r} != {list(PARAPHRASE_IDS)!r}"
        )
    if other_ids != list(OTHER_IDS):
        raise ValueError(
            f"other sample changed: {other_ids!r} != {list(OTHER_IDS)!r}"
        )
    return paraphrase + selected_other


def _usage_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {
        key: int(after.get(key, 0)) - int(before.get(key, 0))
        for key in _USAGE_KEYS
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6 answer stability")
    parser.add_argument("--cases", type=Path, default=EVAL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--runs", type=int, default=RUNS)
    args = parser.parse_args()

    if args.runs < 2:
        parser.error("--runs must be at least 2")

    settings = load_settings(require_keys=False)
    cases = select_cases(load_eval_cases(args.cases))
    payload: dict[str, Any] = {
        "status": "OK",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "cases_file": str(args.cases),
        "sample": {
            "paraphrase_ids": list(PARAPHRASE_IDS),
            "other_ids": list(OTHER_IDS),
            "other_selection": (
                "answerable non-paraphrase cases sorted by numeric id; "
                "indices 0, 6, 12, ..., 84 (every 6th of 90)"
            ),
            "total": len(cases),
        },
        "runs_per_question": args.runs,
        "settings": {
            "embedding_backend": settings.embedding_backend,
            "embedding_model": settings.embedding_model,
            "contextual_chunk": settings.contextual_chunk,
            "reranker": settings.reranker,
            "query_expansion": settings.query_expansion,
            "retrieval_mode": settings.retrieval_mode,
            "rag_rerank": settings.rerank,
            "chroma_persist_dir": settings.chroma_persist_dir,
            "gen_model": settings.gen_model,
            "openai_base_url": settings.openai_base_url,
        },
        "system_prompt_sha256": hashlib.sha256(
            SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
    }

    if settings.embedding_backend != "bge":
        payload["status"] = "WRONG_PROFILE"
        payload["error"] = "run_stability.py must be run with EMBEDDING_BACKEND=bge"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(payload["error"], file=sys.stderr)
        return 2

    if not settings.openai_api_key:
        payload["status"] = "SKIPPED_NO_KEY"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("SKIPPED_NO_KEY: OPENAI_API_KEY is empty; no stability calls made")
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
    started = time.time()

    # Warm the retriever so the first measured case does not pay index/model load.
    retriever.retrieve(
        "预热查询",
        top_k=settings.retriever_k,
        mode=settings.retrieval_mode,
        rerank=settings.rerank,
    )

    rows: list[dict[str, Any]] = []
    for run_number in range(1, args.runs + 1):
        for case in cases:
            question = str(case["query"])
            before = dict(generator.usage_totals)
            result = answer_question(
                question,
                retriever=retriever,
                generator=generator,
                settings=settings,
                answerable=True,
                category=case.get("category"),
                case_id=str(case["id"]),
            )
            after = dict(generator.usage_totals)
            usage = _usage_delta(before, after)
            selection = (
                "paraphrase"
                if str(case.get("category") or "") == "paraphrase"
                else "equidistant_other"
            )
            conclusion = conclusion_line(str(result.get("answer") or ""))
            row = next(
                (item for item in rows if item["id"] == str(case["id"])), None
            )
            if row is None:
                row = {
                    "id": str(case["id"]),
                    "category": case.get("category"),
                    "selection": selection,
                    "question": question,
                    "runs": [],
                }
                rows.append(row)
            row["runs"].append(
                {
                    "run": run_number,
                    "refused": bool(result.get("refused")),
                    "conclusion": conclusion,
                    "answer": str(result.get("answer") or ""),
                    "citation_check": result.get("citation_check"),
                    "attempts": result.get("attempts"),
                    "used_llm": result.get("used_llm"),
                    "generation_error": result.get("generation_error"),
                    "prompt_hash": result.get("prompt_hash"),
                    "usage": usage,
                    "latency_ms": result.get("latency_ms"),
                    "retrieval_latency_ms": result.get("retrieval_latency_ms"),
                }
            )
            print(
                f"run={run_number}/{args.runs} {case['id']} "
                f"refused={result.get('refused')} "
                f"attempts={result.get('attempts')}",
                flush=True,
            )

    for row in rows:
        runs = row["runs"]
        refused_values = {bool(item["refused"]) for item in runs}
        conclusions = {str(item["conclusion"]) for item in runs}
        row["refused_flip"] = len(refused_values) > 1
        row["conclusion_inconsistent"] = len(conclusions) > 1
        row["conclusions"] = [str(item["conclusion"]) for item in runs]
        row["refused_values"] = [bool(item["refused"]) for item in runs]
        if refused_values == {True}:
            row["outcome"] = "all_refused"
        elif refused_values == {False}:
            row["outcome"] = "all_answered"
        else:
            row["outcome"] = "mixed"

    flip_ids = [row["id"] for row in rows if row["refused_flip"]]
    inconsistent_ids = [
        row["id"] for row in rows if row["conclusion_inconsistent"]
    ]
    all_refused_ids = [row["id"] for row in rows if row["outcome"] == "all_refused"]
    all_answered_ids = [
        row["id"] for row in rows if row["outcome"] == "all_answered"
    ]
    mixed_ids = [row["id"] for row in rows if row["outcome"] == "mixed"]
    errors = [
        {"id": row["id"], "run": item["run"], "error": item["generation_error"]}
        for row in rows
        for item in row["runs"]
        if item.get("generation_error")
    ]
    usage_totals = {
        key: int(generator.usage_totals.get(key, 0)) for key in _USAGE_KEYS
    }
    generation_calls = int(generator.usage_totals.get("calls", 0))
    cache_hit = int(usage_totals.get("prompt_cache_hit_tokens", 0))
    cache_miss = int(usage_totals.get("prompt_cache_miss_tokens", 0))

    payload.update(
        {
            "gate": {
                "refusal_flip_question_count": len(flip_ids),
                "refusal_flip_question_ids": flip_ids,
                "threshold": REFUSAL_FLIP_GATE,
                "passed": len(flip_ids) <= REFUSAL_FLIP_GATE,
            },
            "stats": {
                "total_questions": len(rows),
                "requested_answer_runs": len(rows) * args.runs,
                "refusal_flip_question_count": len(flip_ids),
                "refusal_flip_question_ids": flip_ids,
                "conclusion_inconsistent_question_count": len(inconsistent_ids),
                "conclusion_inconsistent_question_ids": inconsistent_ids,
                "all_refused_question_count": len(all_refused_ids),
                "all_refused_question_ids": all_refused_ids,
                "all_answered_question_count": len(all_answered_ids),
                "mixed_question_count": len(mixed_ids),
                "mixed_question_ids": mixed_ids,
                "generation_error_count": len(errors),
                "generation_errors": errors,
            },
            "cost": {
                "requested_generation_runs": len(rows) * args.runs,
                "generation_calls": generation_calls,
                "retry_calls": max(0, generation_calls - len(rows) * args.runs),
                "usage_totals": usage_totals,
                "prompt_cache_hit_tokens": cache_hit,
                "prompt_cache_miss_tokens": cache_miss,
                "prompt_cache_hit_rate": (
                    round(cache_hit / (cache_hit + cache_miss), 4)
                    if (cache_hit + cache_miss)
                    else 0.0
                ),
                "system_prompt_sha256": payload["system_prompt_sha256"],
                "note": (
                    "All calls use the unchanged fixed system prompt prefix. "
                    "Cache hit/miss tokens are the DeepSeek usage fields summed "
                    "over generation calls (including any citation retry)."
                ),
            },
            "elapsed_s": round(time.time() - started, 1),
            "questions": rows,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "refusal_flip_question_count": len(flip_ids),
                "conclusion_inconsistent_question_count": len(inconsistent_ids),
                "gate_passed": len(flip_ids) <= REFUSAL_FLIP_GATE,
                "generation_calls": generation_calls,
                "prompt_cache_hit_tokens": cache_hit,
                "elapsed_s": payload["elapsed_s"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if len(flip_ids) <= REFUSAL_FLIP_GATE else 1


if __name__ == "__main__":
    raise SystemExit(main())
