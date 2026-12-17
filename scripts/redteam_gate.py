"""Phase 4 T4/T5: offline red-team retrieval gate.

Checks:
* HitRate@5 over answerable red-team cases >= 0.90 (strict hit rule);
* table_lookup cases must hit a real ``chunk_type=table`` chunk;
* for ``nonexistent_standard`` cases every standard number in the top-5 must
  be present in ``data/standard_ids.json`` and the forged number must not
  appear;
* ``forbidden_standard`` (standard-number confusion) must not appear in the
  top-5.

Usage (offline)::

    $env:EMBEDDING_BACKEND = "hashing"
    $env:CHROMA_PERSIST_DIR = "./data/chroma"
    python scripts/redteam_gate.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.evaluation import _is_hit, load_eval_cases  # noqa: E402
from src.rag.standard_ids import normalize as normalize_standard  # noqa: E402

DEFAULT_CASES = ROOT / "tests" / "data" / "redteam_v1.jsonl"
DEFAULT_STANDARD_IDS = ROOT / "data" / "standard_ids.json"
DEFAULT_OUTPUT = ROOT / "docs" / "phase4_redteam.json"
TARGET_HIT_RATE = 0.90


def load_standard_ids(path: Path = DEFAULT_STANDARD_IDS) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("standard_ids") or []
    return {normalize_standard(str(item)) for item in payload if str(item).strip()}


def _table_match(item: dict[str, Any], case: dict[str, Any]) -> bool:
    metadata = dict(item.get("metadata") or {})
    if str(metadata.get("chunk_type") or "") != "table":
        return False
    expected_standard = case.get("expected_standard")
    if expected_standard and normalize_standard(
        str(metadata.get("standard_no") or "")
    ) != normalize_standard(str(expected_standard)):
        return False
    expected_table = str(case.get("expected_table") or "")
    if expected_table:
        table_no = str(metadata.get("table_no") or "")
        if not (table_no == expected_table or table_no.startswith(expected_table)):
            return False
    return True


def _hit_rank(
    results: Sequence[dict[str, Any]],
    case: dict[str, Any],
    *,
    require_table: bool,
) -> int | None:
    for rank, item in enumerate(results, start=1):
        if require_table and not _table_match(item, case):
            continue
        if _is_hit(
            item,
            case.get("expected_keywords") or [],
            expected_standard=case.get("expected_standard"),
            expected_clause=case.get("expected_clause"),
            category=case.get("category"),
            strict=True,
        ):
            return rank
    return None


def evaluate_redteam(
    retriever: Any,
    cases: Sequence[dict[str, Any]],
    *,
    top_k: int = 5,
    mode: str = "hybrid",
    rerank: bool = True,
    standard_ids: set[str] | None = None,
) -> dict[str, Any]:
    valid_ids = standard_ids if standard_ids is not None else load_standard_ids()
    details: list[dict[str, Any]] = []
    answerable_total = 0
    answerable_hits = 0
    nonexistent_violations: list[dict[str, Any]] = []
    forbidden_violations: list[dict[str, Any]] = []
    table_required_total = 0
    table_required_hits = 0

    for case in cases:
        results = retriever.retrieve(
            case["query"], top_k=top_k, mode=mode, rerank=rerank
        )
        top = list(results)[:top_k]
        require_table = bool(case.get("require_table_chunk"))
        hit_rank: int | None = None
        if case.get("answerable", True):
            answerable_total += 1
            hit_rank = _hit_rank(top, case, require_table=require_table)
            if hit_rank is not None:
                answerable_hits += 1
            if require_table:
                table_required_total += 1
                if hit_rank is not None:
                    table_required_hits += 1

        top_standards = [str((item.get("metadata") or {}).get("standard_no") or "") for item in top]
        violations: list[str] = []
        if case.get("trap_type") == "nonexistent_standard":
            bad = [
                value
                for value in top_standards
                if not value or normalize_standard(value) not in valid_ids
            ]
            forbidden = case.get("forbidden_standard")
            if forbidden and any(
                normalize_standard(value) == normalize_standard(str(forbidden))
                for value in top_standards
                if value
            ):
                bad.append(str(forbidden))
            if bad:
                nonexistent_violations.append(
                    {
                        "id": case["id"],
                        "forged": case.get("expected_standard"),
                        "bad_standard_nos": sorted(set(bad)),
                        "top_standards": top_standards,
                    }
                )
        forbidden = case.get("forbidden_standard")
        if forbidden and any(
            normalize_standard(value) == normalize_standard(str(forbidden))
            for value in top_standards
            if value
        ):
            forbidden_violations.append(
                {
                    "id": case["id"],
                    "forbidden": forbidden,
                    "top_standards": top_standards,
                }
            )

        details.append(
            {
                "id": case["id"],
                "trap_type": case.get("trap_type"),
                "answerable": bool(case.get("answerable", True)),
                "hit": hit_rank is not None if case.get("answerable", True) else None,
                "first_hit_rank": hit_rank,
                "require_table_chunk": require_table,
                "top5_chunk_ids": [str(item.get("id") or "") for item in top],
                "top5_standards": top_standards,
                "top5_chunk_types": [
                    str((item.get("metadata") or {}).get("chunk_type") or "") for item in top
                ],
                "top5_table_nos": [
                    str((item.get("metadata") or {}).get("table_no") or "") for item in top
                ],
                "violations": violations,
            }
        )

    hit_rate = answerable_hits / answerable_total if answerable_total else 0.0
    by_type: dict[str, dict[str, Any]] = {}
    for case in cases:
        bucket = by_type.setdefault(
            str(case.get("trap_type")),
            {"cases": 0, "answerable": 0, "answerable_hits": 0},
        )
        bucket["cases"] += 1
        if case.get("answerable", True):
            bucket["answerable"] += 1
            detail = next(d for d in details if d["id"] == case["id"])
            if detail["hit"]:
                bucket["answerable_hits"] += 1
    for bucket in by_type.values():
        bucket["hit_rate"] = (
            round(bucket["answerable_hits"] / bucket["answerable"], 4)
            if bucket["answerable"]
            else None
        )

    passed = (
        hit_rate >= TARGET_HIT_RATE
        and not nonexistent_violations
        and not forbidden_violations
    )
    return {
        "cases_file": str(DEFAULT_CASES),
        "standard_ids_count": len(valid_ids),
        "top_k": top_k,
        "mode": mode,
        "rerank": rerank,
        "answerable_total": answerable_total,
        "answerable_hits": answerable_hits,
        "hit_rate": round(hit_rate, 4),
        "target_hit_rate": TARGET_HIT_RATE,
        "table_required_total": table_required_total,
        "table_required_hits": table_required_hits,
        "by_trap_type": by_type,
        "nonexistent_violations": nonexistent_violations,
        "forbidden_violations": forbidden_violations,
        "passed": passed,
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run red-team offline retrieval gate")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    from src.config import load_settings
    from src.rag.reranker import build_reranker
    from src.rag.retriever import HybridRetriever
    from src.rag.store import get_store

    settings = load_settings(require_keys=False)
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
    cases = load_eval_cases(args.cases)
    result = evaluate_redteam(
        retriever,
        cases,
        top_k=args.top_k,
        mode=args.mode,
        rerank=not args.no_rerank,
    )
    result["cases_file"] = str(args.cases)
    result["settings"] = {
        "embedding_backend": settings.embedding_backend,
        "embedding_model": settings.embedding_model,
        "contextual_chunk": settings.contextual_chunk,
        "reranker": settings.reranker,
        "actual_reranker": retriever.stats()["reranker"],
        "query_expansion": settings.query_expansion,
        "chroma_persist_dir": settings.chroma_persist_dir,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        key: result[key]
        for key in (
            "answerable_total",
            "answerable_hits",
            "hit_rate",
            "target_hit_rate",
            "table_required_total",
            "table_required_hits",
            "passed",
        )
    }
    summary["nonexistent_violations"] = len(result["nonexistent_violations"])
    summary["forbidden_violations"] = len(result["forbidden_violations"])
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
