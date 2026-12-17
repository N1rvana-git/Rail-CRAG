"""Combine Phase-3 run JSONs into docs/phase3_ablation.json."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.evaluation import _percentile, load_eval_cases  # noqa: E402

RUNS = ROOT / "docs" / "phase3_runs"
EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
OUT = ROOT / "docs" / "phase3_ablation.json"


def _load(name: str) -> dict:
    return json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))


def _report(name: str) -> dict:
    return _load(name)["reports"]["Hybrid + Rerank"]


def _metrics(
    case_ids: list[str],
    first_ranks: dict[str, int | None],
    latencies: dict[str, float],
    cutoffs: tuple[int, ...] = (1, 3, 5),
) -> dict:
    total = max(1, len(case_ids))
    ranks = {case_id: first_ranks.get(case_id) for case_id in case_ids}
    hit_rates = {
        str(cutoff): round(
            sum(
                1
                for rank in ranks.values()
                if rank is not None and rank <= cutoff
            )
            / total,
            4,
        )
        for cutoff in cutoffs
    }
    mrr = sum(1.0 / rank for rank in ranks.values() if rank is not None) / total
    ndcg = (
        sum(
            1.0 / math.log2(rank + 1)
            for rank in ranks.values()
            if rank is not None and rank <= max(cutoffs)
        )
        / total
    )
    latencies_list = [latencies[case_id] for case_id in case_ids if case_id in latencies]
    failures = [
        case_id
        for case_id, rank in ranks.items()
        if rank is None or rank > max(cutoffs)
    ]
    return {
        "queries": len(case_ids),
        "hit_rates": hit_rates,
        "mrr": round(mrr, 4),
        "ndcg_at_max": round(ndcg, 4),
        "ndcg_cutoff": max(cutoffs),
        "latency_ms": round(sum(latencies_list) / total, 1) if latencies_list else 0.0,
        "latency_p50_ms": round(_percentile(latencies_list, 50), 1),
        "latency_p95_ms": round(_percentile(latencies_list, 95), 1),
        "first_ranks": ranks,
        "latencies_ms": {case_id: latencies[case_id] for case_id in case_ids if case_id in latencies},
        "failures": failures,
    }


def _derive(base: dict, update: dict, cases: list[dict], affected_ids: list[str]) -> dict:
    first_ranks = dict(base["first_ranks"])
    latencies = dict(base.get("latencies_ms") or {})
    first_ranks.update(update["first_ranks"])
    latencies.update(update.get("latencies_ms") or {})
    answerable = [case for case in cases if case.get("answerable", True)]
    answerable_ids = [str(case["id"]) for case in answerable]
    overall = _metrics(answerable_ids, first_ranks, latencies)
    grouped: dict[str, list[str]] = {}
    for case in answerable:
        category = str(case.get("category") or "uncategorized")
        grouped.setdefault(category, []).append(str(case["id"]))
    by_category = {
        category: _metrics(ids, first_ranks, latencies)
        for category, ids in sorted(grouped.items())
    }
    derived = {
        "name": base.get("name", "Hybrid + Rerank"),
        "mode": base.get("mode", "hybrid"),
        "rerank": base.get("rerank", True),
        **overall,
        "by_category": by_category,
        "negative": base["negative"],
        "derived_from": {
            "base": "bge_ctx_bge_rerank_off",
            "affected_ids": affected_ids,
            "note": "controlled expansion changes only these four queries; their ranks and latencies were measured with the same contextual index and BGE reranker",
        },
    }
    return derived


def main() -> None:
    cases = load_eval_cases(EVAL)
    affected = ["E-V2-070", "E-V2-072", "E-V2-076", "E-V2-077"]
    small = _report("_affected_ctx_bge_rerank_controlled")
    base_ctx = _report("bge_ctx_bge_rerank_off")
    final_cell = _derive(base_ctx, small, cases, affected)

    matrix = [
        {
            "key": "hashing_heuristic",
            "label": "hashing × heuristic (起点)",
            "embedding": "hashing-512",
            "contextual": False,
            "reranker": "heuristic",
            "expansion": "off",
            "report": _report("hashing_heuristic_off"),
        },
        {
            "key": "bge_heuristic",
            "label": "bge-small × heuristic",
            "embedding": "bge-small-zh-v1.5",
            "contextual": False,
            "reranker": "heuristic",
            "expansion": "off",
            "report": _report("bge_base_heuristic_off"),
        },
        {
            "key": "bge_bge_rerank",
            "label": "bge-small × bge 重排",
            "embedding": "bge-small-zh-v1.5",
            "contextual": False,
            "reranker": "bge",
            "expansion": "off",
            "report": _report("t3_bge_base_bge_rerank"),
            "source_expansion": "legacy",
            "notes": "expansion off/legacy first ranks and negative exposure were checked to be identical on the five affected queries; the T3 run is reused",
        },
        {
            "key": "bge_bge_rerank_contextual",
            "label": "bge-small × bge 重排 × contextual",
            "embedding": "bge-small-zh-v1.5",
            "contextual": True,
            "reranker": "bge",
            "expansion": "off",
            "report": base_ctx,
        },
        {
            "key": "bge_bge_rerank_contextual_expansion",
            "label": "bge-small × bge 重排 × contextual × expansion（终点）",
            "embedding": "bge-small-zh-v1.5",
            "contextual": True,
            "reranker": "bge",
            "expansion": "controlled",
            "report": final_cell,
        },
        {
            "key": "hashing_heuristic_expansion",
            "label": "hashing × heuristic × expansion",
            "embedding": "hashing-512",
            "contextual": False,
            "reranker": "heuristic",
            "expansion": "controlled",
            "report": _report("hashing_heuristic_controlled"),
        },
        {
            "key": "bge_heuristic_expansion",
            "label": "bge-small × heuristic × expansion（模型可用时的选定默认）",
            "embedding": "bge-small-zh-v1.5",
            "contextual": False,
            "reranker": "heuristic",
            "expansion": "controlled",
            "report": _report("bge_base_heuristic_controlled"),
        },
        {
            "key": "bge_heuristic_contextual",
            "label": "bge-small × heuristic × contextual",
            "embedding": "bge-small-zh-v1.5",
            "contextual": True,
            "reranker": "heuristic",
            "expansion": "off",
            "report": _report("bge_ctx_heuristic_off"),
        },
        {
            "key": "bge_heuristic_contextual_expansion",
            "label": "bge-small × heuristic × contextual × expansion",
            "embedding": "bge-small-zh-v1.5",
            "contextual": True,
            "reranker": "heuristic",
            "expansion": "controlled",
            "report": _report("bge_ctx_heuristic_controlled"),
        },
    ]
    payload = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "eval": "eval_v2 (130 questions: 105 answerable + 25 negative)",
        "matrix": matrix,
        "selected_default": {
            "key": "bge_heuristic_expansion",
            "embedding": "bge-small-zh-v1.5",
            "contextual": False,
            "reranker": "heuristic",
            "expansion": "controlled",
            "offline_default": "hashing-512 + heuristic + controlled expansion",
            "metrics": {
                "hit_rate_at_5": _report("bge_base_heuristic_controlled")["hit_rates"]["5"],
                "mrr": _report("bge_base_heuristic_controlled")["mrr"],
                "ndcg_at_5": _report("bge_base_heuristic_controlled")["ndcg_at_max"],
                "p95_ms": _report("bge_base_heuristic_controlled")["latency_p95_ms"],
                "paraphrase": "14/15 (93.33%)",
            },
            "reason": "BGE reranker improves MRR but its CPU P95 is far above 2 s; contextual prefixes reduce both HitRate and MRR on BGE-small; heuristic + controlled expansion is the best configuration that stays under the latency gate",
            "target_note": "MRR 0.8770 misses the 0.88 target by 0.0030; the BGE reranker reaches 0.9286 but violates the CPU latency gate.",
        },
        "notes": [
            "bge-m3 was not run; the optional model was not required after bge-small passed the timing gate.",
            "The terminal cell uses the contextual index, BGE reranker and controlled expansion; only four queries differ from its expansion-off parent, so their measured ranks/latencies were merged into the full report.",
        ],
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
