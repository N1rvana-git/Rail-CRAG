"""Retrieval ablation CLI: BM25 vs Vector vs Hybrid(RRF) vs +Rerank.

Examples
--------
    python -m src.main ingest --file data/railway_standard_guide.md --reset
    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --top-k 3 --json
    python scripts/eval_retrieval.py --min-hit-rate 0.75   # CI gate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings  # noqa: E402
from src.rag.reranker import build_reranker  # noqa: E402
from src.rag.evaluation import (  # noqa: E402
    compare_modes,
    evaluate_negatives,
    load_eval_cases,
)
from src.rag.retriever import HybridRetriever  # noqa: E402
from src.rag.store import get_store  # noqa: E402
from src.utils.logging_utils import configure_stdio  # noqa: E402


def main() -> int:
    """Run the ablation and optionally enforce a hit-rate gate.

    Returns:
        int: Exit code (``0`` pass, ``1`` gate failed, ``2`` empty index).
    """
    configure_stdio()
    parser = argparse.ArgumentParser(description="Rail-CRAG retrieval ablation")
    parser.add_argument("--top-k", type=int, default=5, help="cut-off rank")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    parser.add_argument(
        "--min-hit-rate",
        type=float,
        default=0.0,
        help="fail (exit 1) when hybrid+rerank hit rate is below this value",
    )
    parser.add_argument("--cases", type=Path, default=None, help="custom evaluation cases")
    parser.add_argument(
        "--by-category",
        action="store_true",
        help="also report the four configurations per evaluation category",
    )
    parser.add_argument(
        "--hit-rule",
        choices=("strict", "legacy"),
        default="strict",
        help="evidence-hit rule: Phase-2 strict (default) or Phase-1 legacy",
    )
    args = parser.parse_args()

    settings = load_settings(require_keys=False)
    store = get_store(settings)
    if store.count() == 0:
        print(
            "The index is empty. Run:\n"
            "  $env:CORPUS_DIR='<Agent-Pingbot>/railway-standards/markdown'\n"
            "  python -m src.main ingest --corpus --reset",
            file=sys.stderr,
        )
        return 2

    retriever = HybridRetriever(
        store,
        rrf_k=settings.rrf_k,
        candidate_pool=settings.candidate_pool,
        default_mode=settings.retrieval_mode,
        default_rerank=settings.rerank,
        reranker=build_reranker(settings),
        query_expansion=settings.query_expansion,
    )
    default_cases = PROJECT_ROOT / "tests" / "data" / "eval_v2.jsonl"
    cases_path = args.cases or (default_cases if default_cases.exists() else None)
    cases = load_eval_cases(cases_path)
    answerable = [case for case in cases if case.get("answerable", True)]
    negatives = [case for case in cases if not case.get("answerable", True)]
    strict = args.hit_rule == "strict"
    reports = compare_modes(retriever, answerable, top_k=args.top_k, strict=strict)
    negative_reports = {
        report.name: evaluate_negatives(
            retriever,
            negatives,
            top_k=args.top_k,
            mode=report_config[0],
            rerank=report_config[1],
        )
        for report, report_config in zip(
            reports,
            (("bm25", False), ("vector", False), ("hybrid", False), ("hybrid", True)),
        )
    }
    by_category: dict[str, list[dict[str, object]]] = {}
    if args.by_category:
        categories = sorted({str(case.get("category") or "uncategorized") for case in answerable})
        for category in categories:
            subset = [
                case
                for case in answerable
                if str(case.get("category") or "uncategorized") == category
            ]
            by_category[category] = [
                report.as_dict()
                for report in compare_modes(
                    retriever, subset, top_k=args.top_k, strict=strict
                )
            ]

    if args.json:
        print(
            json.dumps(
                {
                    "corpus": retriever.stats(),
                    "cases": len(cases),
                    "answerable": len(answerable),
                    "negative": len(negatives),
                    "top_k": args.top_k,
                    "hit_rule": args.hit_rule,
                    "reports": [report.as_dict() for report in reports],
                    "by_category": by_category,
                    "negative_reports": negative_reports,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(
            f"cases={len(cases)} answerable={len(answerable)} negative={len(negatives)} "
            f"top_k={args.top_k} corpus={retriever.stats()}"
        )
        header = f"{'configuration':<20}{'HitRate@k':>12}{'MRR':>10}{'nDCG@k':>10}{'latency(ms)':>14}"
        print(header)
        print("-" * len(header))
        for report in reports:
            print(
                f"{report.name:<20}{report.hit_rate:>12.1%}{report.mrr:>10.3f}"
                f"{report.ndcg:>10.3f}{report.latency_ms:>14.1f}"
            )
        baseline, reranked = reports[2], reports[3]
        print()
        print(
            f"rerank delta: HitRate {baseline.hit_rate:.1%} -> {reranked.hit_rate:.1%}, "
            f"MRR {baseline.mrr:.3f} -> {reranked.mrr:.3f}, "
            f"nDCG {baseline.ndcg:.3f} -> {reranked.ndcg:.3f}"
        )
        if baseline.failures:
            print(f"hybrid misses: {baseline.failures}")
        for name, item in negative_reports.items():
            print(
                f"negative A-tier exposure [{name}]: {item['a_tier_hit_rate']:.1%} "
                f"top1={item['top1_a_tier_rate']:.1%}"
            )
        if by_category:
            for category, category_reports in by_category.items():
                print(f"\n[{category}]")
                for report in category_reports:
                    print(
                        f"  {report['name']:<18}{report['hit_rate']:>8.1%}"
                        f"{report['mrr']:>8.3f}{report['ndcg']:>8.3f}"
                    )

    best = reports[3]
    if best.hit_rate < args.min_hit_rate:
        print(
            f"gate failed: hybrid+rerank hit rate {best.hit_rate:.3f} "
            f"< required {args.min_hit_rate:.3f}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
