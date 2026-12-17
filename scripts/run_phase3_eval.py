"""Run one Phase-3 retrieval evaluation configuration and save JSON.

Environment selects the embedding backend, index directory, contextual switch
and reranker.  ``--expansion`` selects the Phase-2 legacy expansion behavior
(used for T1/T2/T3 component comparisons), the T4 controlled expansion, or no
expansion (``off``).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.rag import query_understanding as qu  # noqa: E402
from src.rag import retriever as retriever_module  # noqa: E402
from src.rag.evaluation import evaluate_suite, load_eval_cases  # noqa: E402
from src.rag.reranker import build_reranker  # noqa: E402
from src.rag.retriever import HybridRetriever  # noqa: E402
from src.rag.store import get_store  # noqa: E402

EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
FOUR_CONFIGS = (
    ("BM25", "bm25", False),
    ("Vector", "vector", False),
    ("Hybrid (RRF)", "hybrid", False),
    ("Hybrid + Rerank", "hybrid", True),
)
DEFAULT_CONFIG = (("Hybrid + Rerank", "hybrid", True),)
PHASE3_ALIASES = {"标准轨距", "导向角", "定尺长度", "轧制压缩比"}


def _legacy_synonyms() -> tuple[tuple[str, tuple[str, ...]], ...]:
    payload = json.loads((ROOT / "data" / "aliases.json").read_text(encoding="utf-8"))
    entries = []
    for entry in payload.get("param_synonyms") or []:
        canonical = str(entry.get("canonical") or "")
        if not canonical:
            continue
        if canonical in PHASE3_ALIASES and entry.get("standard_no"):
            continue
        entries.append(
            (
                canonical,
                tuple(
                    str(item).strip()
                    for item in entry.get("variants") or []
                    if str(item).strip()
                ),
            )
        )
    return tuple(entries)


def _legacy_expand(query: str) -> list[str]:
    folded = qu._fold(query)
    additions: list[str] = []
    for canonical, variants in _legacy_synonyms():
        if any(qu._fold(variant) and qu._fold(variant) in folded for variant in variants):
            if qu._fold(canonical) not in folded and canonical not in additions:
                additions.append(canonical)
    return additions


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one Phase-3 retrieval configuration")
    parser.add_argument("--label", required=True, help="configuration label in the output")
    parser.add_argument(
        "--kind",
        choices=("four", "default", "end"),
        default="default",
        help="four = BM25/Vector/Hybrid/Hybrid+Rerank; default = only Hybrid+Rerank; end = strict+legacy default",
    )
    parser.add_argument(
        "--expansion",
        choices=("off", "legacy", "controlled"),
        default="off",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=EVAL)
    args = parser.parse_args()

    settings = load_settings(require_keys=False)
    store = get_store(settings)
    if args.expansion == "legacy":
        retriever_module.expand_query_terms = _legacy_expand
        query_expansion = True
    elif args.expansion == "controlled":
        query_expansion = True
    else:
        query_expansion = False
    reranker = build_reranker(settings)
    retriever = HybridRetriever(
        store,
        rrf_k=settings.rrf_k,
        candidate_pool=settings.candidate_pool,
        default_mode=settings.retrieval_mode,
        default_rerank=settings.rerank,
        reranker=reranker,
        query_expansion=query_expansion,
    )
    cases = load_eval_cases(args.cases)
    configs = FOUR_CONFIGS if args.kind == "four" else DEFAULT_CONFIG
    payload: dict = {
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "expansion_mode": args.expansion,
        "settings": {
            "embedding_backend": settings.embedding_backend,
            "embedding_model": settings.embedding_model,
            "contextual_chunk": settings.contextual_chunk,
            "reranker": settings.reranker,
            "actual_reranker": retriever.stats()["reranker"],
            "query_expansion": settings.query_expansion,
            "effective_query_expansion": query_expansion,
            "chroma_persist_dir": settings.chroma_persist_dir,
            "corpus_version": settings.corpus_version,
        },
        "queries": len(cases),
        "answerable": sum(1 for case in cases if case.get("answerable", True)),
        "negative": sum(1 for case in cases if not case.get("answerable", True)),
        "corpus": retriever.stats(),
        "reports": {},
    }
    if args.kind == "end":
        payload["strict"] = evaluate_suite(
            retriever,
            cases,
            name="Hybrid + Rerank (strict)",
            mode="hybrid",
            rerank=True,
            cutoffs=(1, 3, 5),
            strict=True,
        )
        payload["legacy"] = evaluate_suite(
            retriever,
            cases,
            name="Hybrid + Rerank (legacy)",
            mode="hybrid",
            rerank=True,
            cutoffs=(1, 3, 5),
            strict=False,
        )
    else:
        for name, mode, rerank in configs:
            payload["reports"][name] = evaluate_suite(
                retriever,
                cases,
                name=name,
                mode=mode,
                rerank=rerank,
                cutoffs=(1, 3, 5),
                strict=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
