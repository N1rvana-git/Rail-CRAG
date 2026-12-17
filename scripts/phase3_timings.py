"""Measure Phase-3 BGE query-embedding and cache-hit timings."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.rag.embeddings import (  # noqa: E402
    BgeEmbeddingFunction,
    EmbeddingCache,
    cache_model_slug,
    embed_documents_with_cache,
)
from src.rag.evaluation import _percentile, load_eval_cases  # noqa: E402
from src.rag.store import get_store  # noqa: E402

OUT = ROOT / "docs" / "phase3_timings.json"
EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"


def main() -> None:
    settings = load_settings(require_keys=False)
    store = get_store(settings)
    function = BgeEmbeddingFunction(
        model=settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        declared_dim=settings.embedding_dim,
        quiet=True,
    )
    cases = load_eval_cases(EVAL)
    query_times: list[float] = []
    for case in cases:
        started = time.perf_counter()
        function.embed_query([case["query"]])
        query_times.append((time.perf_counter() - started) * 1000)
    records = store.all_chunks(include_aux=True, include_clause_index=True)
    cache = EmbeddingCache(
        Path(settings.embedding_cache_dir) / cache_model_slug(function),
        settings.corpus_version,
    )
    cached = sum(1 for record in records if cache.lookup(record.chunk_id) is not None)
    started = time.perf_counter()
    embed_documents_with_cache(
        function,
        [record.content for record in records],
        [record.chunk_id for record in records],
        [str(record.metadata.get("corpus_version") or settings.corpus_version) for record in records],
        cache_root=settings.embedding_cache_dir,
        contextual=bool(settings.contextual_chunk),
    )
    cache_seconds = time.perf_counter() - started
    output = {
        "query_embedding": {
            "queries": len(query_times),
            "mean_ms": round(sum(query_times) / len(query_times), 2),
            "p50_ms": round(_percentile(query_times, 50), 2),
            "p95_ms": round(_percentile(query_times, 95), 2),
        },
        "cache": {
            "chunks": len(records),
            "cached": cached,
            "misses": len(records) - cached,
            "seconds_for_all_documents": round(cache_seconds, 3),
            "vectors_path": str(cache.vectors_path),
            "ids_path": str(cache.ids_path),
        },
        "model": {
            "id": settings.embedding_model,
            "device": settings.embedding_device,
            "batch_size": settings.embedding_batch_size,
            "dim": function.dim,
        },
    }
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
