"""Hybrid retrieval: BM25 + dense vectors + Reciprocal Rank Fusion.

Why two legs
------------
Chinese railway queries mix exact identifiers (``TB 10621``, ``CRTS III``,
``SIL4``) with paraphrases ("列车跑起来会不会撞到隧道壁"). BM25 wins on the
first kind, dense vectors on the second, and neither is reliable alone.

Why RRF
-------
BM25 scores and cosine similarities live on different scales, so a weighted
average needs per-corpus tuning. Reciprocal Rank Fusion only reads ranks:

    score(chunk) = sum(1 / (k + rank_i)) for every leg that returned it

which needs no score calibration and is the standard default for hybrid search.

Failure behaviour
-----------------
A transient dense-leg failure (for example an unavailable embedding gateway)
degrades to BM25 and reports ``vector_error`` in the trace instead of failing
the request. A query still gets an answer, and the degradation is visible
rather than silent. A persisted schema/logical-id mismatch is not a transient
vector fault: ``IndexMismatchError`` always propagates, including in vector-only,
reranked and trace retrieval, so corrupted rows never become a normal answer.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .reranker import HeuristicReranker, Reranker
from .query_understanding import (
    detect_clause_references,
    detect_standard_references,
    detect_table_references,
    expand_query_terms,
    metadata_intent,
    normalize_table_no,
    standard_affinity,
)
from .store import (
    ChunkRecord,
    ChromaStore,
    DenseIndexUnavailableError,
    IndexMismatchError,
    is_dense_reader_unavailable,
)
from .standard_ids import normalize as normalize_standard
from .structure import parent_context_from_metadata
from .text import tokenize

BM25_K1 = 1.5
BM25_B = 0.75
MODES = frozenset({"hybrid", "bm25", "vector"})


@dataclass(frozen=True)
class Bm25Index:
    """Pre-computed corpus statistics.

    Args:
        term_frequencies: Per-chunk token counts.
        document_lengths: Per-chunk token counts total.
        document_frequency: Number of chunks containing each token.
        average_length: Mean chunk length.
    """

    term_frequencies: tuple[Counter[str], ...]
    document_lengths: tuple[int, ...]
    document_frequency: dict[str, int]
    average_length: float


@dataclass(frozen=True)
class _CorpusView:
    """Immutable local view used by one retrieval for its whole read lifetime."""

    chunks: tuple[ChunkRecord, ...]
    chunk_by_id: dict[str, ChunkRecord]
    index: Bm25Index
    revision: Any
    store_snapshot: Any = None


def build_bm25_index(chunks: Sequence[ChunkRecord]) -> Bm25Index:
    """Build the BM25 statistics once per corpus version.

    Args:
        chunks: Corpus chunks.

    Returns:
        Bm25Index: Pre-computed statistics.
    """
    term_frequencies: list[Counter[str]] = []
    document_frequency: dict[str, int] = {}
    document_lengths: list[int] = []

    for chunk in chunks:
        tokens = tokenize(f"{chunk.content}\n{chunk.metadata.get('path', '')}")
        counts = Counter(tokens)
        term_frequencies.append(counts)
        document_lengths.append(len(tokens))
        for token in counts:
            document_frequency[token] = document_frequency.get(token, 0) + 1

    average = sum(document_lengths) / max(1, len(document_lengths))
    return Bm25Index(tuple(term_frequencies), tuple(document_lengths), document_frequency, average)


def bm25_rank(
    query: str,
    chunks: Sequence[ChunkRecord],
    index: Bm25Index,
    *,
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> list[tuple[float, ChunkRecord]]:
    """Rank chunks with Okapi BM25.

    Args:
        query: Query text.
        chunks: Corpus chunks (same order as the index).
        index: Pre-computed statistics.
        k1: Term-frequency saturation.
        b: Length-normalisation strength.

    Returns:
        list[tuple[float, ChunkRecord]]: Positive scores, descending.
    """
    if not query.strip() or not chunks:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    document_count = len(chunks)
    idf: dict[str, float] = {}
    for token in set(query_tokens):
        frequency = index.document_frequency.get(token, 0)
        if frequency:
            idf[token] = math.log(
                1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)
            )

    scored: list[tuple[float, ChunkRecord]] = []
    for position, chunk in enumerate(chunks):
        counts = index.term_frequencies[position]
        length = index.document_lengths[position]
        norm = k1 * (1.0 - b + b * length / max(1.0, index.average_length))
        score = 0.0
        for token in query_tokens:
            term_frequency = counts.get(token, 0)
            if not term_frequency:
                continue
            token_idf = idf.get(token)
            if token_idf is None:
                continue
            score += token_idf * (term_frequency * (k1 + 1.0)) / (term_frequency + norm)
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
    return scored


class HybridRetriever:
    """BM25 + dense retrieval with RRF fusion and optional reranking.

    Args:
        store: Knowledge store.
        rrf_k: RRF constant.
        candidate_pool: Fused candidates kept before reranking.
        default_mode: ``hybrid``, ``bm25`` or ``vector``.
        default_rerank: Whether fused results are reranked by default.
        reranker: Optional reranker override.
        query_expansion: Whether controlled alias expansion is enabled.
        logger: Optional logger.
    """

    def __init__(
        self,
        store: ChromaStore,
        *,
        rrf_k: int = 60,
        candidate_pool: int = 20,
        default_mode: str = "hybrid",
        default_rerank: bool = True,
        reranker: Optional[Reranker] = None,
        query_expansion: bool = True,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if default_mode not in MODES:
            raise ValueError(f"unknown retrieval mode: {default_mode!r}")
        self._store = store
        self._rrf_k = max(1, rrf_k)
        self._candidate_pool = max(1, candidate_pool)
        self._default_mode = default_mode
        self._default_rerank = default_rerank
        self._query_expansion = bool(query_expansion)
        self._reranker = reranker or HeuristicReranker()
        self._logger = logger or logging.getLogger(__name__)

        self._chunks: list[ChunkRecord] = []
        self._chunk_by_id: dict[str, ChunkRecord] = {}
        self._index: Optional[Bm25Index] = None
        self._corpus_size: Optional[int] = None
        self._corpus_revision: Any = None
        self._view: Optional[_CorpusView] = None
        self._lock = threading.RLock()

    # -- corpus -----------------------------------------------------------
    def _ensure_corpus(self) -> _CorpusView:
        """Return one immutable view, rebuilding when the persistent revision moves."""
        with self._lock:
            store_snapshot: Any = None
            snapshot_getter = getattr(self._store, "snapshot", None)
            if callable(snapshot_getter):
                store_snapshot = snapshot_getter()
                revision: Any = (
                    getattr(store_snapshot, "epoch", None),
                    getattr(store_snapshot, "revision", None),
                    getattr(store_snapshot, "dense_generation", 0),
                )
            else:
                revision_getter = getattr(self._store, "revision", None)
                if revision_getter is not None:
                    revision = (
                        getattr(self._store, "epoch", None),
                        revision_getter() if callable(revision_getter) else revision_getter,
                    )
                else:
                    revision = ("count", self._store.count())

            if self._view is not None and self._corpus_revision == revision:
                return self._view

            source_chunks = (
                store_snapshot.all_chunks()
                if store_snapshot is not None
                else self._store.all_chunks()
            )
            chunks = tuple(
                chunk
                for chunk in source_chunks
                if str(chunk.metadata.get("chunk_type") or "") != "clause_index"
            )
            chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
            index = build_bm25_index(chunks)
            size = (
                store_snapshot.count()
                if store_snapshot is not None and hasattr(store_snapshot, "count")
                else len(chunks)
            )
            view = _CorpusView(
                chunks=chunks,
                chunk_by_id=chunk_by_id,
                index=index,
                revision=revision,
                store_snapshot=store_snapshot,
            )
            # Publish all fields together under the lock. In-flight retrieve
            # calls continue using their already captured local view.
            self._chunks = chunks  # type: ignore[assignment]
            self._chunk_by_id = chunk_by_id
            self._index = index
            self._corpus_size = size
            self._corpus_revision = revision
            self._view = view
            self._logger.info("BM25 index built over %d chunks", len(chunks))
            return view

    def reload(self) -> None:
        """Invalidate the cache; existing in-flight views remain immutable."""
        with self._lock:
            self._index = None
            self._corpus_size = None
            self._corpus_revision = None
            self._chunks = []
            self._chunk_by_id = {}
            self._view = None

    def warmup(self) -> dict[str, Any]:
        """Build the BM25 index before the first request.

        Returns:
            dict[str, Any]: Corpus and configuration metadata.
        """
        self._ensure_corpus()
        return self.stats()

    # -- retrieval --------------------------------------------------------
    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: Optional[str] = None,
        rerank: Optional[bool] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve and fuse chunks.

        Args:
            query: User query.
            top_k: Number of chunks to return.
            mode: Retrieval mode override.
            rerank: Rerank override.

        Returns:
            list[dict[str, Any]]: Fused (and optionally reranked) results.

        Raises:
            ValueError: If the mode is unknown.
        """
        selected_mode = (mode or self._default_mode).lower()
        if selected_mode not in MODES:
            raise ValueError(f"unknown retrieval mode: {selected_mode!r}")
        should_rerank = self._default_rerank if rerank is None else rerank
        top_k = max(1, top_k)
        query_text = (query or "").strip()
        if not query_text:
            return []
        view = self._ensure_corpus()
        chunks = view.chunks
        index = view.index
        chunk_by_id = view.chunk_by_id
        store_snapshot = view.store_snapshot
        if not chunks:
            return []
        question_standards = detect_standard_references(query_text)
        clause_refs = detect_clause_references(query_text)
        table_refs = detect_table_references(query_text)
        expansion_terms = (
            expand_query_terms(query_text) if self._query_expansion else []
        )
        asks_metadata = metadata_intent(query_text)
        search_query = query_text
        if expansion_terms:
            search_query = f"{query_text} {' '.join(expansion_terms)}"
        standard_scope = self._standard_scope(question_standards, chunks)

        # Both legs must retrieve at least the candidate pool, otherwise a
        # small top_k would starve the fusion (RRF over one vector hit is not
        # the same ranking as RRF over twenty).
        leg_k = max(top_k, self._candidate_pool) if selected_mode == "hybrid" else top_k
        pool = self._candidate_pool if (should_rerank and selected_mode == "hybrid") else top_k

        bm25_ranked: list[tuple[float, ChunkRecord]] = []
        if selected_mode != "vector":
            bm25_ranked = bm25_rank(search_query, chunks, index)
            if standard_scope is not None:
                bm25_ranked = [
                    item for item in bm25_ranked if item[1].chunk_id in standard_scope
                ]

        vector_hits: list[tuple[float, str]] = []
        vector_error: Optional[str] = None
        if selected_mode != "bm25":
            try:
                vector_k = max(leg_k, 100) if standard_scope is not None else leg_k
                hits = (
                    store_snapshot.vector_search(search_query, vector_k)
                    if store_snapshot is not None
                    else self._store.vector_search(search_query, vector_k)
                )
                if standard_scope is not None:
                    hits = [hit for hit in hits if hit.chunk_id in standard_scope]
                vector_hits = [(hit.score, hit.chunk_id) for hit in hits]
            except DenseIndexUnavailableError:
                # The persistent dense reader failed and bounded native
                # reopen attempts did not recover it.  BM25 must not stand in
                # for the requested dense leg and look like a normal answer.
                raise
            except IndexMismatchError:
                # Schema/logical-id corruption is not a transient dense-backend
                # failure and must never be downgraded to BM25 or an empty
                # vector-only result.
                raise
            except Exception as exc:  # noqa: BLE001 - degrade to BM25
                if is_dense_reader_unavailable(exc):
                    raise DenseIndexUnavailableError(
                        "the persistent dense reader is unavailable; refusing BM25 fallback"
                    ) from exc
                vector_error = str(exc)
                self._logger.warning(
                    "Dense retrieval unavailable, using BM25 only (dense_degraded=true): %s",
                    exc,
                )

        bm25_ranks = {
            chunk.chunk_id: rank for rank, (_score, chunk) in enumerate(bm25_ranked, start=1)
        }
        vector_ranks = {
            chunk_id: rank for rank, (_score, chunk_id) in enumerate(vector_hits, start=1)
        }
        bm25_score = {chunk.chunk_id: score for score, chunk in bm25_ranked}
        vector_score = {chunk_id: score for score, chunk_id in vector_hits}
        clause_candidates = (
            self._clause_candidates(clause_refs, question_standards, chunks)
            if clause_refs
            else []
        )
        table_candidates = (
            self._table_candidates(table_refs, question_standards, chunks)
            if table_refs
            else []
        )
        fused_scores: dict[str, float] = {}

        if selected_mode == "bm25":
            ordered = [(score, chunk) for score, chunk in bm25_ranked[:pool]]
        elif selected_mode == "vector":
            ordered = [
                (score, chunk_by_id[chunk_id])
                for score, chunk_id in vector_hits
                if chunk_id in chunk_by_id
            ]
        else:
            fused: dict[str, float] = {}
            for chunk_id, rank in bm25_ranks.items():
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (self._rrf_k + rank)
            for chunk_id, rank in vector_ranks.items():
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (self._rrf_k + rank)
            ordered = [
                (fused[chunk_id], chunk_by_id[chunk_id])
                for chunk_id in sorted(fused)
                if chunk_id in chunk_by_id
            ]
            ordered.sort(key=lambda item: (-item[0], item[1].chunk_id))
            ordered = ordered[:pool]
            fused_scores = fused

        extra_candidates = clause_candidates + table_candidates
        if extra_candidates:
            ordered = self._append_missing_candidates(
                ordered, extra_candidates, fused_scores
            )

        if not ordered:
            return []

        results = self._to_results(
            ordered,
            mode=selected_mode,
            bm25_rank=bm25_ranks,
            vector_rank=vector_ranks,
            bm25_score=bm25_score,
            vector_score=vector_score,
            vector_error=vector_error,
        )
        if asks_metadata and question_standards:
            results = self._apply_cover_metadata_boost(results)
        if question_standards:
            results = self._apply_standard_affinity(results, question_standards)

        if should_rerank and selected_mode == "hybrid" and len(results) > 1:
            results = self._reranker.rerank(search_query, results, top_k=len(results))
            raw_scores = [float(item.get("rerank_score") or 0.0) for item in results]
            low = min(raw_scores)
            high = max(raw_scores)
            span = high - low
            for item, raw in zip(results, raw_scores):
                normalized = 0.99 if span <= 1e-9 else (raw - low) / span * 0.99
                item["score"] = round(max(0.0, min(0.99, normalized)), 4)

        return results[:top_k]

    def _clause_candidates(
        self,
        clause_refs: Sequence[str],
        references: Sequence[Any],
        chunks: Sequence[ChunkRecord],
    ) -> list[ChunkRecord]:
        """Return chunks whose clause exactly equals an explicit query clause."""
        if not clause_refs:
            return []
        wanted = {ref.canonical for ref in references}
        candidates: list[ChunkRecord] = []
        for chunk in chunks:
            clause = str(chunk.metadata.get("clause") or "")
            if clause not in clause_refs:
                continue
            if wanted:
                actual = normalize_standard(
                    str(chunk.metadata.get("standard_no") or "")
                )
                if actual not in wanted:
                    continue
            candidates.append(chunk)
        return candidates

    def _table_candidates(
        self,
        table_refs: Sequence[str],
        references: Sequence[Any],
        chunks: Sequence[ChunkRecord],
    ) -> list[ChunkRecord]:
        """Return chunks whose table number matches an explicit query table."""
        if not table_refs:
            return []
        wanted = {ref.canonical for ref in references}
        normalized_refs = {normalize_table_no(ref) for ref in table_refs}
        candidates: list[ChunkRecord] = []
        for chunk in chunks:
            table_no = normalize_table_no(chunk.metadata.get("table_no") or "")
            if not table_no or table_no not in normalized_refs:
                continue
            if wanted:
                actual = normalize_standard(
                    str(chunk.metadata.get("standard_no") or "")
                )
                if actual not in wanted:
                    continue
            candidates.append(chunk)
        return candidates

    @staticmethod
    def _append_missing_candidates(
        ordered: list[tuple[float, ChunkRecord]],
        candidates: Sequence[ChunkRecord],
        fused_scores: dict[str, float],
    ) -> list[tuple[float, ChunkRecord]]:
        """Keep exact clause/table chunks in the pool even if fusion missed them."""
        present = {chunk.chunk_id for _score, chunk in ordered}
        for chunk in candidates:
            if chunk.chunk_id in present:
                continue
            ordered.append((fused_scores.get(chunk.chunk_id, 0.0), chunk))
        return ordered

    def _standard_scope(
        self, references: Sequence[Any], chunks: Sequence[ChunkRecord]
    ) -> Optional[set[str]]:
        """Return chunk ids when the query names a standard by its title.

        Numeric standard references keep the normal hybrid candidate pool and
        are handled by the boost/penalty affinity.  Title references (for
        example ``铁路信号设计规范`` vs ``铁路通信设计规范``) are much more
        prone to cross-standard contamination, so the candidate scope is
        narrowed to the named standard(s) before fusion.
        """
        if not references or not any(ref.via_title for ref in references):
            return None
        wanted = {ref.canonical for ref in references}
        scope: set[str] = set()
        for chunk in chunks:
            actual = normalize_standard(
                str(chunk.metadata.get("standard_no") or "")
            )
            if actual and actual in wanted:
                scope.add(chunk.chunk_id)
        return scope or None

    @staticmethod
    def _apply_cover_metadata_boost(
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Prefer the structured cover chunk for metadata questions."""
        if not results:
            return results
        for item in results:
            metadata = dict(item.get("metadata") or {})
            if str(metadata.get("chunk_type") or "") == "cover":
                item["score"] = round(float(item.get("score") or 0.0) * 1.5, 4)
                item["metadata_boost"] = "cover"
        results.sort(
            key=lambda item: (-float(item.get("score") or 0.0), str(item.get("id")))
        )
        return results

    @staticmethod
    def _apply_standard_affinity(
        results: list[dict[str, Any]],
        references: Sequence[Any],
    ) -> list[dict[str, Any]]:
        """Boost the named standard and down-weight same-family cross-talk.

        This is a query-understanding filter, not a learned reranker.  The
        resulting scores are re-normalised to the public 0–0.99 range.
        """
        if not results:
            return results
        for item in results:
            metadata = dict(item.get("metadata") or {})
            factor, reason = standard_affinity(
                references, metadata.get("standard_no")
            )
            item["standard_affinity"] = factor
            item["standard_affinity_reason"] = reason
            item["score"] = round(
                max(0.0, float(item.get("score") or 0.0) * factor), 4
            )
        best = max(float(item.get("score") or 0.0) for item in results)
        if best > 0.99:
            for item in results:
                item["score"] = round(float(item.get("score") or 0.0) / best * 0.99, 4)
        results.sort(key=lambda item: (-float(item.get("score") or 0.0), str(item.get("id"))))
        return results

    def _to_results(
        self,
        ordered: Sequence[tuple[float, ChunkRecord]],
        *,
        mode: str,
        bm25_rank: dict[str, int],
        vector_rank: dict[str, int],
        bm25_score: dict[str, float],
        vector_score: dict[str, float],
        vector_error: Optional[str],
    ) -> list[dict[str, Any]]:
        """Convert ranked chunks into the public result shape.

        Args:
            ordered: (raw score, chunk) pairs.
            mode: Retrieval mode used.
            bm25_rank: BM25 rank per chunk id.
            vector_rank: Dense rank per chunk id.
            bm25_score: BM25 score per chunk id.
            vector_score: Dense score per chunk id.
            vector_error: Dense-leg failure message, if any.

        Returns:
            list[dict[str, Any]]: Result dictionaries.
        """
        top_score = ordered[0][0] or 1.0
        results: list[dict[str, Any]] = []
        for raw_score, chunk in ordered:
            path = str(chunk.metadata.get("path") or "")
            results.append(
                {
                    "id": chunk.chunk_id,
                    "content": chunk.content,
                    "path": path,
                    "source": str(chunk.metadata.get("source") or ""),
                    "metadata": dict(chunk.metadata),
                    "parent_context": parent_context_from_metadata(
                        dict(chunk.metadata)
                    ),
                    "score": round(min(0.99, raw_score / top_score * 0.99), 4),
                    "rrf_score": round(raw_score, 6),
                    "bm25_rank": bm25_rank.get(chunk.chunk_id),
                    "vector_rank": vector_rank.get(chunk.chunk_id),
                    "bm25_score": round(bm25_score.get(chunk.chunk_id, 0.0), 4),
                    "vector_score": round(vector_score.get(chunk.chunk_id, 0.0), 4),
                    "retrieval_mode": mode,
                    "vector_error": vector_error,
                    "dense_degraded": vector_error is not None,
                }
            )
        return results

    # -- observability ----------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """Return corpus and configuration metadata.

        Returns:
            dict[str, Any]: Index statistics.
        """
        view = self._ensure_corpus()
        return {
            **self._store.stats(),
            "sources": len({chunk.metadata.get("source") for chunk in view.chunks}),
            "rrf_k": self._rrf_k,
            "candidate_pool": self._candidate_pool,
            "default_mode": self._default_mode,
            "default_rerank": self._default_rerank,
            "reranker": self._reranker.name,
            "query_expansion": self._query_expansion,
        }

    def retrieve_with_trace(self, query: str, *, top_k: int = 3) -> dict[str, Any]:
        """Run the four ablation configurations for one query.

        Args:
            query: User query.
            top_k: Number of results per configuration.

        Returns:
            dict[str, Any]: Results and latency per configuration.
        """
        configurations = (
            ("hybrid_rerank", "hybrid", True),
            ("hybrid", "hybrid", False),
            ("bm25", "bm25", False),
            ("vector", "vector", False),
        )
        results: dict[str, Any] = {}
        for name, mode, rerank in configurations:
            started = time.perf_counter()
            items = self.retrieve(query, top_k=top_k, mode=mode, rerank=rerank)
            results[name] = {
                "mode": mode,
                "rerank": rerank,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "results": items,
            }
        return {"query": query, "corpus": self.stats(), "runs": results}
