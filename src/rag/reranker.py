"""Heuristic reranking for fused retrieval results.

RRF only reads ranks, so two chunks with the same fused score are ordered by
whichever leg saw them first. The reranker reads the actual text and the
section path, which matters for standards: a query mentioning ``TB 10621`` or
"最小曲线半径" should prefer the section whose heading carries that clause,
even when the dense leg ranked a generic chapter first.

The reranker is deterministic and dependency-free on purpose: it runs in CI and
in the offline demo, and its weights can be reviewed like any other policy.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Protocol, Sequence

from ..config import Settings
from .embeddings import ensure_model_dir
from .query_understanding import (
    detect_clause_references,
    detect_table_references,
    normalize_table_no,
)
from .text import coverage, normalize_text, query_terms

_STANDARD_ID_RE = re.compile(
    r"(?:GB/T|GB|TB/T|TB|ISO|IEC|UIC|EN)\s*/?\s*\d+(?:\.\d+)?",
    re.IGNORECASE,
)
_LIMIT_INTENT_RE = re.compile(r"限值|安全|要求|规定|允许|最大|最小|阈值|超标|合规|冲突|风险")


class Reranker(Protocol):
    """Protocol implemented by rerankers."""

    name: str

    def rerank(
        self, query: str, candidates: Sequence[dict[str, Any]], *, top_k: int
    ) -> list[dict[str, Any]]:
        """Reorder candidates for a query."""
        ...


def _standard_ids(text: str) -> set[str]:
    """Extract normalised standard ids (``TB 10621`` and ``TB10621`` match).

    Args:
        text: Query or document text.

    Returns:
        set[str]: Compact ids without spaces or slashes.
    """
    return {
        re.sub(r"[\s/]+", "", match.upper())
        for match in _STANDARD_ID_RE.findall(normalize_text(text))
    }


class HeuristicReranker:
    """Deterministic content-aware reranker.

    Args:
        base_weight: Weight of the fused retrieval score.
        coverage_weight: Weight of query-term coverage in the chunk.
        path_weight: Bonus when a query term appears in the section path.
        standard_id_weight: Bonus when a standard id mentioned in the query
            appears in the chunk or its path.
        limit_intent_weight: Bonus for limit/safety sections when the query
            asks about a requirement or a limit.
        length_penalty: Penalty applied to very short or very long chunks.
    """

    name = "heuristic"

    def __init__(
        self,
        *,
        base_weight: float = 1.0,
        coverage_weight: float = 0.8,
        path_weight: float = 0.25,
        standard_id_weight: float = 0.45,
        limit_intent_weight: float = 0.15,
        clause_ref_weight: float = 0.55,
        table_ref_weight: float = 0.55,
        length_penalty: float = 0.05,
    ) -> None:
        self.base_weight = base_weight
        self.coverage_weight = coverage_weight
        self.path_weight = path_weight
        self.standard_id_weight = standard_id_weight
        self.limit_intent_weight = limit_intent_weight
        self.clause_ref_weight = clause_ref_weight
        self.table_ref_weight = table_ref_weight
        self.length_penalty = length_penalty

    def rerank(
        self, query: str, candidates: Sequence[dict[str, Any]], *, top_k: int
    ) -> list[dict[str, Any]]:
        """Rescore candidates and return the best ``top_k``.

        Args:
            query: User query.
            candidates: Fused candidates carrying ``content``, ``path`` and ``score``.
            top_k: Number of results to return.

        Returns:
            list[dict[str, Any]]: Candidates ordered by ``rerank_score``.
        """
        if not candidates:
            return []

        terms = query_terms(query)
        query_ids = _standard_ids(query)
        limit_intent = bool(_LIMIT_INTENT_RE.search(query))
        clause_refs = set(detect_clause_references(query))
        table_refs = {normalize_table_no(ref) for ref in detect_table_references(query)}
        rescored: list[dict[str, Any]] = []

        for item in candidates:
            content = str(item.get("content") or "")
            path = str(item.get("path") or item.get("title") or "")
            haystack = f"{path}\n{content}"
            base = float(item.get("score") or 0.0)

            term_coverage = coverage(terms, haystack)
            path_bonus = self.path_weight if path and coverage(terms, path) > 0 else 0.0
            document_ids = _standard_ids(haystack)
            id_bonus = (
                self.standard_id_weight
                if query_ids and document_ids.intersection(query_ids)
                else 0.0
            )
            intent_bonus = (
                self.limit_intent_weight
                if limit_intent and _LIMIT_INTENT_RE.search(haystack)
                else 0.0
            )
            metadata = dict(item.get("metadata") or {})
            clause_bonus = (
                self.clause_ref_weight
                if str(metadata.get("clause") or "") in clause_refs
                else 0.0
            )
            table_bonus = (
                self.table_ref_weight
                if normalize_table_no(metadata.get("table_no") or "") in table_refs
                else 0.0
            )
            length = len(content)
            penalty = self.length_penalty if length < 120 or length > 900 else 0.0

            score = (
                self.base_weight * base
                + self.coverage_weight * term_coverage
                + path_bonus
                + id_bonus
                + intent_bonus
                + clause_bonus
                + table_bonus
                - penalty
            )
            enriched = dict(item)
            enriched["rerank_score"] = round(score, 4)
            enriched["query_coverage"] = round(term_coverage, 3)
            enriched["reranker"] = self.name
            rescored.append(enriched)

        rescored.sort(key=lambda item: item["rerank_score"], reverse=True)
        return rescored[: max(1, top_k)]


def _load_cross_encoder(model_path: str, device: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "RERANKER=bge requires sentence-transformers; "
            "install it with `pip install sentence-transformers`"
        ) from exc
    return CrossEncoder(str(model_path), device=device)


class BgeReranker:
    """Cross-encoder reranker backed by ``BAAI/bge-reranker-base``.

    The model returns raw logits; only their ordering matters.  The retriever
    performs a stable min-max normalisation to the public 0-0.99 score range.
    """

    name = "bge"

    def __init__(
        self,
        *,
        model: str = "BAAI/bge-reranker-base",
        model_path: str | None = None,
        device: str = "cpu",
        batch_size: int = 16,
        encoder: Any = None,
        quiet: bool = False,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        self._model_id = model
        self._device = device or "cpu"
        self._batch_size = max(1, int(batch_size))
        if encoder is None:
            resolved = model_path or str(ensure_model_dir(model, quiet=quiet))
            encoder = _load_cross_encoder(resolved, self._device)
        self._encoder = encoder
        if not quiet:
            logging.getLogger(__name__).info(
                "Reranker backend: bge:%s (device=%s)", self._model_id, self._device
            )

    @property
    def model(self) -> str:
        """Cross-encoder model id."""
        return self._model_id

    def rerank(
        self, query: str, candidates: Sequence[dict[str, Any]], *, top_k: int
    ) -> list[dict[str, Any]]:
        """Score ``(query, chunk)`` pairs and return the best ``top_k``."""
        if not candidates:
            return []
        pairs = [
            (query, f"{item.get('path') or ''}\n{item.get('content') or ''}")
            for item in candidates
        ]
        raw_scores = self._encoder.predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        values = [float(value) for value in raw_scores]
        order = sorted(
            range(len(candidates)),
            key=lambda index: (-values[index], index),
        )
        ranked: list[dict[str, Any]] = []
        for index in order:
            enriched = dict(candidates[index])
            enriched["rerank_score"] = round(values[index], 4)
            enriched["reranker"] = self.name
            ranked.append(enriched)
        return ranked[: max(1, top_k)]


def build_reranker(
    settings: Settings,
    *,
    logger: logging.Logger | None = None,
) -> Any:
    """Build the configured reranker, falling back to heuristic on failure."""
    log = logger or logging.getLogger(__name__)
    selected = str(getattr(settings, "reranker", "heuristic") or "heuristic").lower()
    if selected == "bge":
        try:
            return BgeReranker(
                model=settings.reranker_model,
                device=settings.reranker_device,
            )
        except Exception as exc:  # noqa: BLE001 - heuristic is the offline fallback
            log.warning(
                "BGE reranker failed to load (%s); falling back to heuristic reranker",
                exc,
            )
    return HeuristicReranker()
