"""Chroma persistence layer for the knowledge base.

This module is the single place that talks to ChromaDB. It owns three
responsibilities and nothing else:

* write parsed chunks with deterministic ids (re-ingesting a file is idempotent);
* expose the whole corpus so BM25 can index it;
* run vector queries for the dense retrieval leg.

Keeping it separate from parsing and from the retriever is what makes the
hybrid retrieval testable with a fake store and keeps Chroma from leaking into
graph code.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence

import chromadb
from chromadb.config import Settings as ChromaClientSettings

from ..config import Settings
from .embeddings import (
    build_embedding_function,
    build_embedding_input,
    describe_embedding,
    embed_documents_with_cache,
)

logger = logging.getLogger(__name__)

_UPSERT_BATCH_SIZE = 256
_READ_PAGE_SIZE = 500
# HNSW is approximate and multi-threaded.  For this corpus (~2.3k chunks) a
# high search_ef with one search thread gives stable, effectively exhaustive
# results, which keeps before/after evaluation numbers comparable.
HNSW_SEARCH_EF = 2000
HNSW_CONSTRUCTION_EF = 200
HNSW_NUM_THREADS = 1
HNSW_M = 16


class IndexMismatchError(RuntimeError):
    """Raised when the persisted index cannot serve the current embedding backend."""


class TextChunkLike(Protocol):
    """Minimal shape required to index a chunk (structurally typed)."""

    content: str
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ChunkRecord:
    """A stored corpus chunk.

    Args:
        chunk_id: Stable id derived from source, path and content.
        content: Chunk text.
        metadata: Flat scalar metadata (source, path, part, ...).
    """

    chunk_id: str
    content: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    content_original: str = ""


@dataclass(frozen=True)
class VectorHit:
    """One dense-retrieval hit.

    Args:
        chunk_id: Stable chunk id.
        distance: Raw Chroma distance (squared L2 for normalised vectors).
        score: Cosine-like similarity in ``[-1, 1]``.
    """

    chunk_id: str
    distance: float
    score: float


def _clean_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only scalar values that Chroma accepts.

    Args:
        metadata: Arbitrary metadata.

    Returns:
        dict[str, Any]: Filtered metadata.
    """
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[str(key)] = value
        else:
            cleaned[str(key)] = str(value)
    return cleaned


def _chunk_id(chunk: TextChunkLike) -> str:
    """Build a deterministic chunk id from the content SHA1.

    The ingestion requirement is content-addressed ids: re-ingesting the same
    passage must not create a duplicate, regardless of source file order.

    Args:
        chunk: Parsed chunk.

    Returns:
        str: Lower-case SHA1 of the stripped chunk content.
    """
    return hashlib.sha1((chunk.content or "").strip().encode("utf-8")).hexdigest()


class ChromaStore:
    """Chroma-backed knowledge store.

    Args:
        settings: Runtime settings.
        embedding_function: Optional embedding function override (tests, CLI).
        persist_dir: Optional index directory override.
        logger: Optional logger.
    """

    def __init__(
        self,
        settings: Settings,
        embedding_function: Optional[Any] = None,
        persist_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        collection_name: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger(__name__)
        self._persist_dir = persist_dir or settings.chroma_persist_dir
        self._embedding = embedding_function or build_embedding_function(settings)
        self._collection_name = collection_name or settings.collection_name
        self._client = client or chromadb.PersistentClient(
            path=self._persist_dir,
            settings=ChromaClientSettings(anonymized_telemetry=False),
        )
        self._collection = self._open_collection()
        self._clause_index_count_cache: Optional[int] = None

    # -- collection management -------------------------------------------
    def _open_collection(self) -> Any:
        """Open or create the collection with a compatible embedding function.

        Returns:
            Any: Chroma collection.

        Raises:
            IndexMismatchError: If the index was built with another backend.
        """
        metadata = {
            "embedding_backend": str(getattr(self._embedding, "name")()),
            "embedding_dim": int(getattr(self._embedding, "dim", 0) or 0),
            "contextual_chunk": bool(self._settings.contextual_chunk),
            "hnsw:space": "l2",
            "hnsw:M": HNSW_M,
            "hnsw:construction_ef": HNSW_CONSTRUCTION_EF,
            "hnsw:search_ef": HNSW_SEARCH_EF,
            "hnsw:num_threads": HNSW_NUM_THREADS,
        }
        collection = self._client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=self._embedding,
            metadata=metadata,
        )
        stored = collection.metadata or {}
        stored_backend = str(stored.get("embedding_backend") or "")
        stored_dim = int(stored.get("embedding_dim") or 0)
        current_backend = metadata["embedding_backend"]
        current_dim = metadata["embedding_dim"]
        stored_contextual = bool(stored.get("contextual_chunk", False))
        current_contextual = metadata["contextual_chunk"]
        if stored_backend and stored_backend != current_backend:
            raise IndexMismatchError(
                f"collection {self._collection_name!r} was built with {stored_backend!r} "
                f"but the current backend is {current_backend!r}; re-ingest with "
                "`python -m src.main ingest --file <path> --reset`"
            )
        if stored.get("contextual_chunk") is not None and stored_contextual != current_contextual:
            raise IndexMismatchError(
                f"collection {self._collection_name!r} was built with "
                f"contextual_chunk={stored_contextual} but the current setting is "
                f"{current_contextual}; re-ingest with --reset or use a separate collection"
            )
        if stored_dim and current_dim and stored_dim != current_dim:
            raise IndexMismatchError(
                f"collection {self._collection_name!r} stores {stored_dim}-dim vectors "
                f"but the current backend produces {current_dim}-dim; re-ingest with --reset"
            )
        return collection

    def reset(self) -> None:
        """Delete and recreate the collection (used by ``ingest --reset``)."""
        try:
            self._client.delete_collection(self._collection_name)
        except Exception:  # noqa: BLE001 - missing collection is fine
            pass
        self._collection = self._open_collection()
        self._clause_index_count_cache = None

    @property
    def collection_name(self) -> str:
        """Name of the underlying Chroma collection."""
        return self._collection_name

    @property
    def persist_dir(self) -> str:
        """Directory holding the persisted index."""
        return self._persist_dir

    def _clause_index_count(self) -> int:
        if self._clause_index_count_cache is None:
            page = self._collection.get(
                where={"chunk_type": "clause_index"},
                include=[],
            )
            self._clause_index_count_cache = len(page.get("ids") or [])
        return self._clause_index_count_cache

    def count(self, *, include_clause_index: bool = False) -> int:
        """Return the number of retrievable chunks.

        ``clause_index`` appendices are provenance material for the
        clause-number -> page route; they are excluded from evidence counts by
        default, just like tier D.
        """
        raw = int(self._collection.count())
        if include_clause_index:
            return raw
        return max(0, raw - self._clause_index_count())

    # -- writes -----------------------------------------------------------
    def add_chunks(self, chunks: Iterable[TextChunkLike], source_name: str) -> int:
        """Upsert parsed chunks under deterministic ids.

        Args:
            chunks: Parsed chunks (content + metadata).
            source_name: Source file name stored in metadata.

        Returns:
            int: Number of chunks written.
        """
        documents: list[str] = []
        embedding_texts: list[str] = []
        corpus_versions: list[str] = []
        metadatas: list[dict[str, Any]] = []
        ids: list[str] = []
        seen: set[str] = set()

        for chunk in chunks:
            content = (chunk.content or "").strip()
            if not content:
                continue
            chunk_id = _chunk_id(chunk)
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            raw_metadata = {**dict(chunk.metadata), "source": source_name}
            embedding_text, prefix = build_embedding_input(
                content,
                raw_metadata,
                contextual=bool(self._settings.contextual_chunk),
            )
            if self._settings.contextual_chunk:
                raw_metadata["embed_prefix"] = prefix
            metadata = _clean_metadata(raw_metadata)
            metadata.setdefault("source", source_name)
            documents.append(content)
            embedding_texts.append(embedding_text)
            corpus_versions.append(
                str(
                    metadata.get("corpus_version")
                    or self._settings.corpus_version
                    or "unknown"
                )
            )
            metadatas.append(metadata)
            ids.append(chunk_id)

        if not documents:
            return 0

        # Replace this source atomically at the chunk level: re-ingesting an
        # updated standard must not leave stale chunks behind.
        try:
            self._collection.delete(where={"source": source_name})
        except Exception as exc:  # noqa: BLE001 - empty/new collection
            self._logger.debug("No previous chunks to replace for %s: %s", source_name, exc)

        vectors = embed_documents_with_cache(
            self._embedding,
            embedding_texts,
            ids,
            corpus_versions,
            cache_root=self._settings.embedding_cache_dir,
            contextual=bool(self._settings.contextual_chunk),
            logger_override=self._logger,
        )

        for start in range(0, len(documents), _UPSERT_BATCH_SIZE):
            end = start + _UPSERT_BATCH_SIZE
            self._collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                embeddings=vectors[start:end],
            )
        self._clause_index_count_cache = None
        self._logger.info("Upserted %d chunks from %s", len(documents), source_name)
        return len(documents)

    # -- reads ------------------------------------------------------------
    def all_chunks(
        self,
        *,
        include_clause_index: bool = False,
        include_original: bool = False,
    ) -> list[ChunkRecord]:
        """Read the whole corpus, ordered by chunk id.

        Args:
            include_clause_index: Include the clause-number index appendix.
            include_original: Populate ``content_original`` from the stored
                provenance field when the chunk was OCR-corrected.

        Returns:
            list[ChunkRecord]: Stored chunks.
        """
        records: list[ChunkRecord] = []
        offset = 0
        while True:
            page = self._collection.get(
                limit=_READ_PAGE_SIZE,
                offset=offset,
                include=["documents", "metadatas"],
            )
            ids: Sequence[str] = page.get("ids") or []
            if not ids:
                break
            documents: Sequence[Optional[str]] = page.get("documents") or [None] * len(ids)
            metadatas: Sequence[Optional[Mapping[str, Any]]] = page.get("metadatas") or [None] * len(ids)
            for chunk_id, document, metadata in zip(ids, documents, metadatas):
                record_metadata = dict(metadata or {})
                if (
                    not include_clause_index
                    and str(record_metadata.get("chunk_type") or "") == "clause_index"
                ):
                    continue
                records.append(
                    ChunkRecord(
                        chunk_id=str(chunk_id),
                        content=str(document or ""),
                        metadata=record_metadata,
                        content_original=(
                            str(record_metadata.get("content_original") or "")
                            if include_original
                            else ""
                        ),
                    )
                )
            offset += len(ids)
            if len(ids) < _READ_PAGE_SIZE:
                break
        records.sort(key=lambda record: record.chunk_id)
        return records

    def clause_index_chunks(self) -> list[ChunkRecord]:
        """Return only the ``clause_index`` appendix chunks."""
        return [
            record
            for record in self.all_chunks(include_clause_index=True)
            if str(record.metadata.get("chunk_type") or "") == "clause_index"
        ]

    def vector_search(self, query: str, k: int) -> list[VectorHit]:
        """Run a dense query and convert distances to similarities.

        Chroma's default space is squared L2; with unit-length vectors
        ``distance == 2 - 2 * cosine``, so ``1 - distance / 2`` recovers the
        cosine similarity without depending on the collection configuration.

        Args:
            query: Query text.
            k: Number of neighbours.

        Returns:
            list[VectorHit]: Hits ordered by similarity.

        Raises:
            IndexMismatchError: If the persisted dimension differs from the backend.
        """
        if not query.strip() or k < 1 or self.count() == 0:
            return []
        try:
            result = self._collection.query(
                query_texts=[query],
                n_results=max(1, k),
                include=["documents", "metadatas", "distances"],
                where={"chunk_type": {"$ne": "clause_index"}},
            )
        except Exception as exc:  # noqa: BLE001 - Chroma raises several types
            message = str(exc).lower()
            if "dimension" in message:
                raise IndexMismatchError(
                    "index dimension does not match the embedding backend; "
                    "re-ingest with `python -m src.main ingest --file <path> --reset`"
                ) from exc
            raise

        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits: list[VectorHit] = []
        for chunk_id, distance in zip(ids, distances):
            distance_value = float(distance)
            score = max(-1.0, min(1.0, 1.0 - distance_value / 2.0))
            hits.append(VectorHit(chunk_id=str(chunk_id), distance=distance_value, score=score))
        return hits

    def stats(self) -> dict[str, Any]:
        """Return index metadata for ``/healthz`` and the evaluation report.

        Returns:
            dict[str, Any]: Collection name, chunk count and embedding backend.
        """
        return {
            "collection": self._collection_name,
            "chunks": self.count(),
            "clause_index_chunks": len(self.clause_index_chunks()),
            "persist_dir": self._persist_dir,
            "embedding": describe_embedding(self._embedding),
        }

    def prune_older_versions(self, corpus_version: str) -> int:
        """Delete chunks that do not belong to ``corpus_version``.

        New chunks are upserted first by the caller and only then are stale
        versions removed, so a failed write leaves the previous version usable.

        Args:
            corpus_version: Version that must survive.

        Returns:
            int: Number of stale chunk ids deleted.
        """
        stale = [
            record.chunk_id
            for record in self.all_chunks()
            if str(record.metadata.get("corpus_version") or "") != corpus_version
        ]
        if stale:
            self._collection.delete(ids=stale)
            self._clause_index_count_cache = None
            self._logger.info(
                "Removed %d stale chunks from collection %s", len(stale), self._collection_name
            )
        return len(stale)

    @property
    def client(self) -> Any:
        """Underlying Chroma client (shared by the tiered facade)."""
        return self._client


class TieredCorpusStore:
    """Facade over A/B/C/D collections plus the legacy collection.

    Retrieval only sees the evidence tiers (A, B, C) and the legacy collection
    used by the pre-Phase-1 ingestion path.  Tier D (``aux``) is deliberately
    invisible to ``count``, ``all_chunks`` and ``vector_search``; it can still be
    inspected with ``aux_chunks`` / ``all_chunks(include_aux=True)`` for
    comparison experiments.  ``chunk_type=clause_index`` appendices are
    excluded the same way; use ``clause_index_chunks()`` for clause -> page
    routing.
    """

    _TIERS = ("A", "B", "C", "D")
    _EVIDENCE = ("A", "B", "C", "legacy")

    def __init__(
        self,
        settings: Settings,
        *,
        embedding_function: Optional[Any] = None,
        persist_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger(__name__)
        self._persist_dir = persist_dir or settings.chroma_persist_dir
        self._embedding = embedding_function or build_embedding_function(settings)
        self._client = chromadb.PersistentClient(
            path=self._persist_dir,
            settings=ChromaClientSettings(anonymized_telemetry=False),
        )
        names = {
            "A": settings.standards_full_collection,
            "B": settings.amendments_collection,
            "C": settings.catalog_collection,
            "D": settings.aux_collection,
            "legacy": settings.collection_name,
        }
        self._stores: dict[str, ChromaStore] = {
            tier: ChromaStore(
                settings,
                embedding_function=self._embedding,
                persist_dir=self._persist_dir,
                logger=self._logger,
                collection_name=name,
                client=self._client,
            )
            for tier, name in names.items()
        }
        self._names = names

    @property
    def collection_name(self) -> str:
        """Human-readable label for the facade."""
        return "tiered"

    @property
    def persist_dir(self) -> str:
        """Directory holding the persistent collections."""
        return self._persist_dir

    @property
    def collection_names(self) -> dict[str, str]:
        """Mapping of tier label to Chroma collection name."""
        return dict(self._names)

    def _target(self, tier: Any) -> str:
        value = str(tier or "").upper()
        if value in self._TIERS:
            return value
        return "legacy"

    def reset(self) -> None:
        """Delete and recreate every managed collection (used by --reset)."""
        for store in self._stores.values():
            store.reset()

    def count(self) -> int:
        """Return the evidence chunk count (D is excluded)."""
        return sum(self._stores[tier].count() for tier in self._EVIDENCE)

    def clause_index_count(self) -> int:
        """Return the number of clause-index appendix chunks."""
        return sum(
            len(self._stores[tier].clause_index_chunks())
            for tier in (*self._EVIDENCE, "D")
        )

    def aux_count(self) -> int:
        """Return the number of chunks stored in the D-tier aux collection."""
        return self._stores["D"].count()

    def add_chunks(self, chunks: Iterable[TextChunkLike], source_name: str) -> int:
        """Route chunks to their tier collection and upsert them.

        Args:
            chunks: Parsed chunks with a ``tier`` metadata value.
            source_name: Source file name stored as metadata.

        Returns:
            int: Total chunks written across tiers.
        """
        grouped: dict[str, list[TextChunkLike]] = {}
        for chunk in chunks:
            target = self._target(chunk.metadata.get("tier"))
            grouped.setdefault(target, []).append(chunk)
        total = 0
        for target, items in grouped.items():
            total += self._stores[target].add_chunks(items, source_name=source_name)
        return total

    def replace_version(
        self,
        chunks: Iterable[TextChunkLike],
        corpus_version: str,
        tiers: Optional[Iterable[str]] = None,
    ) -> int:
        """Upsert a corpus batch, then remove older versions from affected tiers.

        The new version is written before stale ids are deleted, which keeps the
        previous version queryable until the write succeeds.  Only collections
        touched by ``chunks`` (or explicitly named in ``tiers``) are pruned.

        Args:
            chunks: Complete batch of parsed chunks.
            corpus_version: New corpus version.
            tiers: Optional explicit tier labels to prune even if empty.

        Returns:
            int: Number of chunks written.
        """
        materialized = list(chunks)
        targets = {self._target(chunk.metadata.get("tier")) for chunk in materialized}
        if tiers:
            targets.update(self._target(tier) for tier in tiers)
        total = 0
        for target in sorted(targets):
            items = [
                chunk
                for chunk in materialized
                if self._target(chunk.metadata.get("tier")) == target
            ]
            # add_chunks is per source; group so each source's old rows are
            # replaced before the cross-version prune.
            by_source: dict[str, list[TextChunkLike]] = {}
            for chunk in items:
                source = str(chunk.metadata.get("source") or "")
                by_source.setdefault(source, []).append(chunk)
            for source, batch in by_source.items():
                total += self._stores[target].add_chunks(batch, source_name=source)
            self._stores[target].prune_older_versions(corpus_version)
        return total

    def all_chunks(
        self,
        *,
        include_aux: bool = False,
        include_clause_index: bool = False,
        include_original: bool = False,
    ) -> list[ChunkRecord]:
        """Read evidence chunks, optionally including tier D.

        Args:
            include_aux: Include the D-tier collection.
            include_clause_index: Include clause-index appendix chunks.
            include_original: Populate ``content_original`` for OCR-corrected chunks.

        Returns:
            list[ChunkRecord]: Chunks ordered by id, duplicate ids removed.
        """
        tiers = list(self._EVIDENCE)
        if include_aux:
            tiers.append("D")
        records: list[ChunkRecord] = []
        seen: set[str] = set()
        for tier in tiers:
            for record in self._stores[tier].all_chunks(
                include_clause_index=include_clause_index,
                include_original=include_original,
            ):
                if record.chunk_id in seen:
                    continue
                seen.add(record.chunk_id)
                records.append(record)
        records.sort(key=lambda record: record.chunk_id)
        return records

    def aux_chunks(self) -> list[ChunkRecord]:
        """Return D-tier chunks for comparison experiments."""
        return self._stores["D"].all_chunks()

    def clause_index_chunks(self) -> list[ChunkRecord]:
        """Return clause-index appendix chunks for clause -> page routing."""
        records: list[ChunkRecord] = []
        seen: set[str] = set()
        for tier in (*self._EVIDENCE, "D"):
            for record in self._stores[tier].clause_index_chunks():
                if record.chunk_id in seen:
                    continue
                seen.add(record.chunk_id)
                records.append(record)
        records.sort(key=lambda record: record.chunk_id)
        return records

    def vector_search(self, query: str, k: int) -> list[VectorHit]:
        """Query every evidence collection and merge by cosine similarity."""
        if not query.strip() or k < 1:
            return []
        best: dict[str, VectorHit] = {}
        for tier in self._EVIDENCE:
            for hit in self._stores[tier].vector_search(query, k):
                current = best.get(hit.chunk_id)
                if current is None or hit.score > current.score:
                    best[hit.chunk_id] = hit
        ordered = sorted(
            best.values(),
            key=lambda hit: (-hit.score, hit.distance, hit.chunk_id),
        )
        return ordered[:k]

    def collection_counts(self) -> dict[str, int]:
        """Return chunk count per Chroma collection name."""
        return {
            self._names[tier]: self._stores[tier].count()
            for tier in (*self._TIERS, "legacy")
        }

    def stats(self) -> dict[str, Any]:
        """Return collection counts and embedding metadata."""
        return {
            "collection": "tiered",
            "chunks": self.count(),
            "aux_chunks": self.aux_count(),
            "clause_index_chunks": self.clause_index_count(),
            "persist_dir": self._persist_dir,
            "embedding": describe_embedding(self._embedding),
            "collections": self.collection_counts(),
            "tiers": {
                tier: self._names[tier] for tier in (*self._TIERS, "legacy")
            },
        }


@lru_cache(maxsize=4)
def get_store(settings: Settings) -> TieredCorpusStore:
    """Return a cached store for the given settings.

    A process-wide cache avoids reopening the Chroma client on every turn while
    keeping different settings (notably test temp directories) isolated.

    Args:
        settings: Runtime settings.

    Returns:
        TieredCorpusStore: Shared store instance.
    """
    return TieredCorpusStore(settings)
