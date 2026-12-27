"""Generation-based Chroma persistence for the knowledge base.

Schema v3 separates three things that the old content-hash implementation
confused:

* a deterministic **logical chunk id** derived from source identity, tier /
  collection, corpus version, chunk type, structural location and occurrence;
* a **physical storage id** that also carries an unpublished/active generation;
* a persistent ``.rail-crag-store-v3`` manifest mapping each source document to
  its active generation.

Writers prepare all ids and compute/validate every vector first, write new rows
under an inactive generation, and only then replace the manifest atomically.
Old generations stay readable by snapshots that already observed them; after
the switch they are invisible and can be reclaimed with :meth:`gc_inactive`.
Writers and GC take one per-store maintenance lock (a thread RLock plus an OS
file lock), so an ordinary commit cannot race GC's manifest -> scan -> delete
window even across processes.  This is not a multi-statement crash transaction:
old snapshot readers, hard crashes and explicit reset failure windows remain
documented limitations.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

import chromadb
from chromadb.api.client import SharedSystemClient
from chromadb.config import Settings as ChromaClientSettings

from ..config import Settings
from .embeddings import (
    build_embedding_function,
    build_embedding_input,
    describe_embedding,
    embed_documents_with_cache,
)

logger = logging.getLogger(__name__)

_STORE_SCHEMA = "rail-crag.store/v3"
_MANIFEST_SCHEMA = "rail-crag.store-manifest/v3"
_CHUNK_ID_SCHEMA = "rail-crag.chunk-id/v3"
_MANIFEST_DIRNAME = ".rail-crag-store-v3"
_CHUNK_ID_PREFIX = "rc3-"
_INTERNAL_PREFIX = "_rail_"
_RAIL_GENERATION = "_rail_generation"
_RAIL_CHUNK_ID = "_rail_chunk_id"
_RAIL_SCHEMA = "_rail_schema"
_RAIL_SOURCE_KEY = "_rail_source_key"
MAX_UPLOAD_SOURCE_NAME_LENGTH = 200
_LOGICAL_CHUNK_ID_RE = re.compile(r"^rc3-[0-9a-f]{64}$")

_UPSERT_BATCH_SIZE = 256
_READ_PAGE_SIZE = 500
_MAINTENANCE_LOCK_FILENAME = ".rail-crag-maintenance.lock"
_MAINTENANCE_LOCK_TIMEOUT_SECONDS = 120.0
# HNSW is approximate and multi-threaded.  For this corpus (~2.3k chunks) a
# high search_ef with one search thread gives stable, effectively exhaustive
# results, which keeps before/after evaluation numbers comparable.
HNSW_SEARCH_EF = 2000
HNSW_CONSTRUCTION_EF = 200
HNSW_NUM_THREADS = 1
HNSW_M = 16
# A missing persistent HNSW reader is recoverable only by discarding the
# native Chroma system/handle and rebuilding it from the durable manifest and
# log.  Three full reopen attempts keep that recovery bounded.
_DENSE_REOPEN_ATTEMPTS = 3
# Chroma 1.4.1's embedded Rust cache sizes its HNSW pool from the Windows CRT
# stdio limit.  The 512 default gives 102 cache entries over 64 shards (only
# one entry per shard), so a small non-persisted tier can be evicted by another
# tier in the same process.  Raising the CRT limit to its documented msvcrt
# ceiling gives 409 entries / 64 shards = 6 per shard, enough for all managed
# tiers to coexist.  The reopen path below still covers other platforms and
# genuine pool misses instead of depending on this tuning alone.
_WINDOWS_CHROMA_STDIO_LIMIT = 2048

# Only these position-bearing scalar fields participate in the logical id.
# Presentation text (titles, status, URLs, OCR provenance) changes are allowed
# to keep the same id under the same corpus version.
_LOCATOR_FIELDS = (
    "path",
    "section_path",
    "section",
    "level",
    "clause",
    "clause_path",
    "parent_clause",
    "page",
    "page_start",
    "page_end",
    "table_no",
    "table_title",
    "part",
    "parts",
    "row",
)


class IndexMismatchError(RuntimeError):
    """Raised when persisted data belongs to another schema/embedding backend."""


class DenseIndexUnavailableError(RuntimeError):
    """The persistent dense reader cannot be recovered; BM25 is not a substitute."""


class TextChunkLike(Protocol):
    """Minimal shape required to index a chunk (structurally typed)."""

    content: str
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ChunkRecord:
    """A visible logical corpus chunk.

    Args:
        chunk_id: Deterministic v3 source/location/occurrence key, not a body hash.
        content: Chunk text.
        metadata: Public scalar metadata; internal generation fields are stripped.
    """

    chunk_id: str
    content: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    content_original: str = ""


@dataclass(frozen=True)
class VectorHit:
    """One dense-retrieval hit."""

    chunk_id: str
    distance: float
    score: float


@dataclass(frozen=True)
class PreparedChunk:
    """Fully identified content before any embedding call or Chroma write."""

    source_key: str
    chunk_id: str
    content: str
    metadata: Mapping[str, Any]
    embedding_text: str
    corpus_version: str
    target: str
    collection_name: str
    occurrence: int = 0


@dataclass(frozen=True)
class PreparedBatch:
    """Validated preparation result bound to one manifest revision."""

    entries: tuple[PreparedChunk, ...]
    source_keys: tuple[str, ...]
    target_collections: tuple[str, ...]
    base_revision: int
    epoch: str


@dataclass(frozen=True)
class StagedGeneration:
    """Rows written under inactive generations, ready for one manifest switch."""

    generation_by_source: Mapping[str, str]
    source_keys: tuple[str, ...]
    target_collections: tuple[str, ...]
    base_revision: int
    epoch: str
    written_chunks: int
    physical_ids_by_collection: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict
    )
    # Derived commit metadata for O(1) active scalar counts.  This is not an
    # alternative identity or generation protocol: the manifest's ``sources``
    # map remains the only authority for which generation is visible.
    row_counts: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class CommitResult:
    """Result of atomically publishing one staged generation."""

    revision: int
    epoch: str
    written_chunks: int
    replaced_sources: tuple[str, ...]
    removed_sources: tuple[str, ...]
    generation_by_source: Mapping[str, str]


def _reset_hint(collection_name: str = "") -> str:
    where = f" collection {collection_name!r}" if collection_name else ""
    return (
        f"incompatible persisted index{where}; rebuild the whole index with "
        "`python -m src.main ingest --corpus --reset` (or `--reset` with the "
        "same source selection). The old index is never mixed with the new schema."
    )


def _clean_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only scalar values that Chroma accepts."""
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[str(key)] = value
        else:
            cleaned[str(key)] = str(value)
    return cleaned


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def canonical_file_source_key(path: str | Path) -> str:
    """Return the stable, namespaced identity of one on-disk document.

    The display name may be a basename or a corpus-relative path, but every
    entry point uses this canonical absolute document path.  ``normcase``
    applies the host platform's path-case semantics (case-insensitive on
    Windows, case-sensitive elsewhere); ``resolve`` handles relative paths,
    ``.``/``..`` components, separators and symlinks.
    """
    resolved = Path(path).expanduser().resolve(strict=False)
    return "file:" + os.path.normcase(str(resolved))


def normalize_source_name(
    source_name: Any,
    *,
    field: str = "source_name",
    max_length: Optional[int] = None,
) -> str:
    """Normalize a human/logical source name and reject blank identities.

    Surrounding whitespace is deliberately outside the logical name: every
    public upload/store entry uses this one ``strip`` rule, so the stored
    display metadata and the generated ``upload:``/``legacy:`` identity agree.
    ``" x "`` and ``"x"`` therefore intentionally name the same source; empty
    or whitespace-only names raise ``ValueError`` before any store write.
    When ``max_length`` is provided it applies to the normalized name, after
    trimming, so surrounding whitespace never makes an otherwise valid upload
    name too long.
    """
    if not isinstance(source_name, str):
        raise TypeError(f"{field} must be a string")
    normalized = source_name.strip()
    if not normalized:
        raise ValueError(f"{field} must not be empty or whitespace-only")
    if max_length is not None and len(normalized) > max_length:
        raise ValueError(
            f"{field} must be at most {max_length} characters after trimming"
        )
    return normalized


def _normalize_explicit_source_key(source_key: Any) -> str:
    """Validate an explicitly provided persistent key (never fall back on blank)."""
    if not isinstance(source_key, str):
        raise TypeError("source_key must be a string when explicitly provided")
    normalized = source_key.strip()
    if not normalized:
        raise ValueError(
            "source_key must not be empty or whitespace-only when explicitly provided"
        )
    return normalized


def logical_source_key(source_name: str, *, namespace: str = "legacy") -> str:
    """Return an identity for a symbolic-only source (never a disk path)."""
    return f"{namespace}:{normalize_source_name(source_name)}"


def _embedded_source_key(metadata: Mapping[str, Any]) -> str:
    return str((metadata or {}).get(_RAIL_SOURCE_KEY) or "").strip()


def _resolve_source_key(
    source_name: str,
    explicit_source_key: Optional[str],
    metadata: Mapping[str, Any],
) -> str:
    """Resolve one shared explicit-vs-embedded source-key rule for all stores.

    ``None`` means "not provided" and falls back to a non-blank embedded
    ``_rail_source_key`` or ``legacy:<source_name>``.  A non-``None`` key is
    explicit even when it is ``""``/whitespace: it must normalize to a
    non-empty string or be rejected rather than silently ignored.
    """
    if explicit_source_key is not None:
        return _normalize_explicit_source_key(explicit_source_key)
    embedded = _embedded_source_key(metadata)
    if embedded:
        return _normalize_explicit_source_key(embedded)
    return logical_source_key(source_name)


def _public_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in (metadata or {}).items()
        if not str(key).startswith(_INTERNAL_PREFIX)
    }


def _locator(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {name: metadata.get(name, "") for name in _LOCATOR_FIELDS}


def _logical_chunk_id(
    *,
    source_key: str,
    collection_name: str,
    tier: str,
    corpus_version: str,
    chunk_type: str,
    locator: Mapping[str, Any],
    occurrence: int,
) -> str:
    """Hash the canonical v3 identity tuple.

    Serialization is UTF-8 JSON with sorted keys and no insignificant spaces.
    ``content`` is deliberately absent: same-version retries after a body edit
    at the same structural position keep the id.  Display names (which depend
    on CLI mode/cwd) are also absent: only the explicit persistent source key,
    target, version, chunk type, structural locator and parse-order occurrence
    determine the id.  Occurrence is assigned in parser/input order before any
    deterministic output sort; it is never a content-signature rank.
    """
    payload = {
        "schema": _CHUNK_ID_SCHEMA,
        "source_key": source_key,
        "collection": collection_name,
        "tier": tier,
        "corpus_version": corpus_version,
        "chunk_type": chunk_type,
        "locator": dict(locator),
        "occurrence": int(occurrence),
    }
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return f"{_CHUNK_ID_PREFIX}{digest}"


def _lock_for(path: Path) -> threading.RLock:
    with _LOCK_GUARD:
        lock = _MANIFEST_LOCKS.get(str(path))
        if lock is None:
            lock = threading.RLock()
            _MANIFEST_LOCKS[str(path)] = lock
        return lock


_MANIFEST_LOCKS: dict[str, threading.RLock] = {}
_LOCK_GUARD = threading.Lock()
_CHROMA_REFRESH_GUARD = threading.RLock()
_CHROMA_RUNTIME_VERSION = "1.4.1"
# Keyed by Chroma's actual system identifier.  Each value records the native
# system object and the manifest token it is known to represent; a token kept
# only on a newly constructed store cannot prove that the HNSW matches it.
_CHROMA_SYSTEM_TOKENS: dict[str, tuple[Any, tuple[str, int]]] = {}


class _MaintenanceLock:
    """One re-entrant in-process lock plus one cross-process OS file lock."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._rlock = threading.RLock()
        self._depth = 0
        self._handle: Any = None

    def _try_file_lock(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except OSError:
            handle.close()
            return None

    def _acquire_file_lock(self) -> None:
        deadline = time.monotonic() + _MAINTENANCE_LOCK_TIMEOUT_SECONDS
        while True:
            handle = self._try_file_lock()
            if handle is not None:
                self._handle = handle
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for store maintenance lock {self.path}"
                )
            time.sleep(0.01)

    def _release_file_lock(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            logger.warning("could not explicitly unlock %s", self.path, exc_info=True)
        finally:
            handle.close()

    def __enter__(self) -> "_MaintenanceLock":
        self._rlock.acquire()
        try:
            if self._depth == 0:
                self._acquire_file_lock()
            self._depth += 1
        except BaseException:
            self._rlock.release()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            self._depth -= 1
            if self._depth == 0:
                self._release_file_lock()
        finally:
            self._rlock.release()


_MAINTENANCE_LOCKS: dict[str, _MaintenanceLock] = {}


def _maintenance_lock_for(persist_dir: str | Path) -> _MaintenanceLock:
    resolved = Path(persist_dir).expanduser().resolve(strict=False)
    key = os.path.normcase(str(resolved))
    with _LOCK_GUARD:
        lock = _MAINTENANCE_LOCKS.get(key)
        if lock is None:
            lock = _MaintenanceLock(resolved / _MAINTENANCE_LOCK_FILENAME)
            _MAINTENANCE_LOCKS[key] = lock
        return lock


def _manifest_token(manifest: Mapping[str, Any]) -> tuple[str, int]:
    return str(manifest["epoch"]), int(manifest["revision"])


def is_dense_reader_unavailable(exc: BaseException) -> bool:
    """Whether ``exc`` is Chroma's recoverable missing-HNSW-reader symptom.

    Other HNSW errors (dimension conflicts, corrupt index/pickle, query errors)
    do not match this narrow classifier and are never retried as pool misses.
    """
    message = str(exc).lower()
    return "nothing found on disk" in message and (
        "error creating hnsw segment reader" in message
        or "error constructing hnsw segment reader" in message
    )


def _require_chroma_runtime() -> None:
    """Fail clearly if the private native-registry adapter is out of version."""
    version = str(getattr(chromadb, "__version__", ""))
    if version != _CHROMA_RUNTIME_VERSION or not hasattr(
        SharedSystemClient, "_identifier_to_system"
    ):
        raise RuntimeError(
            "Chroma native-index refresh is verified only against chromadb "
            f"{_CHROMA_RUNTIME_VERSION} (installed: {version or 'unknown'}); "
            "revalidate the single adapter in src/rag/store.py before upgrading"
        )


_WINDOWS_STDIO_LIMIT_LOCK = threading.Lock()
_WINDOWS_STDIO_LIMIT_ATTEMPTED = False


def _configure_chroma_windows_pool() -> None:
    """Raise the Windows msvcrt stdio ceiling before Chroma sizes its pool.

    This is process-global CRT configuration, not a Chroma private attribute.
    Failure is non-fatal: the bounded reopen path remains the correctness
    backstop.  Other platforms already size the pool from RLIMIT_NOFILE.
    """
    global _WINDOWS_STDIO_LIMIT_ATTEMPTED
    if os.name != "nt":
        return
    with _WINDOWS_STDIO_LIMIT_LOCK:
        if _WINDOWS_STDIO_LIMIT_ATTEMPTED:
            return
        _WINDOWS_STDIO_LIMIT_ATTEMPTED = True
        try:
            import ctypes

            msvcrt = ctypes.windll.msvcrt
            before = int(msvcrt._getmaxstdio())
            if before >= _WINDOWS_CHROMA_STDIO_LIMIT:
                return
            result = int(msvcrt._setmaxstdio(_WINDOWS_CHROMA_STDIO_LIMIT))
            if result < _WINDOWS_CHROMA_STDIO_LIMIT:
                logger.warning(
                    "could not raise Windows msvcrt stdio limit from %d to %d "
                    "(result %d); dense reader reopen recovery remains enabled",
                    before,
                    _WINDOWS_CHROMA_STDIO_LIMIT,
                    result,
                )
            else:
                logger.info(
                    "raised Windows msvcrt stdio limit %d -> %d for the embedded "
                    "Chroma HNSW reader pool",
                    before,
                    result,
                )
        except Exception:  # noqa: BLE001 - optional pool tuning only
            logger.warning(
                "could not configure Windows Chroma HNSW pool; using bounded reopen recovery",
                exc_info=True,
            )


def _chroma_client_settings(persist_dir: str) -> Any:
    settings = ChromaClientSettings(anonymized_telemetry=False)
    # PersistentClient normally sets these two fields itself.  The adapter
    # needs Chroma's real identifier before deciding whether to evict a system.
    settings.persist_directory = str(persist_dir)
    settings.is_persistent = True
    return settings


def _chroma_identifier(settings: Any) -> str:
    return str(SharedSystemClient._get_identifier_from_settings(settings))


def _fresh_chroma_client(
    persist_dir: str, token: tuple[str, int]
) -> Any:
    """Return a client whose native system is known for ``token``.

    Chroma caches a Rust system keyed by persist directory inside the process.
    This is the single adapter allowed to touch that registry.  It compares the
    requested manifest token with the token bound to the *actual system object*,
    not with a newly constructed store's local token or a path-only cache.
    Only this persist directory is evicted; existing snapshots keep their bound
    old system handles and unrelated directories are untouched.
    """
    _require_chroma_runtime()
    _configure_chroma_windows_pool()
    path = str(persist_dir)
    settings = _chroma_client_settings(path)
    identifier = _chroma_identifier(settings)
    with _CHROMA_REFRESH_GUARD:
        actual = SharedSystemClient._identifier_to_system.get(identifier)
        mapped = _CHROMA_SYSTEM_TOKENS.get(identifier)
        if actual is not None and mapped is not None and mapped[0] is actual and mapped[1] == token:
            return chromadb.PersistentClient(path=path, settings=settings)
        if actual is not None:
            SharedSystemClient._identifier_to_system.pop(identifier, None)
        _CHROMA_SYSTEM_TOKENS.pop(identifier, None)
        client = chromadb.PersistentClient(path=path, settings=settings)
        actual_identifier = str(getattr(client, "_identifier", identifier))
        actual = SharedSystemClient._identifier_to_system.get(actual_identifier)
        if actual is not None:
            _CHROMA_SYSTEM_TOKENS[actual_identifier] = (actual, token)
        return client


def _reopen_chroma_client(
    persist_dir: str, token: tuple[str, int]
) -> Any:
    """Force a new native system for this directory after a reader-pool miss.

    Removing the registry entry is necessary even when the manifest token is
    unchanged: the cached native system owns the stale in-process HNSW pool.
    Existing snapshots keep their old system references; this store switches
    to the newly constructed system and validates it before publishing it.
    """
    _require_chroma_runtime()
    _configure_chroma_windows_pool()
    identifier = _chroma_identifier(_chroma_client_settings(str(persist_dir)))
    with _CHROMA_REFRESH_GUARD:
        _CHROMA_SYSTEM_TOKENS.pop(identifier, None)
        SharedSystemClient._identifier_to_system.pop(identifier, None)
        return _fresh_chroma_client(persist_dir, token)


def _bind_chroma_current(
    persist_dir: str, client: Any, token: tuple[str, int]
) -> None:
    """Record that ``client``'s actual native system now represents ``token``."""
    _require_chroma_runtime()
    identifier = str(
        getattr(client, "_identifier", "")
        or _chroma_identifier(_chroma_client_settings(str(persist_dir)))
    )
    with _CHROMA_REFRESH_GUARD:
        actual = SharedSystemClient._identifier_to_system.get(identifier)
        if actual is not None:
            _CHROMA_SYSTEM_TOKENS[identifier] = (actual, token)


def _forget_chroma_system(persist_dir: str) -> None:
    """Evict only this directory's entry so the next open reloads from disk."""
    _require_chroma_runtime()
    identifier = _chroma_identifier(_chroma_client_settings(str(persist_dir)))
    with _CHROMA_REFRESH_GUARD:
        _CHROMA_SYSTEM_TOKENS.pop(identifier, None)
        SharedSystemClient._identifier_to_system.pop(identifier, None)


class _ManifestRepository:
    """Per-store-directory manifest with same-directory atomic replacement."""

    def __init__(self, persist_dir: str, collection_names: Iterable[str]) -> None:
        self.persist_dir = persist_dir
        self.collection_names = tuple(sorted({str(name) for name in collection_names}))
        namespace = hashlib.sha256(
            _canonical_json(list(self.collection_names)).encode("utf-8")
        ).hexdigest()[:24]
        self.directory = Path(persist_dir) / _MANIFEST_DIRNAME
        self.path = self.directory / f"{namespace}.json"
        self.initial_epoch = f"initial-{namespace}"
        self.lock = _lock_for(self.path)

    def _initial(self) -> dict[str, Any]:
        return {
            "schema": _MANIFEST_SCHEMA,
            "revision": 0,
            "epoch": self.initial_epoch,
            "generation_seq": 0,
            "sources": {},
            "row_counts": {},
        }

    def read(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._initial()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if (
                payload.get("schema") != _MANIFEST_SCHEMA
                or not isinstance(payload.get("revision"), int)
                or not isinstance(payload.get("epoch"), str)
                or not isinstance(payload.get("generation_seq"), int)
                or not isinstance(payload.get("sources"), dict)
                or (
                    "row_counts" in payload
                    and not isinstance(payload.get("row_counts"), dict)
                )
            ):
                raise ValueError("manifest schema or field types do not match v3")
            return payload
        except Exception as exc:  # noqa: BLE001 - surface a rebuild hint
            raise IndexMismatchError(
                f"cannot read v3 store manifest {self.path}: {exc}; "
                + _reset_hint()
            ) from exc

    def write(self, manifest: Mapping[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=".manifest-", suffix=".tmp", dir=str(self.directory)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(manifest, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            # On Windows a concurrent lock-free reader that has the current
            # manifest open can briefly make the atomic replace fail with a
            # sharing/access PermissionError.  The fully-written temp file is
            # still intact, so retry only this transient replace symptom for a
            # bounded period.  The manifest is still switched by exactly one
            # os.replace; persistent/permission errors propagate unchanged.
            replace_delay = 0.001
            replace_deadline = time.monotonic() + 2.0
            while True:
                try:
                    os.replace(temporary, self.path)
                    break
                except PermissionError:
                    if (
                        os.name != "nt"
                        or time.monotonic() >= replace_deadline
                    ):
                        raise
                    time.sleep(replace_delay)
                    replace_delay = min(0.02, replace_delay * 1.5)
        finally:
            if os.path.exists(temporary):
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def reset(self) -> dict[str, Any]:
        """Clear logical sources while keeping the revision monotonic."""
        try:
            previous = self.read()
        except IndexMismatchError:
            previous = self._initial()
        manifest = {
            "schema": _MANIFEST_SCHEMA,
            "revision": int(previous.get("revision", 0)) + 1,
            "epoch": uuid.uuid4().hex,
            "generation_seq": int(previous.get("generation_seq", 0)) + 1,
            "sources": {},
            "row_counts": {},
        }
        self.write(manifest)
        return manifest


def _existing_collections(client: Any) -> dict[str, dict[str, Any]]:
    return {
        str(collection.name): dict(collection.metadata or {})
        for collection in client.list_collections()
    }


def _manifest_metadata(settings: Settings, embedding: Any) -> dict[str, Any]:
    return {
        "store_schema": _STORE_SCHEMA,
        "chunk_id_schema": _CHUNK_ID_SCHEMA,
        "embedding_backend": str(getattr(embedding, "name")()),
        "embedding_dim": int(getattr(embedding, "dim", 0) or 0),
        "contextual_chunk": bool(settings.contextual_chunk),
        "hnsw:space": "l2",
        "hnsw:M": HNSW_M,
        "hnsw:construction_ef": HNSW_CONSTRUCTION_EF,
        "hnsw:search_ef": HNSW_SEARCH_EF,
        "hnsw:num_threads": HNSW_NUM_THREADS,
    }


def _validate_collection_schema(
    collection_name: str, stored: Mapping[str, Any]
) -> None:
    """Require both v3 markers on an existing/managed collection."""
    for field, expected in (
        ("store_schema", _STORE_SCHEMA),
        ("chunk_id_schema", _CHUNK_ID_SCHEMA),
    ):
        actual = stored.get(field)
        if actual != expected:
            raise IndexMismatchError(
                f"collection {collection_name!r} has {field}={actual!r}; "
                f"expected {expected!r}; {_reset_hint(collection_name)}"
            )


def _validate_persisted_embedding(
    collection_name: str,
    stored: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    stored_backend = str(stored.get("embedding_backend") or "")
    stored_dim = int(stored.get("embedding_dim") or 0)
    current_backend = str(expected["embedding_backend"])
    current_dim = int(expected["embedding_dim"])
    if stored_backend and stored_backend != current_backend:
        raise IndexMismatchError(
            f"collection {collection_name!r} was built with {stored_backend!r} "
            f"but the current backend is {current_backend!r}; {_reset_hint(collection_name)}"
        )
    if stored.get("contextual_chunk") is not None and bool(
        stored.get("contextual_chunk")
    ) != bool(expected["contextual_chunk"]):
        raise IndexMismatchError(
            f"collection {collection_name!r} was built with contextual_chunk="
            f"{bool(stored.get('contextual_chunk'))} but the current setting is "
            f"{bool(expected['contextual_chunk'])}; {_reset_hint(collection_name)}"
        )
    if stored_dim and current_dim and stored_dim != current_dim:
        raise IndexMismatchError(
            f"collection {collection_name!r} stores {stored_dim}-dim vectors but "
            f"the current backend produces {current_dim}-dim; {_reset_hint(collection_name)}"
        )


def _validate_active_row_schema(
    collection: Any, stored_id: str, metadata: Optional[Mapping[str, Any]]
) -> None:
    """Reject an active v3 row that lacks the v3 chunk-id schema marker."""
    actual = metadata.get(_RAIL_SCHEMA) if metadata else None
    if actual != _CHUNK_ID_SCHEMA:
        name = str(getattr(collection, "name", "") or "")
        raise IndexMismatchError(
            f"active row {stored_id!r} in collection {name!r} has "
            f"{_RAIL_SCHEMA}={actual!r}; expected {_CHUNK_ID_SCHEMA!r}; "
            + _reset_hint(name)
        )


def _validate_active_row_logical_id(
    collection: Any, stored_id: str, metadata: Optional[Mapping[str, Any]]
) -> str:
    """Return the verified logical id; never fall back to the physical row id."""
    logical_id = metadata.get(_RAIL_CHUNK_ID) if metadata else None
    name = str(getattr(collection, "name", "") or "")
    if not isinstance(logical_id, str) or _LOGICAL_CHUNK_ID_RE.fullmatch(
        logical_id
    ) is None:
        raise IndexMismatchError(
            f"active row {stored_id!r} in collection {name!r} has invalid "
            f"{_RAIL_CHUNK_ID}={logical_id!r}; expected 'rc3-' followed by "
            f"64 lowercase hexadecimal characters; {_reset_hint(name)}"
        )
    generation, separator, physical_logical = stored_id.rpartition(":")
    if not separator or not generation or physical_logical != logical_id:
        raise IndexMismatchError(
            f"active row {stored_id!r} in collection {name!r} has "
            f"{_RAIL_CHUNK_ID}={logical_id!r} that does not match its "
            "physical 'generation:logical' suffix; "
            + _reset_hint(name)
        )
    return logical_id


def _validate_active_row_identity(
    collection: Any, stored_id: str, metadata: Optional[Mapping[str, Any]]
) -> str:
    """Validate both v3 markers and return the row's published logical id."""
    _validate_active_row_schema(collection, stored_id, metadata)
    return _validate_active_row_logical_id(collection, stored_id, metadata)


def _where_active(
    active_generations: Iterable[str],
    *,
    exclude_clause: bool = False,
    clause_only: bool = False,
) -> Optional[dict[str, Any]]:
    generations = sorted(set(active_generations))
    if not generations:
        return None
    conditions: list[dict[str, Any]] = [
        {_RAIL_GENERATION: {"$in": generations}}
    ]
    if exclude_clause:
        conditions.append({"chunk_type": {"$ne": "clause_index"}})
    if clause_only:
        conditions.append({"chunk_type": "clause_index"})
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def _row_counts_by_generation(
    entries: Sequence[PreparedChunk],
    generations: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Derive committed row counts from the exact entries being staged."""
    counts: dict[str, dict[str, Any]] = {}
    for entry in entries:
        generation = generations[entry.source_key]
        bucket = counts.setdefault(
            generation, {"total": 0, "clause_index": 0, "collections": {}}
        )
        is_clause_index = (
            str(entry.metadata.get("chunk_type") or "") == "clause_index"
        )
        bucket["total"] += 1
        if is_clause_index:
            bucket["clause_index"] += 1
        collection_bucket = bucket["collections"].setdefault(
            entry.collection_name, {"total": 0, "clause_index": 0}
        )
        collection_bucket["total"] += 1
        if is_clause_index:
            collection_bucket["clause_index"] += 1
    return counts


def _active_row_counts(
    manifest: Mapping[str, Any],
    collection_names: Sequence[str],
) -> Optional[dict[str, dict[str, int]]]:
    """Read derived active counts, or return None for an older/incomplete manifest.

    ``sources`` remains the authority for visibility.  Counts are only an
    acceleration for the scalar ``count``/``stats`` surfaces; if the optional
    map is absent (a v3 manifest written before this cache) or incomplete, the
    caller uses the filtered ids-only count.  Rewriting every active source
    populates a complete map on a normal commit.
    """
    names = tuple(str(name) for name in collection_names)
    sources = manifest.get("sources")
    if not isinstance(sources, Mapping):
        return None
    active_generations = {str(value) for value in sources.values()}
    totals = {name: {"total": 0, "clause_index": 0} for name in names}
    if not active_generations:
        return totals
    row_counts = manifest.get("row_counts")
    if not isinstance(row_counts, Mapping):
        return None
    for generation in active_generations:
        generation_counts = row_counts.get(generation)
        if not isinstance(generation_counts, Mapping):
            return None
        collections = generation_counts.get("collections")
        if not isinstance(collections, Mapping):
            return None
        for name in names:
            bucket = collections.get(name)
            if bucket is None:
                continue
            if not isinstance(bucket, Mapping):
                return None
            try:
                total = int(bucket["total"])
                clause_index = int(bucket["clause_index"])
            except (KeyError, TypeError, ValueError):
                return None
            if total < 0 or clause_index < 0 or clause_index > total:
                return None
            totals[name]["total"] += total
            totals[name]["clause_index"] += clause_index
    return totals


def _count_active(
    collection: Any,
    active_generations: Iterable[str],
    *,
    include_clause_index: bool = False,
    clause_only: bool = False,
) -> int:
    """Fallback scalar count using ids only, never documents/metadata.

    Manifests written by this version carry derived active row counts and do
    not call this at all.  Older v3 manifests without those optional counts
    keep the same filtered-count semantics through ``include=[]``.  A scalar
    count deliberately does not validate row content or logical ids; callers
    that inspect records still do, and :meth:`verify_integrity` is explicit.
    """
    where = _where_active(
        active_generations,
        exclude_clause=not include_clause_index and not clause_only,
        clause_only=clause_only,
    )
    if where is None:
        return 0
    page = collection.get(where=where, include=[])
    return len(page.get("ids") or [])


def _read_active_records(
    collection: Any,
    active_generations: Iterable[str],
    *,
    include_clause_index: bool = False,
    include_original: bool = False,
    clause_only: bool = False,
) -> list[ChunkRecord]:
    where = _where_active(
        active_generations,
        exclude_clause=False if include_clause_index else not clause_only,
        clause_only=clause_only,
    )
    if where is None:
        return []
    records: list[ChunkRecord] = []
    offset = 0
    while True:
        page = collection.get(
            where=where,
            limit=_READ_PAGE_SIZE,
            offset=offset,
            include=["documents", "metadatas"],
        )
        ids: Sequence[str] = page.get("ids") or []
        if not ids:
            break
        documents: Sequence[Optional[str]] = page.get("documents") or [None] * len(ids)
        metadatas: Sequence[Optional[Mapping[str, Any]]] = page.get("metadatas") or [
            None
        ] * len(ids)
        for stored_id, document, metadata in zip(ids, documents, metadatas):
            raw_metadata = dict(metadata or {})
            logical_id = _validate_active_row_identity(
                collection, str(stored_id), raw_metadata
            )
            record_metadata = _public_metadata(raw_metadata)
            records.append(
                ChunkRecord(
                    chunk_id=logical_id,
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
    return records


def _validate_active_rows(
    collection: Any,
    active_generations: Iterable[str],
    *,
    exclude_clause: bool = False,
) -> int:
    """Explicitly scan and validate every active row's schema and logical id.

    This is an O(N) maintenance/integrity operation, not a dense-query
    preflight.  Returns the number of validated rows.
    """
    where = _where_active(active_generations, exclude_clause=exclude_clause)
    if where is None:
        return 0
    offset = 0
    validated = 0
    while True:
        page = collection.get(
            where=where,
            limit=_READ_PAGE_SIZE,
            offset=offset,
            include=["metadatas"],
        )
        ids: Sequence[str] = page.get("ids") or []
        if not ids:
            break
        metadatas: Sequence[Optional[Mapping[str, Any]]] = page.get("metadatas") or [
            None
        ] * len(ids)
        for stored_id, metadata in zip(ids, metadatas):
            _validate_active_row_identity(collection, str(stored_id), metadata)
        validated += len(ids)
        offset += len(ids)
        if len(ids) < _READ_PAGE_SIZE:
            break
    return validated


def _vector_search_collection(
    collection: Any,
    active_generations: Iterable[str],
    query: str,
    k: int,
) -> list[VectorHit]:
    if not query.strip() or k < 1:
        return []
    where = _where_active(active_generations, exclude_clause=True)
    if where is None:
        return []
    if int(collection.count()) == 0:
        return []
    # Do not pre-scan all active metadata here.  The HNSW query itself returns
    # the only rows this call exposes; validate every returned top-k row below.
    # A missing reader is not retried on this same collection/native handle:
    # that cannot repair Chroma's in-process index pool.  The owning snapshot
    # catches this exact symptom above and asks its store to reopen the whole
    # native client/system and rerun the complete dense search.  Dimension
    # conflicts and all other faults still propagate unchanged.
    try:
        result = collection.query(
            query_texts=[query],
            n_results=max(1, int(k)),
            include=["metadatas", "distances"],
            where=where,
        )
    except Exception as exc:  # noqa: BLE001 - Chroma raises several types
        if "dimension" in str(exc).lower():
            raise IndexMismatchError(
                "index dimension does not match the embedding backend; "
                "rebuild with `python -m src.main ingest --corpus --reset`"
            ) from exc
        raise
    ids = (result.get("ids") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    hits: list[VectorHit] = []
    for stored_id, distance, metadata in zip(ids, distances, metadatas):
        logical_id = _validate_active_row_identity(
            collection, str(stored_id), metadata
        )
        distance_value = float(distance)
        score = max(-1.0, min(1.0, 1.0 - distance_value / 2.0))
        hits.append(
            VectorHit(
                chunk_id=logical_id,
                distance=distance_value,
                score=score,
            )
        )
    return hits


def _all_raw_rows(collection: Any) -> list[tuple[str, Mapping[str, Any]]]:
    rows: list[tuple[str, Mapping[str, Any]]] = []
    offset = 0
    while True:
        page = collection.get(
            limit=_READ_PAGE_SIZE,
            offset=offset,
            include=["metadatas"],
        )
        ids = page.get("ids") or []
        if not ids:
            break
        metadatas = page.get("metadatas") or [None] * len(ids)
        for stored_id, metadata in zip(ids, metadatas):
            rows.append((str(stored_id), dict(metadata or {})))
        offset += len(ids)
        if len(ids) < _READ_PAGE_SIZE:
            break
    return rows


def _inactive_rows(
    collection: Any, active_generations: Iterable[str]
) -> list[str]:
    active = set(active_generations)
    return [
        stored_id
        for stored_id, metadata in _all_raw_rows(collection)
        if str(metadata.get(_RAIL_GENERATION) or "") not in active
    ]


def _physical_ids_by_collection(
    entries: Sequence[PreparedChunk], generations: Mapping[str, str]
) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for entry in entries:
        generation = generations[entry.source_key]
        grouped.setdefault(entry.collection_name, []).append(
            f"{generation}:{entry.chunk_id}"
        )
    return {name: tuple(ids) for name, ids in grouped.items()}


def _verify_staged_rows_present(
    staged: StagedGeneration, collections_by_name: Mapping[str, Any]
) -> None:
    """Never publish a generation whose staged rows disappeared (e.g. by GC)."""
    for collection_name, expected_ids in staged.physical_ids_by_collection.items():
        collection = collections_by_name.get(collection_name)
        if collection is None:
            raise RuntimeError(
                f"staged collection {collection_name!r} is unavailable; retry"
            )
        found: set[str] = set()
        for start in range(0, len(expected_ids), _READ_PAGE_SIZE):
            page = collection.get(
                ids=list(expected_ids[start : start + _READ_PAGE_SIZE]),
                include=[],
            )
            found.update(str(stored_id) for stored_id in page.get("ids") or [])
        if found != set(expected_ids):
            raise RuntimeError(
                "staged generation rows were removed before commit; "
                "the manifest was not changed, retry the replacement"
            )


@dataclass(frozen=True)
class ChromaSnapshot:
    """A manifest revision plus the active generations it may read."""

    revision: int
    epoch: str
    active_generations: frozenset[str]
    _collection: Any = field(repr=False, compare=False)
    dense_generation: int = 0
    _counts: Optional[Mapping[str, int]] = field(
        default=None, repr=False, compare=False
    )
    _recovery_owner: Any = field(default=None, repr=False, compare=False)

    def count(self, *, include_clause_index: bool = False) -> int:
        if self._counts is not None:
            total = int(self._counts.get("total", 0))
            clause_index = int(self._counts.get("clause_index", 0))
            return total if include_clause_index else total - clause_index
        return _count_active(
            self._collection,
            self.active_generations,
            include_clause_index=include_clause_index,
        )

    def clause_index_count(self) -> int:
        if self._counts is not None:
            return int(self._counts.get("clause_index", 0))
        return _count_active(
            self._collection,
            self.active_generations,
            clause_only=True,
        )

    def verify_integrity(self) -> int:
        """Explicit O(N) validation of every active row's schema and logical id."""
        return _validate_active_rows(
            self._collection,
            self.active_generations,
            exclude_clause=False,
        )

    def all_chunks(
        self,
        *,
        include_clause_index: bool = False,
        include_original: bool = False,
    ) -> list[ChunkRecord]:
        records = _read_active_records(
            self._collection,
            self.active_generations,
            include_clause_index=include_clause_index,
            include_original=include_original,
        )
        records.sort(key=lambda record: record.chunk_id)
        return records

    def clause_index_chunks(self) -> list[ChunkRecord]:
        records = _read_active_records(
            self._collection,
            self.active_generations,
            include_clause_index=True,
            include_original=True,
            clause_only=True,
        )
        records.sort(key=lambda record: record.chunk_id)
        return records

    def _vector_search_once(self, query: str, k: int) -> list[VectorHit]:
        ordered = _vector_search_collection(
            self._collection, self.active_generations, query, k
        )
        ordered.sort(key=lambda hit: (-hit.score, hit.distance, hit.chunk_id))
        return ordered[: max(0, int(k))]

    def vector_search(self, query: str, k: int) -> list[VectorHit]:
        """Search densely, reopening the whole native store on a pool miss."""
        try:
            return self._vector_search_once(query, k)
        except Exception as exc:  # noqa: BLE001 - classified narrowly below
            if not is_dense_reader_unavailable(exc):
                raise
            owner = self._recovery_owner
            if owner is None:
                raise DenseIndexUnavailableError(
                    "dense index reader is unavailable and this snapshot has no recovery owner"
                ) from exc
            recovered = owner._recover_dense_reader(
                self.dense_generation, query=query, k=k
            )
            try:
                return recovered._vector_search_once(query, k)
            except Exception as retry_exc:  # noqa: BLE001
                if is_dense_reader_unavailable(retry_exc):
                    raise DenseIndexUnavailableError(
                        "dense index reader remained unavailable after reopening the native client"
                    ) from retry_exc
                raise


class ChromaStore:
    """A single generation-based Chroma collection.

    ``add_chunks`` replaces only the named source document atomically. All
    embeddings and vector validation happen before the single manifest switch;
    any failure leaves the old source active and may leave inactive garbage for
    :meth:`gc_inactive`. Other sources are never touched.
    """

    def __init__(
        self,
        settings: Settings,
        embedding_function: Optional[Any] = None,
        persist_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        collection_name: Optional[str] = None,
        client: Optional[Any] = None,
        manifest_names: Optional[Sequence[str]] = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger(__name__)
        self._persist_dir = persist_dir or settings.chroma_persist_dir
        self._embedding = embedding_function or build_embedding_function(settings)
        self._collection_name = collection_name or settings.collection_name
        self._manifest = _ManifestRepository(
            self._persist_dir,
            manifest_names or [self._collection_name],
        )
        self._maintenance = _maintenance_lock_for(self._persist_dir)
        # Read the durable manifest before deciding which native system to use.
        initial_manifest = self._manifest.read()
        self._chroma_token = _manifest_token(initial_manifest)
        self._client = client or _fresh_chroma_client(
            self._persist_dir, self._chroma_token
        )
        self._collection = self._open_collection()
        self._dense_generation = 0
        self._dense_recovery_lock = threading.Lock()

    # -- collection management -------------------------------------------
    def _open_collection(self, *, client: Any = None) -> Any:
        active_client = client or self._client
        existing = _existing_collections(active_client)
        expected = _manifest_metadata(self._settings, self._embedding)
        if self._collection_name in existing:
            stored = existing[self._collection_name]
            _validate_collection_schema(self._collection_name, stored)
            collection = active_client.get_collection(
                name=self._collection_name, embedding_function=self._embedding
            )
        else:
            collection = active_client.create_collection(
                name=self._collection_name,
                embedding_function=self._embedding,
                metadata=expected,
            )
        _validate_collection_schema(
            self._collection_name, collection.metadata or {}
        )
        _validate_persisted_embedding(
            self._collection_name, collection.metadata or {}, expected
        )
        return collection

    def _reset_collection(self) -> None:
        try:
            self._client.delete_collection(self._collection_name)
        except Exception:  # noqa: BLE001 - missing collection is fine
            pass
        self._collection = self._open_collection()

    def reset(self) -> None:
        """Drop this collection and bump the persistent revision for --reset."""
        with self._maintenance:
            self._ensure_chroma_current(self._manifest.read())
            self._reset_collection()
            updated = self._manifest.reset()
            self._chroma_token = _manifest_token(updated)
            _bind_chroma_current(self._persist_dir, self._client, self._chroma_token)

    def _ensure_chroma_current(self, manifest: Mapping[str, Any]) -> None:
        """Reopen this store's native Chroma handle if another process wrote."""
        token = _manifest_token(manifest)
        if token == self._chroma_token:
            return
        with _CHROMA_REFRESH_GUARD:
            self._client = _fresh_chroma_client(self._persist_dir, token)
            self._collection = self._open_collection()
            self._chroma_token = token

    def _recover_dense_reader(
        self, observed_generation: int, *, query: str, k: int
    ) -> ChromaSnapshot:
        """Reopen Chroma and verify two dense passes before publishing it."""
        with self._dense_recovery_lock:
            if self._dense_generation != observed_generation:
                return self.snapshot()
            last_error: Optional[BaseException] = None
            probe_k = max(1, int(k))
            for attempt in range(1, _DENSE_REOPEN_ATTEMPTS + 1):
                manifest = self._manifest.read()
                token = _manifest_token(manifest)
                client = _reopen_chroma_client(self._persist_dir, token)
                collection = self._open_collection(client=client)
                self._client = client
                self._collection = collection
                self._chroma_token = token
                self._dense_generation += 1
                candidate = self.snapshot()
                try:
                    candidate._vector_search_once(query, probe_k)
                    candidate._vector_search_once(query, probe_k)
                except Exception as exc:  # noqa: BLE001
                    if not is_dense_reader_unavailable(exc):
                        raise
                    last_error = exc
                    continue
                self._logger.warning(
                    "Reopened the native Chroma system and recovered its dense "
                    "reader after a pool miss (attempt %d/%d)",
                    attempt,
                    _DENSE_REOPEN_ATTEMPTS,
                )
                return candidate
            raise DenseIndexUnavailableError(
                "dense index reader is still missing after "
                f"{_DENSE_REOPEN_ATTEMPTS} native reopen attempts; refusing BM25 fallback"
            ) from last_error

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def persist_dir(self) -> str:
        return self._persist_dir

    @property
    def revision(self) -> int:
        return int(self._manifest.read()["revision"])

    @property
    def epoch(self) -> str:
        return str(self._manifest.read()["epoch"])

    # -- preparation / staging / commit ----------------------------------
    def prepare_chunks(
        self,
        chunks: Iterable[TextChunkLike],
        source_name: str,
        *,
        source_key: Optional[str] = None,
    ) -> PreparedBatch:
        """Assign stable ids and targets without touching Chroma or embeddings.

        ``source_key`` is the explicit persistent document identity.  Parsed
        disk chunks already carry one in internal metadata; otherwise a
        symbolic-only caller gets the independent ``legacy:`` namespace.
        ``None``/omission falls back to that embedded key or logical name, while
        an explicitly passed key must normalize to a non-empty string; blank
        explicit keys raise ``ValueError`` before preparation returns or any
        Chroma/embedding write happens.
        """
        source_name = normalize_source_name(source_name)
        if source_key is not None:
            _normalize_explicit_source_key(source_key)
        manifest = self._manifest.read()
        materialized = list(chunks)
        payloads: list[dict[str, Any]] = []
        for chunk in materialized:
            content = (chunk.content or "").strip()
            if not content:
                continue
            raw = {**dict(chunk.metadata), "source": source_name}
            resolved_source_key = _resolve_source_key(
                source_name, source_key, raw
            )
            raw[_RAIL_SOURCE_KEY] = resolved_source_key
            version = str(
                raw.get("corpus_version")
                or self._settings.corpus_version
                or "unknown"
            )
            raw["corpus_version"] = version
            target = str(raw.get("tier") or "legacy")
            payloads.append(
                {
                    "chunk": chunk,
                    "content": content,
                    "raw": raw,
                    "version": version,
                    "target": target,
                    "collection": self._collection_name,
                    "source_key": resolved_source_key,
                    "source_name": source_name,
                }
            )
        entries = self._build_prepared_entries(payloads)
        return PreparedBatch(
            entries=entries,
            source_keys=tuple(sorted({entry.source_key for entry in entries})),
            target_collections=(self._collection_name,) if entries else (),
            base_revision=int(manifest["revision"]),
            epoch=str(manifest["epoch"]),
        )

    def _build_prepared_entries(
        self, payloads: Sequence[dict[str, Any]]
    ) -> tuple[PreparedChunk, ...]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for payload in payloads:
            raw = payload["raw"]
            embedding_text, prefix = build_embedding_input(
                payload["content"],
                raw,
                contextual=bool(self._settings.contextual_chunk),
            )
            if self._settings.contextual_chunk and prefix:
                raw["embed_prefix"] = prefix
            metadata = _clean_metadata(raw)
            metadata["source"] = str(payload.get("source_name") or payload["source_key"])
            metadata[_RAIL_SOURCE_KEY] = str(payload["source_key"])
            chunk_type = str(metadata.get("chunk_type") or "text")
            locator = _locator(metadata)
            identity = {
                "source_key": payload["source_key"],
                "collection": payload["collection"],
                "tier": payload["target"],
                "corpus_version": payload["version"],
                "chunk_type": chunk_type,
                "locator": locator,
            }
            buckets.setdefault(_canonical_json(identity), []).append(
                {
                    **payload,
                    "identity": identity,
                    "metadata": metadata,
                    "embedding_text": embedding_text,
                    "chunk_type": chunk_type,
                }
            )

        prepared: list[PreparedChunk] = []
        for bucket in buckets.values():
            # Input/parser order inside the location bucket is the occurrence
            # sequence.  Never sort or de-duplicate by body/metadata hashes.
            for occurrence, item in enumerate(bucket, start=1):
                identity = item["identity"]
                chunk_id = _logical_chunk_id(
                    source_key=identity["source_key"],
                    collection_name=identity["collection"],
                    tier=identity["tier"],
                    corpus_version=identity["corpus_version"],
                    chunk_type=identity["chunk_type"],
                    locator=identity["locator"],
                    occurrence=occurrence,
                )
                prepared.append(
                    PreparedChunk(
                        source_key=item["source_key"],
                        chunk_id=chunk_id,
                        content=item["content"],
                        metadata=item["metadata"],
                        embedding_text=item["embedding_text"],
                        corpus_version=item["version"],
                        target=item["target"],
                        collection_name=item["collection"],
                        occurrence=occurrence,
                    )
                )
        prepared.sort(
            key=lambda entry: (
                entry.source_key,
                entry.collection_name,
                entry.chunk_id,
            )
        )
        return tuple(prepared)

    def _embed_and_validate(
        self, prepared: PreparedBatch
    ) -> list[list[float]]:
        entries = prepared.entries
        if not entries:
            return []
        vectors = embed_documents_with_cache(
            self._embedding,
            [entry.embedding_text for entry in entries],
            [entry.chunk_id for entry in entries],
            [entry.corpus_version for entry in entries],
            cache_root=self._settings.embedding_cache_dir,
            contextual=bool(self._settings.contextual_chunk),
            logger_override=self._logger,
        )
        return _validate_vectors(
            vectors,
            len(entries),
            int(getattr(self._embedding, "dim", 0) or 0),
        )

    def stage(self, prepared: PreparedBatch) -> StagedGeneration:
        """Compute/validate all vectors, then write inactive physical rows."""
        if not prepared.entries:
            raise ValueError("cannot stage an empty prepared batch")
        with self._maintenance:
            vectors = self._embed_and_validate(prepared)
            generations = {
                source: f"g{prepared.base_revision + 1:08d}-{uuid.uuid4().hex}"
                for source in prepared.source_keys
            }
            physical_ids = _physical_ids_by_collection(prepared.entries, generations)
            self._upsert_entries(
                prepared.entries,
                vectors,
                generations,
                collection_for=lambda entry: self._collection,
            )
            return StagedGeneration(
                generation_by_source=generations,
                source_keys=prepared.source_keys,
                target_collections=prepared.target_collections,
                base_revision=prepared.base_revision,
                epoch=prepared.epoch,
                written_chunks=len(prepared.entries),
                physical_ids_by_collection=physical_ids,
                row_counts=_row_counts_by_generation(
                    prepared.entries, generations
                ),
            )

    def _upsert_entries(
        self,
        entries: Sequence[PreparedChunk],
        vectors: Sequence[Sequence[float]],
        generations: Mapping[str, str],
        *,
        collection_for: Callable[[PreparedChunk], Any],
    ) -> None:
        grouped: dict[str, list[tuple[PreparedChunk, Sequence[float]]]] = {}
        for entry, vector in zip(entries, vectors):
            grouped.setdefault(entry.collection_name, []).append((entry, vector))
        for collection_name in sorted(grouped):
            items = grouped[collection_name]
            collection = collection_for(items[0][0])
            for start in range(0, len(items), _UPSERT_BATCH_SIZE):
                batch = items[start : start + _UPSERT_BATCH_SIZE]
                ids: list[str] = []
                documents: list[str] = []
                metadatas: list[dict[str, Any]] = []
                embeddings: list[list[float]] = []
                for entry, vector in batch:
                    generation = generations[entry.source_key]
                    ids.append(f"{generation}:{entry.chunk_id}")
                    documents.append(entry.content)
                    metadatas.append(
                        {
                            **entry.metadata,
                            _RAIL_GENERATION: generation,
                            _RAIL_CHUNK_ID: entry.chunk_id,
                            _RAIL_SCHEMA: _CHUNK_ID_SCHEMA,
                        }
                    )
                    embeddings.append([float(value) for value in vector])
                collection.upsert(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas,
                    embeddings=embeddings,
                )
                self._logger.info(
                    "Staged %d chunks in %s (inactive generation %s)",
                    len(ids),
                    collection_name,
                    ",".join(sorted({generations[item[0].source_key] for item in batch})),
                )

    def commit(
        self, staged: StagedGeneration, *, full_snapshot: bool = False
    ) -> CommitResult:
        """Atomically publish staged rows by replacing the manifest file."""
        return self._commit_manifest(
            staged,
            full_snapshot=full_snapshot,
            collections_by_name={self._collection_name: self._collection},
        )

    def _commit_manifest(
        self,
        staged: StagedGeneration,
        *,
        full_snapshot: bool,
        collections_by_name: Mapping[str, Any],
    ) -> CommitResult:
        with self._maintenance:
            current = self._manifest.read()
            if (
                int(current["revision"]) != staged.base_revision
                or str(current["epoch"]) != staged.epoch
            ):
                raise RuntimeError(
                    "store revision changed while staging; retry the replacement"
                )
            _verify_staged_rows_present(staged, collections_by_name)
            sources = dict(current["sources"])
            row_counts = dict(current.get("row_counts") or {})
            old_sources = set(sources)
            new_sources = set(staged.source_keys)
            for source in staged.source_keys:
                previous_generation = sources.get(source)
                if previous_generation is not None:
                    row_counts.pop(str(previous_generation), None)
                sources[source] = staged.generation_by_source[source]
            removed = tuple(sorted(old_sources - new_sources)) if full_snapshot else ()
            if full_snapshot:
                for source in removed:
                    previous_generation = sources.pop(source, None)
                    if previous_generation is not None:
                        row_counts.pop(str(previous_generation), None)
            for generation, counts in staged.row_counts.items():
                row_counts[str(generation)] = counts
            updated = {
                **current,
                "revision": int(current["revision"]) + 1,
                "generation_seq": int(current["generation_seq"])
                + len(staged.source_keys),
                "sources": sources,
                "row_counts": row_counts,
            }
            self._manifest.write(updated)
            self._chroma_token = _manifest_token(updated)
            _bind_chroma_current(
                self._persist_dir, self._client, self._chroma_token
            )
            self._logger.info(
                "Committed store revision %d (%d chunks, %d replaced sources, %d removed sources)",
                updated["revision"],
                staged.written_chunks,
                len(new_sources),
                len(removed),
            )
            return CommitResult(
                revision=int(updated["revision"]),
                epoch=str(updated["epoch"]),
                written_chunks=staged.written_chunks,
                replaced_sources=tuple(sorted(new_sources)),
                removed_sources=removed,
                generation_by_source=dict(staged.generation_by_source),
            )

    def add_chunks(
        self,
        chunks: Iterable[TextChunkLike],
        source_name: str,
        *,
        source_key: Optional[str] = None,
    ) -> int:
        """Atomically replace only the document identified by ``source_key``.

        Empty input is a no-op: it never deletes the previous source. Embedding
        or upsert failures leave the old source visible. Rows written by a
        failed attempt are inactive garbage until :meth:`gc_inactive`.
        """
        with self._maintenance:
            prepared = self.prepare_chunks(
                chunks, source_name=source_name, source_key=source_key
            )
            if not prepared.entries:
                return 0
            staged = self.stage(prepared)
            result = self.commit(staged, full_snapshot=False)
            return result.written_chunks

    # -- reads ------------------------------------------------------------
    def snapshot(self) -> ChromaSnapshot:
        manifest = self._manifest.read()
        self._ensure_chroma_current(manifest)
        generations = frozenset(str(value) for value in manifest["sources"].values())
        counts = _active_row_counts(manifest, [self._collection_name])
        return ChromaSnapshot(
            revision=int(manifest["revision"]),
            epoch=str(manifest["epoch"]),
            active_generations=generations,
            _collection=self._collection,
            dense_generation=self._dense_generation,
            _counts=(counts or {}).get(self._collection_name),
            _recovery_owner=self,
        )

    def count(self, *, include_clause_index: bool = False) -> int:
        return self.snapshot().count(include_clause_index=include_clause_index)

    def all_chunks(
        self,
        *,
        include_clause_index: bool = False,
        include_original: bool = False,
    ) -> list[ChunkRecord]:
        """Read only the active generation, ordered by logical chunk id."""
        return self.snapshot().all_chunks(
            include_clause_index=include_clause_index,
            include_original=include_original,
        )

    def clause_index_chunks(self) -> list[ChunkRecord]:
        return self.snapshot().clause_index_chunks()

    def vector_search(self, query: str, k: int) -> list[VectorHit]:
        return self.snapshot().vector_search(query, k)

    def dense_readiness(
        self, query: str = "铁路标准 健康检查", k: int = 1
    ) -> dict[str, Any]:
        """Exercise the native dense reader twice and report readiness."""
        started = time.perf_counter()
        try:
            snapshot = self.snapshot()
            if snapshot.count() == 0:
                return {
                    "ready": True,
                    "status": "empty",
                    "checked": True,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            snapshot.vector_search(query, k)
            # A second pass detects an entry evicted while the first pass was
            # loading the other collections into Chroma's sharded HNSW pool.
            self.snapshot().vector_search(query, k)
            return {
                "ready": True,
                "status": "ready",
                "checked": True,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except DenseIndexUnavailableError:
            self._logger.error("dense health probe failed: reader unavailable")
            return {
                "ready": False,
                "status": "unavailable",
                "checked": True,
                "error": "dense_index_unavailable",
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except Exception as exc:  # noqa: BLE001 - health must fail closed
            self._logger.warning("dense health probe failed: %s", type(exc).__name__)
            return {
                "ready": False,
                "status": "unavailable",
                "checked": True,
                "error": "dense_probe_failed",
                "error_type": type(exc).__name__,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }

    def verify_integrity(self) -> int:
        """Explicitly scan every active row's schema and logical id (O(N)).

        Normal dense queries validate only returned top-k rows and scalar
        counts read committed counts without metadata.  Call this maintenance
        operation when a full active-row check is intended.
        """
        return self.snapshot().verify_integrity()

    def stats(self) -> dict[str, Any]:
        snapshot = self.snapshot()
        return {
            "collection": self._collection_name,
            "chunks": snapshot.count(),
            "clause_index_chunks": snapshot.clause_index_count(),
            "persist_dir": self._persist_dir,
            "embedding": describe_embedding(self._embedding),
            "revision": snapshot.revision,
            "epoch": snapshot.epoch,
        }

    def storage_diagnostics(self) -> dict[str, Any]:
        """Report logical state plus invisible garbage available for GC."""
        manifest = self._manifest.read()
        active = {str(value) for value in manifest["sources"].values()}
        rows = _all_raw_rows(self._collection)
        inactive = sum(
            1 for _stored_id, metadata in rows
            if str(metadata.get(_RAIL_GENERATION) or "") not in active
        )
        return {
            "revision": int(manifest["revision"]),
            "epoch": str(manifest["epoch"]),
            "sources": len(manifest["sources"]),
            "active_generations": len(active),
            "managed_collections": [self._collection_name],
            "active_chunks": len(rows) - inactive,
            "inactive_chunks": inactive,
        }

    def gc_inactive(self) -> int:
        """Idempotently delete rows whose generation is no longer active.

        The complete manifest -> scan -> delete window holds the same
        maintenance lock as stage/commit/reset, so it cannot delete rows of an
        in-flight or newly committed writer (including another process).  It
        still does not coordinate with readers that hold an older snapshot;
        callers must wait for those readers to finish.
        """
        with self._maintenance:
            manifest = self._manifest.read()
            active = {str(value) for value in manifest["sources"].values()}
            stale = _inactive_rows(self._collection, active)
            for start in range(0, len(stale), _READ_PAGE_SIZE):
                self._collection.delete(ids=stale[start : start + _READ_PAGE_SIZE])
            if stale:
                self._logger.info("GC removed %d inactive chunks", len(stale))
            return len(stale)

    @property
    def client(self) -> Any:
        return self._client


@dataclass(frozen=True)
class TieredSnapshot:
    """Consistent global manifest revision across all managed Chroma tiers."""

    revision: int
    epoch: str
    active_generations: frozenset[str]
    _collections: Mapping[str, Any] = field(repr=False, compare=False)
    _names: Mapping[str, str] = field(repr=False, compare=False)
    _evidence: tuple[str, ...] = field(repr=False, compare=False)
    dense_generation: int = 0
    _counts: Optional[Mapping[str, Mapping[str, int]]] = field(
        default=None, repr=False, compare=False
    )
    _recovery_owner: Any = field(default=None, repr=False, compare=False)

    def _count_tier(
        self,
        tier: str,
        *,
        include_clause_index: bool = False,
        clause_only: bool = False,
    ) -> int:
        if self._counts is not None:
            bucket = self._counts.get(self._names[tier]) or {}
            total = int(bucket.get("total", 0))
            clause_index = int(bucket.get("clause_index", 0))
            if clause_only:
                return clause_index
            return total if include_clause_index else total - clause_index
        return _count_active(
            self._collections[tier],
            self.active_generations,
            include_clause_index=include_clause_index,
            clause_only=clause_only,
        )

    def count(self) -> int:
        return sum(self._count_tier(tier) for tier in self._evidence)

    def clause_index_count(self) -> int:
        return sum(
            self._count_tier(tier, clause_only=True)
            for tier in (*self._evidence, "D")
        )

    def aux_count(self) -> int:
        return self._count_tier("D")

    def all_chunks(
        self,
        *,
        include_aux: bool = False,
        include_clause_index: bool = False,
        include_original: bool = False,
    ) -> list[ChunkRecord]:
        tiers = list(self._evidence)
        if include_aux:
            tiers.append("D")
        records: list[ChunkRecord] = []
        seen: set[str] = set()
        for tier in tiers:
            for record in _read_active_records(
                self._collections[tier],
                self.active_generations,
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
        records = _read_active_records(
            self._collections["D"], self.active_generations
        )
        records.sort(key=lambda record: record.chunk_id)
        return records

    def clause_index_chunks(self) -> list[ChunkRecord]:
        records: list[ChunkRecord] = []
        seen: set[str] = set()
        for tier in (*self._evidence, "D"):
            for record in _read_active_records(
                self._collections[tier],
                self.active_generations,
                include_clause_index=True,
                include_original=True,
                clause_only=True,
            ):
                if record.chunk_id in seen:
                    continue
                seen.add(record.chunk_id)
                records.append(record)
        records.sort(key=lambda record: record.chunk_id)
        return records

    def _vector_search_once(self, query: str, k: int) -> list[VectorHit]:
        if not query.strip() or k < 1:
            return []
        best: dict[str, VectorHit] = {}
        for tier in self._evidence:
            for hit in _vector_search_collection(
                self._collections[tier],
                self.active_generations,
                query,
                k,
            ):
                current = best.get(hit.chunk_id)
                if current is None or hit.score > current.score:
                    best[hit.chunk_id] = hit
        ordered = sorted(
            best.values(),
            key=lambda hit: (-hit.score, hit.distance, hit.chunk_id),
        )
        return ordered[:k]

    def vector_search(self, query: str, k: int) -> list[VectorHit]:
        """Search all tiers densely, reopening the entire store on a pool miss.

        The retry always starts from tier A again on a freshly opened native
        system, rather than repeating a query on the failed handle or returning
        a BM25 result as if dense retrieval had succeeded.
        """
        try:
            return self._vector_search_once(query, k)
        except Exception as exc:  # noqa: BLE001 - classified narrowly below
            if not is_dense_reader_unavailable(exc):
                raise
            owner = self._recovery_owner
            if owner is None:
                raise DenseIndexUnavailableError(
                    "dense index reader is unavailable and this snapshot has no recovery owner"
                ) from exc
            recovered = owner._recover_dense_reader(
                self.dense_generation, query=query, k=k
            )
            try:
                return recovered._vector_search_once(query, k)
            except Exception as retry_exc:  # noqa: BLE001
                if is_dense_reader_unavailable(retry_exc):
                    raise DenseIndexUnavailableError(
                        "dense index reader remained unavailable after reopening the native client"
                    ) from retry_exc
                raise

    def verify_integrity(self) -> int:
        """Explicit O(N) validation of every active row across all managed tiers."""
        return sum(
            _validate_active_rows(
                self._collections[tier],
                self.active_generations,
                exclude_clause=False,
            )
            for tier in (*self._evidence, "D")
        )


class TieredCorpusStore:
    """Facade over A/B/C/D and legacy collections sharing one active manifest.

    Evidence reads use A/B/C/legacy; D remains inspection-only. All tiers share
    the same revision and active-generation snapshot, so a migration from A to
    B becomes visible in one manifest switch rather than two tier-local deletes.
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
        names = {
            "A": settings.standards_full_collection,
            "B": settings.amendments_collection,
            "C": settings.catalog_collection,
            "D": settings.aux_collection,
            "legacy": settings.collection_name,
        }
        self._names = names
        all_names = [names[tier] for tier in (*self._TIERS, "legacy")]
        # The manifest is keyed by the legacy/collection_name namespace so a
        # standalone ChromaStore and the tiered facade over the same legacy
        # collection (used by graph tests and older callers) share one active
        # source map and persistent revision.
        manifest_names = [names["legacy"]]
        self._manifest = _ManifestRepository(self._persist_dir, manifest_names)
        self._maintenance = _maintenance_lock_for(self._persist_dir)
        # The durable manifest token is read before choosing/creating a native
        # system.  Fresh construction therefore shares the same actual-system
        # identity check as a long-lived store's refresh path.
        self._chroma_token = _manifest_token(self._manifest.read())
        self._client = _fresh_chroma_client(
            self._persist_dir, self._chroma_token
        )
        existing = _existing_collections(self._client)
        for name in all_names:
            if name in existing:
                _validate_collection_schema(name, existing[name])
        self._stores: dict[str, ChromaStore] = {
            tier: ChromaStore(
                settings,
                embedding_function=self._embedding,
                persist_dir=self._persist_dir,
                logger=self._logger,
                collection_name=name,
                client=self._client,
                manifest_names=manifest_names,
            )
            for tier, name in names.items()
        }
        self._dense_generation = 0
        self._dense_recovery_lock = threading.Lock()

    @property
    def collection_name(self) -> str:
        return "tiered"

    @property
    def persist_dir(self) -> str:
        return self._persist_dir

    @property
    def revision(self) -> int:
        return int(self._manifest.read()["revision"])

    @property
    def epoch(self) -> str:
        return str(self._manifest.read()["epoch"])

    @property
    def collection_names(self) -> dict[str, str]:
        return dict(self._names)

    def _target(self, tier: Any) -> str:
        value = str(tier or "").upper()
        if value in self._TIERS:
            return value
        return "legacy"

    def reset(self) -> None:
        """Recreate every managed collection and bump the persistent revision."""
        with self._maintenance:
            self._ensure_chroma_current(self._manifest.read())
            for store in self._stores.values():
                store._client = self._client
                store._reset_collection()
            token = _manifest_token(self._manifest.reset())
            _bind_chroma_current(self._persist_dir, self._client, token)
            self._chroma_token = token
            for store in self._stores.values():
                store._chroma_token = token

    def _ensure_chroma_current(self, manifest: Mapping[str, Any]) -> None:
        """Reopen all shared tier handles after a commit from another process."""
        token = _manifest_token(manifest)
        if token == self._chroma_token:
            return
        with _CHROMA_REFRESH_GUARD:
            self._client = _fresh_chroma_client(self._persist_dir, token)
            for store in self._stores.values():
                store._client = self._client
                store._collection = store._open_collection()
                store._chroma_token = token
            self._chroma_token = token

    def _recover_dense_reader(
        self, observed_generation: int, *, query: str, k: int
    ) -> TieredSnapshot:
        """Open a fresh native system and validate two complete dense passes.

        Opening a new client clears Chroma's in-process HNSW pool.  Starting
        the retried tier search from scratch then rebuilds unpersisted small
        tiers from the durable log.  The two-pass probe catches a new pool
        collision before returning healthy-looking results to the caller.
        """
        with self._dense_recovery_lock:
            if self._dense_generation != observed_generation:
                return self.snapshot()
            last_error: Optional[BaseException] = None
            probe_k = max(1, int(k))
            for attempt in range(1, _DENSE_REOPEN_ATTEMPTS + 1):
                manifest = self._manifest.read()
                token = _manifest_token(manifest)
                client = _reopen_chroma_client(self._persist_dir, token)
                opened = {
                    tier: store._open_collection(client=client)
                    for tier, store in self._stores.items()
                }
                with _CHROMA_REFRESH_GUARD:
                    self._client = client
                    self._chroma_token = token
                    for tier, store in self._stores.items():
                        store._client = client
                        store._collection = opened[tier]
                        store._chroma_token = token
                    self._dense_generation += 1
                candidate = self.snapshot()
                try:
                    candidate._vector_search_once(query, probe_k)
                    candidate._vector_search_once(query, probe_k)
                except Exception as exc:  # noqa: BLE001
                    if not is_dense_reader_unavailable(exc):
                        raise
                    last_error = exc
                    continue
                self._logger.warning(
                    "Reopened the native Chroma system and recovered all dense "
                    "tier readers after a pool miss (attempt %d/%d)",
                    attempt,
                    _DENSE_REOPEN_ATTEMPTS,
                )
                return candidate
            raise DenseIndexUnavailableError(
                "dense index reader is still missing after "
                f"{_DENSE_REOPEN_ATTEMPTS} native reopen attempts; refusing BM25 fallback"
            ) from last_error

    def snapshot(self) -> TieredSnapshot:
        manifest = self._manifest.read()
        self._ensure_chroma_current(manifest)
        generations = frozenset(str(value) for value in manifest["sources"].values())
        counts = _active_row_counts(
            manifest,
            [self._names[tier] for tier in (*self._TIERS, "legacy")],
        )
        return TieredSnapshot(
            revision=int(manifest["revision"]),
            epoch=str(manifest["epoch"]),
            active_generations=generations,
            _collections={
                tier: store._collection for tier, store in self._stores.items()
            },
            _names=dict(self._names),
            _evidence=self._EVIDENCE,
            dense_generation=self._dense_generation,
            _counts=counts,
            _recovery_owner=self,
        )

    def count(self) -> int:
        return self.snapshot().count()

    def clause_index_count(self) -> int:
        return self.snapshot().clause_index_count()

    def aux_count(self) -> int:
        return self.snapshot().aux_count()

    def verify_integrity(self) -> int:
        """Explicit O(N) schema/logical-id validation across all active tiers."""
        return self.snapshot().verify_integrity()

    def _prepare_chunks(
        self,
        chunks: Iterable[TextChunkLike],
        *,
        forced_source: Optional[str] = None,
        forced_source_key: Optional[str] = None,
        corpus_version: Optional[str] = None,
    ) -> PreparedBatch:
        if forced_source is not None:
            forced_source = normalize_source_name(forced_source)
        if forced_source_key is not None:
            _normalize_explicit_source_key(forced_source_key)
        manifest = self._manifest.read()
        materialized = list(chunks)
        payloads: list[dict[str, Any]] = []
        for chunk in materialized:
            content = (chunk.content or "").strip()
            if not content:
                continue
            raw = dict(chunk.metadata)
            if forced_source is not None:
                source_name = forced_source
            else:
                source_name = normalize_source_name(
                    raw.get("source") if raw.get("source") is not None else ""
                )
            raw["source"] = source_name
            version = str(
                corpus_version
                or raw.get("corpus_version")
                or self._settings.corpus_version
                or "unknown"
            )
            raw["corpus_version"] = version
            target = self._target(raw.get("tier"))
            collection_name = self._names[target]
            source_key = _resolve_source_key(
                source_name, forced_source_key, raw
            )
            raw[_RAIL_SOURCE_KEY] = source_key
            payloads.append(
                {
                    "count": 0,
                    "source_key": source_key,
                    "source_name": source_name,
                    "content": content,
                    "raw": raw,
                    "version": version,
                    "target": target,
                    "collection": collection_name,
                }
            )
        # ChromaStore's builder only needs settings, embedding input metadata,
        # targets and collection names; use a lightweight proxy for the shared
        # preparation code while retaining Tiered's routing.
        builder = self._stores["legacy"]
        entries = builder._build_prepared_entries(payloads)
        return PreparedBatch(
            entries=entries,
            source_keys=tuple(sorted({entry.source_key for entry in entries})),
            target_collections=tuple(
                sorted({entry.collection_name for entry in entries})
            ),
            base_revision=int(manifest["revision"]),
            epoch=str(manifest["epoch"]),
        )

    def prepare_chunks(
        self,
        chunks: Iterable[TextChunkLike],
        source_name: Optional[str] = None,
        *,
        corpus_version: Optional[str] = None,
        source_key: Optional[str] = None,
    ) -> PreparedBatch:
        """Preflight one source (or inferred sources) without any persistence."""
        return self._prepare_chunks(
            chunks,
            forced_source=source_name,
            forced_source_key=source_key,
            corpus_version=corpus_version,
        )

    def _embed_and_validate(self, prepared: PreparedBatch) -> list[list[float]]:
        entries = prepared.entries
        if not entries:
            return []
        vectors = embed_documents_with_cache(
            self._embedding,
            [entry.embedding_text for entry in entries],
            [entry.chunk_id for entry in entries],
            [entry.corpus_version for entry in entries],
            cache_root=self._settings.embedding_cache_dir,
            contextual=bool(self._settings.contextual_chunk),
            logger_override=self._logger,
        )
        return _validate_vectors(
            vectors,
            len(entries),
            int(getattr(self._embedding, "dim", 0) or 0),
        )

    def stage(self, prepared: PreparedBatch) -> StagedGeneration:
        """Compute/validate every vector before writing inactive rows in tiers."""
        if not prepared.entries:
            raise ValueError("cannot stage an empty prepared batch")
        with self._maintenance:
            vectors = self._embed_and_validate(prepared)
            generations = {
                source: f"g{prepared.base_revision + 1:08d}-{uuid.uuid4().hex}"
                for source in prepared.source_keys
            }
            collections = {
                tier: store._collection for tier, store in self._stores.items()
            }
            first = self._stores["legacy"]
            first._upsert_entries(
                prepared.entries,
                vectors,
                generations,
                collection_for=lambda entry: collections[entry.target],
            )
            return StagedGeneration(
                generation_by_source=generations,
                source_keys=prepared.source_keys,
                target_collections=prepared.target_collections,
                base_revision=prepared.base_revision,
                epoch=prepared.epoch,
                written_chunks=len(prepared.entries),
                physical_ids_by_collection=_physical_ids_by_collection(
                    prepared.entries, generations
                ),
                row_counts=_row_counts_by_generation(
                    prepared.entries, generations
                ),
            )

    def commit(
        self, staged: StagedGeneration, *, full_snapshot: bool = False
    ) -> CommitResult:
        """Publish all prepared sources in one filesystem-atomic manifest write."""
        with self._maintenance:
            collections = {
                store._collection_name: store._collection
                for store in self._stores.values()
            }
            result = self._stores["legacy"]._commit_manifest(
                staged,
                full_snapshot=full_snapshot,
                collections_by_name=collections,
            )
            token = (result.epoch, result.revision)
            self._chroma_token = token
            for store in self._stores.values():
                store._chroma_token = token
            return result

    def add_chunks(
        self,
        chunks: Iterable[TextChunkLike],
        source_name: str,
        *,
        source_key: Optional[str] = None,
    ) -> int:
        """Safe legacy/HTTP entry point: atomically replace one source, any tier."""
        with self._maintenance:
            prepared = self._prepare_chunks(
                chunks,
                forced_source=source_name,
                forced_source_key=source_key,
            )
            if not prepared.entries:
                return 0
            staged = self.stage(prepared)
            result = self.commit(staged, full_snapshot=False)
            return result.written_chunks

    def replace_version(
        self,
        chunks: Iterable[TextChunkLike],
        corpus_version: str,
        *,
        full_snapshot: bool = False,
    ) -> int:
        """Atomically replace every source represented in ``chunks``.

        Scope is the batch's source documents across *all* tiers, never an
        implicit tier-wide version prune. Missing sources are removed only when
        the caller explicitly passes ``full_snapshot=True``. An empty batch is
        rejected without changing active state.
        """
        materialized = list(chunks)
        with self._maintenance:
            prepared = self._prepare_chunks(
                materialized,
                corpus_version=corpus_version,
            )
            if not prepared.entries:
                raise ValueError(
                    "refusing to replace versions with an empty chunk batch; "
                    "the active store was not changed"
                )
            staged = self.stage(prepared)
            result = self.commit(staged, full_snapshot=full_snapshot)
            return result.written_chunks

    def all_chunks(
        self,
        *,
        include_aux: bool = False,
        include_clause_index: bool = False,
        include_original: bool = False,
    ) -> list[ChunkRecord]:
        return self.snapshot().all_chunks(
            include_aux=include_aux,
            include_clause_index=include_clause_index,
            include_original=include_original,
        )

    def aux_chunks(self) -> list[ChunkRecord]:
        return self.snapshot().aux_chunks()

    def clause_index_chunks(self) -> list[ChunkRecord]:
        return self.snapshot().clause_index_chunks()

    def vector_search(self, query: str, k: int) -> list[VectorHit]:
        return self.snapshot().vector_search(query, k)

    def dense_readiness(
        self, query: str = "铁路标准 健康检查", k: int = 1
    ) -> dict[str, Any]:
        """Exercise the native dense readers twice and report readiness.

        The first pass loads every active evidence tier into Chroma's HNSW
        pool; the second pass fails if a pool collision evicted one of the
        unpersisted small tiers.  A recoverable miss triggers the same bounded
        native reopen used by normal dense retrieval.
        """
        started = time.perf_counter()
        try:
            snapshot = self.snapshot()
            if snapshot.count() == 0:
                return {
                    "ready": True,
                    "status": "empty",
                    "checked": True,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            snapshot.vector_search(query, k)
            self.snapshot().vector_search(query, k)
            return {
                "ready": True,
                "status": "ready",
                "checked": True,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except DenseIndexUnavailableError:
            self._logger.error("dense health probe failed: reader unavailable")
            return {
                "ready": False,
                "status": "unavailable",
                "checked": True,
                "error": "dense_index_unavailable",
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except Exception as exc:  # noqa: BLE001 - health must fail closed
            self._logger.warning("dense health probe failed: %s", type(exc).__name__)
            return {
                "ready": False,
                "status": "unavailable",
                "checked": True,
                "error": "dense_probe_failed",
                "error_type": type(exc).__name__,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }

    def collection_counts(self) -> dict[str, int]:
        snapshot = self.snapshot()
        return {
            self._names[tier]: snapshot._count_tier(tier)
            for tier in (*self._TIERS, "legacy")
        }

    def stats(self) -> dict[str, Any]:
        snapshot = self.snapshot()
        return {
            "collection": "tiered",
            "chunks": snapshot.count(),
            "aux_chunks": snapshot.aux_count(),
            "clause_index_chunks": snapshot.clause_index_count(),
            "persist_dir": self._persist_dir,
            "embedding": describe_embedding(self._embedding),
            "collections": self.collection_counts(),
            "tiers": {
                tier: self._names[tier] for tier in (*self._TIERS, "legacy")
            },
            "revision": snapshot.revision,
            "epoch": snapshot.epoch,
        }

    def storage_diagnostics(self) -> dict[str, Any]:
        """Report active logical counts and invisible inactive garbage."""
        manifest = self._manifest.read()
        active = {str(value) for value in manifest["sources"].values()}
        total = 0
        inactive = 0
        for store in self._stores.values():
            rows = _all_raw_rows(store._collection)
            total += len(rows)
            inactive += sum(
                1 for _stored_id, metadata in rows
                if str(metadata.get(_RAIL_GENERATION) or "") not in active
            )
        return {
            "revision": int(manifest["revision"]),
            "epoch": str(manifest["epoch"]),
            "sources": len(manifest["sources"]),
            "active_generations": len(active),
            "managed_collections": [self._names[tier] for tier in (*self._TIERS, "legacy")],
            "active_chunks": total - inactive,
            "inactive_chunks": inactive,
        }

    def gc_inactive(self) -> int:
        """Idempotent online-maintenance GC serialized with every writer.

        The whole window holds the shared maintenance lock.  Old-snapshot
        readers have no lease and are still not coordinated: wait for them
        before calling this maintenance operation.
        """
        with self._maintenance:
            manifest = self._manifest.read()
            active = {str(value) for value in manifest["sources"].values()}
            removed = 0
            for store in self._stores.values():
                stale = _inactive_rows(store._collection, active)
                for start in range(0, len(stale), _READ_PAGE_SIZE):
                    store._collection.delete(ids=stale[start : start + _READ_PAGE_SIZE])
                removed += len(stale)
            if removed:
                self._logger.info("GC removed %d inactive chunks across tiers", removed)
            return removed


def _validate_vectors(
    vectors: Any,
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    if vectors is None:
        raise ValueError("embedding backend returned no vectors")
    try:
        count = len(vectors)
    except TypeError as exc:
        raise ValueError("embedding backend returned a non-sequence") from exc
    if count != expected_count:
        raise ValueError(
            f"embedding backend returned {count} vectors for {expected_count} inputs"
        )
    validated: list[list[float]] = []
    actual_dim = 0
    for index, vector in enumerate(vectors):
        if vector is None or not hasattr(vector, "__len__") or len(vector) == 0:
            raise ValueError(f"embedding backend returned an empty vector at position {index}")
        values = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"embedding backend returned non-finite values at position {index}"
            )
        if expected_dim and len(values) != expected_dim:
            raise ValueError(
                f"embedding dimension mismatch at position {index}: "
                f"expected {expected_dim}, got {len(values)}"
            )
        if actual_dim and len(values) != actual_dim:
            raise ValueError(
                f"embedding backend returned inconsistent dimensions: "
                f"{actual_dim} then {len(values)}"
            )
        actual_dim = len(values)
        validated.append(values)
    return validated


def reset_store(settings: Settings) -> None:
    """Drop all managed collections and advance the persistent manifest epoch.

    This entry point also works when the existing collections use the legacy
    schema and therefore cannot be opened by a normal ``TieredCorpusStore``.
    """
    names = {
        "A": settings.standards_full_collection,
        "B": settings.amendments_collection,
        "C": settings.catalog_collection,
        "D": settings.aux_collection,
        "legacy": settings.collection_name,
    }
    with _maintenance_lock_for(settings.chroma_persist_dir):
        repository = _ManifestRepository(
            settings.chroma_persist_dir, [settings.collection_name]
        )
        client = _fresh_chroma_client(
            settings.chroma_persist_dir, _manifest_token(repository.read())
        )
        for name in names.values():
            try:
                client.delete_collection(name)
            except Exception:  # noqa: BLE001 - missing collection is fine
                pass
        repository.reset()
        _forget_chroma_system(settings.chroma_persist_dir)
        get_store.cache_clear()


@lru_cache(maxsize=4)
def get_store(settings: Settings) -> TieredCorpusStore:
    """Return a cached store; commits remain visible through the shared manifest."""
    return TieredCorpusStore(settings)
