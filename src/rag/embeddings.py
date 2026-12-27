"""Embedding backends for the Chroma collection.

Chroma calls the embedding function in two shapes: ``__call__`` / ``embed_query``
with a list of strings, both expected to return a list of vectors. The hashing
backend is fully offline and deterministic; it exists so a fresh clone can run
the full pipeline, the evaluation suite and CI without an API key.

The OpenAI-compatible backend deliberately uses ``urllib`` instead of pulling
another SDK: any gateway exposing ``POST /embeddings`` works, including
self-hosted bge / TEI / vLLM deployments.

The optional BGE backend loads a local sentence-transformers model from
``models/<name>`` and stores semantic vectors in a per-model/per-version cache
under ``data/embeddings_cache``.  It is opt-in so the default offline path
remains dependency-light.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..config import Settings
from ..external_ai import ExternalAIBlockedError, external_ai_allowed
from .text import HASH_VECTOR_DIMS, hash_vector, l2_normalize, tokenize

logger = logging.getLogger(__name__)

_WARNED_HASHING = False
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = PROJECT_ROOT / "models"
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
_MODEL_ALLOW_PATTERNS = [
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "model.safetensors",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "sentencepiece.bpe.model",
    "1_Pooling/*",
    "2_Normalize/*",
]
_TABLE_CAPTION_RE = re.compile(
    r"^\s*表\s*([A-Z]?(?:\d+)(?:\.\d+)*(?:[-—–]\d+)?)\s*(.*)$"
)


class HashingEmbeddingFunction:
    """Deterministic character-ngram hashing embeddings (Chroma-compatible).

    Args:
        dims: Vector dimension.
        quiet: Suppress the one-time degradation warning (used by tests).
    """

    def __init__(self, dims: int = HASH_VECTOR_DIMS, quiet: bool = False) -> None:
        global _WARNED_HASHING
        if dims <= 0:
            raise ValueError("dims must be positive")
        self._dims = dims
        if not quiet and not _WARNED_HASHING:
            _WARNED_HASHING = True
            logger.warning(
                "Embedding backend: hashing-%d (no API key / EMBEDDING_BACKEND=hashing). "
                "Semantic matches are lexical only; configure EMBEDDING_BASE_URL and "
                "EMBEDDING_MODEL for real embeddings.",
                dims,
            )

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents.

        Args:
            input: Document texts.

        Returns:
            list[list[float]]: One vector per document.
        """
        return [hash_vector(tokenize(text), self._dims) for text in input]

    def embed_documents(self, input: Sequence[str]) -> list[list[float]]:
        """Alias of ``__call__`` kept for Chroma compatibility."""
        return self.__call__(input)

    def embed_query(self, input: Sequence[str]) -> list[list[float]]:
        """Embed a batch of queries (Chroma passes a one-element list)."""
        return self.__call__(input)

    def name(self) -> str:
        """Return the Chroma function name."""
        return f"hashing-{self._dims}"

    def get_config(self) -> dict[str, Any]:
        """Return the persisted configuration."""
        return {"dims": self._dims}

    def validate_config(self, config: dict[str, Any]) -> None:
        """Validate a persisted configuration (Chroma protocol hook)."""
        dims = int(config.get("dims", 0))
        if dims <= 0:
            raise ValueError("hashing embedding config requires a positive 'dims'")

    def is_legacy(self) -> bool:
        """Whether this is a pre-config embedding function (always False)."""
        return False

    @property
    def dim(self) -> int:
        """Vector dimension."""
        return self._dims

    @property
    def is_semantic(self) -> bool:
        """Whether the vectors carry semantic (model) information."""
        return False


class OpenAICompatibleEmbeddingFunction:
    """Embedding function for any OpenAI-compatible ``/embeddings`` endpoint.

    Args:
        base_url: Gateway root or full ``/embeddings`` URL.
        model: Embedding model name.
        api_key: Optional bearer token.
        dims: Declared dimension (0 = learn it from the first response).
        timeout: Request timeout in seconds.
        quiet: Suppress logging (used by tests).
        allow_external_ai: Explicit startup-policy grant.  Defaults to False,
            so even a directly constructed function cannot issue a request
            accidentally.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        dims: int = 0,
        timeout: float = 30.0,
        quiet: bool = False,
        allow_external_ai: bool = False,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not model:
            raise ValueError("model is required")
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._dims = int(dims)
        self._timeout = timeout
        self._external_ai_permitted = bool(allow_external_ai)
        if not quiet:
            logger.info("Embedding backend: %s (%s)", self.name(), self._base_url)

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts.

        Args:
            input: Document texts.

        Returns:
            list[list[float]]: One normalised vector per text.

        Raises:
            RuntimeError: If the gateway returns an unexpected payload.
            ExternalAIBlockedError: If paid/external AI was not explicitly
                enabled by the startup process environment.
        """
        if not self._external_ai_permitted:
            raise ExternalAIBlockedError(
                "external embedding request blocked: set ALLOW_EXTERNAL_AI=1 "
                "in the startup process environment"
            )
        endpoint = (
            self._base_url
            if self._base_url.endswith("/embeddings")
            else f"{self._base_url}/embeddings"
        )
        payload = json.dumps(
            {"model": self._model, "input": list(input)}, ensure_ascii=False
        ).encode("utf-8")
        request = urllib.request.Request(endpoint, data=payload, method="POST")
        request.add_header("Content-Type", "application/json")
        if self._api_key:
            request.add_header("Authorization", f"Bearer {self._api_key}")

        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310
                body = json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - surface a readable message
            raise RuntimeError(f"embedding request failed: {exc}") from exc

        items = sorted(body.get("data") or [], key=lambda item: item.get("index", 0))
        if len(items) != len(input):
            raise RuntimeError(
                f"embedding endpoint returned {len(items)} vectors for {len(input)} inputs"
            )
        vectors = [l2_normalize([float(value) for value in item["embedding"]]) for item in items]
        if vectors and not self._dims:
            self._dims = len(vectors[0])
        return vectors

    def embed_documents(self, input: Sequence[str]) -> list[list[float]]:
        """Alias of ``__call__`` kept for Chroma compatibility."""
        return self.__call__(input)

    def embed_query(self, input: Sequence[str]) -> list[list[float]]:
        """Embed a batch of queries."""
        return self.__call__(input)

    def name(self) -> str:
        """Return the Chroma function name."""
        return f"openai-compatible:{self._model}"

    def get_config(self) -> dict[str, Any]:
        """Return the persisted configuration (never the API key)."""
        return {"base_url": self._base_url, "model": self._model}

    def validate_config(self, config: dict[str, Any]) -> None:
        """Validate a persisted configuration (Chroma protocol hook)."""
        if not config.get("base_url") or not config.get("model"):
            raise ValueError("embedding config requires 'base_url' and 'model'")

    def is_legacy(self) -> bool:
        """Whether this is a pre-config embedding function (always False)."""
        return False

    @property
    def dim(self) -> int:
        """Declared or inferred vector dimension."""
        return self._dims

    @property
    def is_semantic(self) -> bool:
        """Whether the vectors carry semantic (model) information."""
        return True


def _infer_encoder_dim(encoder: Any) -> int:
    """Best-effort dimension inference for a sentence-transformers encoder."""
    for attribute in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        getter = getattr(encoder, attribute, None)
        if not callable(getter):
            continue
        try:
            value = getter()
            if value:
                return int(value)
        except Exception:  # noqa: BLE001 - fake/test encoders may vary
            continue
    return int(getattr(encoder, "dim", 0) or 0)


def ensure_model_dir(model: str, *, quiet: bool = False) -> Path:
    """Return a local model directory, downloading into ``models/<name>`` if needed.

    ``HF_ENDPOINT`` is honoured by ``huggingface_hub``; the download timeout is
    bounded by ``HF_HUB_DOWNLOAD_TIMEOUT`` (default 120 s per request).
    """
    candidate = Path(model)
    if candidate.exists() and candidate.is_dir():
        return candidate
    short_name = model.rsplit("/", 1)[-1]
    target = MODEL_ROOT / short_name
    if (target / "config.json").exists():
        return target
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - only when bge is requested
        raise RuntimeError(
            "EMBEDDING_BACKEND=bge requires huggingface_hub (installed with sentence-transformers)"
        ) from exc
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    target.mkdir(parents=True, exist_ok=True)
    if not quiet:
        logger.info(
            "Downloading embedding model %s to %s (HF_ENDPOINT=%s)",
            model,
            target,
            os.getenv("HF_ENDPOINT") or "default",
        )
    snapshot_download(
        repo_id=model,
        local_dir=str(target),
        allow_patterns=_MODEL_ALLOW_PATTERNS,
    )
    if not (target / "config.json").exists():  # pragma: no cover - defensive
        raise RuntimeError(f"model download did not produce {target / 'config.json'}")
    return target


def _load_sentence_transformer(model_path: str, device: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "EMBEDDING_BACKEND=bge requires sentence-transformers; "
            "install it with `pip install sentence-transformers`"
        ) from exc
    return SentenceTransformer(str(model_path), device=device)


def _encode_texts(
    encoder: Any,
    texts: Sequence[str],
    *,
    batch_size: int,
) -> list[list[float]]:
    if not texts:
        return []
    vectors = encoder.encode(
        list(texts),
        batch_size=max(1, int(batch_size)),
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [
        l2_normalize([float(value) for value in vector])
        for vector in vectors
    ]


def _embed_texts(function: Any, texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []
    method = getattr(function, "embed_documents", None)
    vectors = method(list(texts)) if callable(method) else function(list(texts))
    return [l2_normalize([float(value) for value in vector]) for vector in vectors]


class BgeEmbeddingFunction:
    """Local BGE embeddings through sentence-transformers.

    Documents are embedded without an instruction; queries receive the BGE
    retrieval instruction.  The vector dimension is inferred from the model so
    the persisted Chroma metadata can reject a mismatched ``EMBEDDING_DIM``.
    """

    def __init__(
        self,
        *,
        model: str = "BAAI/bge-small-zh-v1.5",
        model_path: Optional[str] = None,
        device: str = "cpu",
        batch_size: int = 32,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
        declared_dim: int = 0,
        encoder: Any = None,
        dims: int = 0,
        quiet: bool = False,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        self._model_id = model
        self._device = device or "cpu"
        self._batch_size = max(1, int(batch_size))
        self._query_instruction = query_instruction
        if encoder is None:
            resolved = model_path or str(ensure_model_dir(model, quiet=quiet))
            encoder = _load_sentence_transformer(resolved, self._device)
        self._encoder = encoder
        self._dims = _infer_encoder_dim(encoder) or int(dims or 0)
        if self._dims <= 0:
            raise ValueError("could not infer embedding dimension for BGE model")
        if declared_dim and int(declared_dim) != self._dims:
            raise ValueError(
                f"EMBEDDING_DIM={declared_dim} does not match model dimension {self._dims} "
                f"for {self._model_id}"
            )
        if not quiet:
            logger.info(
                "Embedding backend: %s (dim=%d, device=%s, batch_size=%d)",
                self.name(),
                self._dims,
                self._device,
                self._batch_size,
            )

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        """Embed documents without the query instruction."""
        return self.embed_documents(input)

    def embed_documents(self, input: Sequence[str]) -> list[list[float]]:
        """Embed document texts (no retrieval instruction)."""
        return _encode_texts(self._encoder, input, batch_size=self._batch_size)

    def embed_query(self, input: Sequence[str] | str) -> list[list[float]]:
        """Embed queries with the BGE retrieval instruction."""
        texts = [input] if isinstance(input, str) else list(input)
        prefixed = [
            f"{self._query_instruction}{text}" for text in texts
        ]
        return _encode_texts(self._encoder, prefixed, batch_size=self._batch_size)

    def name(self) -> str:
        """Return the Chroma function name, including the model id."""
        return f"bge:{self._model_id}"

    def get_config(self) -> dict[str, Any]:
        """Return persisted configuration (never model weights)."""
        return {
            "model": self._model_id,
            "device": self._device,
            "batch_size": self._batch_size,
            "query_instruction": self._query_instruction,
        }

    def validate_config(self, config: dict[str, Any]) -> None:
        """Validate a persisted configuration."""
        if not config.get("model"):
            raise ValueError("bge embedding config requires 'model'")

    def is_legacy(self) -> bool:
        """Whether this is a pre-config embedding function (always False)."""
        return False

    @property
    def dim(self) -> int:
        """Inferred vector dimension."""
        return self._dims

    @property
    def is_semantic(self) -> bool:
        """Whether the vectors carry semantic (model) information."""
        return True

    @property
    def query_instruction(self) -> str:
        """Instruction prepended to queries."""
        return self._query_instruction


_CACHE_SCHEMA = "rail-crag.embedding-cache/v2"


def _cache_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _function_config(function: Any) -> dict[str, Any]:
    getter = getattr(function, "get_config", None)
    if callable(getter):
        try:
            value = getter()
            if isinstance(value, dict):
                return value
        except Exception:  # noqa: BLE001 - config is optional cache identity input
            pass
    return {}


def embedding_cache_key(
    function: Any,
    text: str,
    corpus_version: str,
    *,
    contextual: bool,
) -> str:
    """Return a key bound to backend/config/dim/variant/version and full text."""
    identity = {
        "schema": _CACHE_SCHEMA,
        "backend": str(getattr(function, "name", lambda: "unknown")()),
        "dim": int(getattr(function, "dim", 0) or 0),
        "config": _function_config(function),
        "contextual": bool(contextual),
        "corpus_version": str(corpus_version or "unknown"),
    }
    payload = {
        "fingerprint": hashlib.sha256(_cache_json(identity).encode("utf-8")).hexdigest(),
        "text": text,
    }
    return hashlib.sha256(_cache_json(payload).encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Atomic, self-contained ``.npz`` cache for one model/version/variant.

    Keys are full embedding-input fingerprints, not logical chunk ids. Vectors
    and keys are validated together on load; a corrupt or schema-mismatched
    file is ignored and replaced on the next successful save.
    """

    def __init__(self, directory: str | Path, corpus_version: str) -> None:
        self._directory = Path(directory)
        safe_version = re.sub(r"[^0-9A-Za-z._-]+", "_", str(corpus_version or "unknown"))
        self._vectors_path = self._directory / f"{safe_version}.npz"
        self._ids: list[str] = []
        self._index: dict[str, int] = {}
        self._vectors: Optional[np.ndarray] = None
        self._load()

    @property
    def vectors_path(self) -> Path:
        """Path of the single self-contained cache artifact."""
        return self._vectors_path

    def _load(self) -> None:
        if not self._vectors_path.exists():
            return
        try:
            with np.load(self._vectors_path, allow_pickle=False) as archive:
                schema = str(archive["schema"].item())
                keys_array = np.asarray(archive["keys"])
                vectors = np.asarray(archive["vectors"], dtype=np.float32)
            keys = [str(item) for item in keys_array.tolist()]
            if (
                schema != _CACHE_SCHEMA
                or not keys
                or len(keys) != len(set(keys))
                or vectors.ndim != 2
                or vectors.shape[0] != len(keys)
                or vectors.shape[1] <= 0
                or not bool(np.isfinite(vectors).all())
            ):
                raise ValueError("cache schema/shape/finite checks failed")
            self._ids = keys
            self._index = {key: index for index, key in enumerate(keys)}
            self._vectors = vectors
        except Exception as exc:  # noqa: BLE001 - a corrupt cache is ignored
            logger.warning("Ignoring corrupt embedding cache %s: %s", self._vectors_path, exc)
            self._ids = []
            self._index = {}
            self._vectors = None

    def lookup(self, cache_key: str) -> Optional[list[float]]:
        """Return a cached vector for one cache key, if present."""
        index = self._index.get(cache_key)
        if index is None or self._vectors is None:
            return None
        return [float(value) for value in self._vectors[index]]

    def put(self, cache_keys: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        """Insert or update vectors, keeping the matrix aligned with keys."""
        if not cache_keys:
            return
        incoming = np.asarray(vectors, dtype=np.float32)
        if (
            incoming.ndim != 2
            or incoming.shape[0] != len(cache_keys)
            or incoming.shape[1] <= 0
            or not bool(np.isfinite(incoming).all())
        ):
            raise ValueError("vector batch does not align with cache keys")
        new_ids: list[str] = []
        new_vectors: list[np.ndarray] = []
        for cache_key, vector in zip(cache_keys, incoming):
            index = self._index.get(cache_key)
            if index is not None and self._vectors is not None:
                self._vectors[index] = vector
            else:
                new_ids.append(cache_key)
                new_vectors.append(vector)
        if new_ids:
            block = np.vstack(new_vectors)
            if self._vectors is None:
                self._vectors = block
            else:
                self._vectors = np.vstack([self._vectors, block])
            start = len(self._ids)
            self._ids.extend(new_ids)
            for offset, cache_key in enumerate(new_ids):
                self._index[cache_key] = start + offset

    def save(self) -> None:
        """Publish keys+vectors as one self-contained file via atomic replace."""
        if self._vectors is None or not self._ids:
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=".embedding-cache-", suffix=".tmp", dir=str(self._directory)
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez(
                    handle,
                    schema=np.asarray(_CACHE_SCHEMA),
                    keys=np.asarray(self._ids, dtype=str),
                    vectors=self._vectors,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self._vectors_path)
        finally:
            if os.path.exists(temporary):
                try:
                    os.unlink(temporary)
                except OSError:
                    pass


def cache_model_slug(function: Any) -> str:
    """Return a filesystem-safe directory name for an embedding function."""
    name = str(getattr(function, "name", lambda: "unknown")())
    if name.startswith("bge:"):
        return name.split(":", 1)[1].rsplit("/", 1)[-1]
    if name.startswith("openai-compatible:"):
        return name.split(":", 1)[1].replace("/", "__")
    return name.replace("/", "__").replace(":", "_")


def embed_documents_with_cache(
    function: Any,
    texts: Sequence[str],
    chunk_ids: Sequence[str],
    corpus_versions: Sequence[str],
    *,
    cache_root: str,
    contextual: bool,
    logger_override: Optional[logging.Logger] = None,
) -> list[list[float]]:
    """Embed texts, reusing a semantically-keyed disk cache when valid.

    The cache is an optimization only: a missing/corrupt file, a key mismatch or
    a failed save degrades to recomputation/fresh vectors and never changes the
    dimensions or provenance of the vector returned for the actual input text.
    """
    log = logger_override or logger
    if not texts:
        return []
    semantic = bool(getattr(function, "is_semantic", False))
    if not semantic or not cache_root:
        return _embed_texts(function, texts)
    variant = "contextual" if contextual else ""
    slug = cache_model_slug(function)
    results: list[Optional[list[float]]] = [None] * len(texts)
    groups: dict[str, list[int]] = {}
    for index, version in enumerate(corpus_versions):
        groups.setdefault(str(version or "unknown"), []).append(index)
    hits = 0
    misses = 0
    expected_dim = int(getattr(function, "dim", 0) or 0)
    for version, indices in groups.items():
        directory = Path(cache_root) / slug
        if variant:
            directory = directory / variant
        cache = EmbeddingCache(directory, version)
        keys_by_index: dict[int, str] = {}
        missing_by_key: dict[str, int] = {}
        for index in indices:
            key = embedding_cache_key(
                function,
                str(texts[index]),
                version,
                contextual=contextual,
            )
            keys_by_index[index] = key
            cached = cache.lookup(key)
            if cached is None or not _cache_vector_is_valid(cached, expected_dim):
                missing_by_key.setdefault(key, index)
            else:
                results[index] = cached
                hits += 1
        if missing_by_key:
            ordered_keys = list(missing_by_key)
            fresh = _embed_texts(
                function, [texts[missing_by_key[key]] for key in ordered_keys]
            )
            fresh = _validated_fresh_vectors(fresh, len(ordered_keys), expected_dim)
            try:
                cache.put(ordered_keys, fresh)
                cache.save()
            except Exception as exc:  # noqa: BLE001 - cache write is best effort
                log.warning(
                    "Embedding cache save ignored for %s: %s",
                    cache.vectors_path,
                    exc,
                )
            for key, vector in zip(ordered_keys, fresh):
                for index in indices:
                    if keys_by_index[index] == key:
                        results[index] = vector
                        misses += 1
    log.info(
        "embedding cache: %d hits, %d misses (model=%s, variant=%s)",
        hits,
        misses,
        slug,
        variant or "base",
    )
    return [vector if vector is not None else [] for vector in results]


def _cache_vector_is_valid(vector: Any, expected_dim: int) -> bool:
    if vector is None:
        return False
    try:
        values = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(
        values.ndim == 1
        and values.size > 0
        and (not expected_dim or values.size == expected_dim)
        and np.isfinite(values).all()
    )


def _validated_fresh_vectors(
    fresh: Any, expected_count: int, expected_dim: int
) -> list[list[float]]:
    if fresh is None:
        raise ValueError("embedding backend returned no vectors")
    try:
        count = len(fresh)
    except TypeError as exc:
        raise ValueError("embedding backend returned a non-sequence") from exc
    if count != expected_count:
        raise ValueError(
            f"embedding backend returned {count} vectors for {expected_count} inputs"
        )
    validated: list[list[float]] = []
    actual_dim = 0
    for index, vector in enumerate(fresh):
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid embedding vector at position {index}") from exc
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError(f"empty or non-finite embedding vector at position {index}")
        if expected_dim and len(values) != expected_dim:
            raise ValueError(
                f"embedding dimension mismatch at position {index}: "
                f"expected {expected_dim}, got {len(values)}"
            )
        if actual_dim and len(values) != actual_dim:
            raise ValueError("embedding backend returned inconsistent dimensions")
        actual_dim = len(values)
        validated.append(values)
    return validated


def _chapter_title_from_metadata(metadata: dict[str, Any]) -> str:
    section_path = str(metadata.get("section_path") or metadata.get("path") or "")
    parts = [part.strip() for part in section_path.split(">") if part.strip()]
    if any("局部修订条文" in part for part in parts):
        return "局部修订条文"
    if len(parts) >= 2:
        return parts[1]
    return ""


def _table_title(content: str, metadata: dict[str, Any]) -> str:
    title = str(metadata.get("table_title") or "").strip()
    if title:
        return title
    for line in content.splitlines():
        match = _TABLE_CAPTION_RE.match(line)
        if match:
            return match.group(2).strip()
    return ""


def build_contextual_prefix(
    content: str,
    metadata: dict[str, Any],
    *,
    max_first_sentence: int = 120,
) -> str:
    """Build the deterministic embedding-only prefix from Revision-2 metadata."""
    chunk_type = str(metadata.get("chunk_type") or "")
    if chunk_type == "clause_index":
        return ""
    standard_no = str(metadata.get("standard_no") or "").strip()
    table_no = str(metadata.get("table_no") or "").strip()
    if chunk_type == "table" or table_no:
        table_title = _table_title(content, metadata)
        page = (
            metadata.get("page_start")
            if metadata.get("page_start") not in (None, "")
            else metadata.get("page")
        )
        prefix = " ".join(
            part for part in (standard_no, table_no, table_title) if part
        ).strip()
        if page not in (None, ""):
            prefix = f"{prefix}（第 {page} 页）"
        return prefix.strip()
    chapter = _chapter_title_from_metadata(metadata)
    base = " ".join(part for part in (standard_no, chapter) if part).strip()
    parent_clause = str(metadata.get("parent_clause") or "").strip()
    parent_title = str(metadata.get("parent_title") or "").strip()
    parent_sentence = str(metadata.get("parent_first_sentence") or "").strip()
    if len(parent_sentence) > max_first_sentence:
        parent_sentence = parent_sentence[:max_first_sentence]
    parent_heading = " ".join(
        part for part in (parent_clause, parent_title) if part
    ).strip()
    if not parent_heading and not parent_sentence:
        return base
    context = (
        f"{parent_heading}：{parent_sentence}"
        if parent_heading and parent_sentence
        else parent_heading or parent_sentence
    )
    return f"{base} > {context}".strip() if base else context


def build_embedding_input(
    content: str,
    metadata: dict[str, Any],
    *,
    contextual: bool,
) -> tuple[str, str]:
    """Return ``(embedding_text, prefix)``; content itself is never changed."""
    if not contextual:
        return content, ""
    prefix = build_contextual_prefix(content, metadata)
    if not prefix:
        return content, ""
    return f"{prefix}\n{content}", prefix


def build_embedding_function(
    settings: Settings,
    *,
    backend: str | None = None,
    quiet: bool = False,
) -> Any:
    """Build the embedding function described by the settings.

    ``auto`` prefers a configured embedding gateway and falls back to hashing
    with a visible warning; ``openai`` without an endpoint is a configuration
    error rather than a silent downgrade.

    Args:
        settings: Runtime settings.
        backend: Optional override (``auto``/``hashing``/``openai``/``bge``).
        quiet: Suppress logging.

    Returns:
        Any: Chroma-compatible embedding function.

    Raises:
        ValueError: If ``openai`` is requested without an endpoint and model.
    """
    selected = (backend or settings.embedding_backend).lower()

    if selected == "hashing":
        return HashingEmbeddingFunction(quiet=quiet)

    if selected == "bge":
        return BgeEmbeddingFunction(
            model=settings.embedding_model,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            declared_dim=settings.embedding_dim,
            quiet=quiet,
        )

    if selected == "openai":
        base_url = settings.embedding_base_url
        if base_url:
            if not external_ai_allowed(settings):
                logger.warning(
                    "ALLOW_EXTERNAL_AI is disabled; using deterministic hashing "
                    "embeddings instead of the configured external endpoint"
                )
                return HashingEmbeddingFunction(quiet=quiet)
            return OpenAICompatibleEmbeddingFunction(
                base_url=base_url,
                model=settings.embedding_model,
                api_key=settings.embedding_api_key,
                dims=settings.embedding_dim,
                quiet=quiet,
                allow_external_ai=True,
            )
        raise ValueError(
            "EMBEDDING_BACKEND=openai requires EMBEDDING_BASE_URL (and EMBEDDING_MODEL)"
        )

    if (
        settings.embedding_base_url
        and settings.embedding_model
        and external_ai_allowed(settings)
    ):
        return OpenAICompatibleEmbeddingFunction(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            dims=settings.embedding_dim,
            quiet=quiet,
            allow_external_ai=True,
        )

    if not quiet:
        if settings.embedding_base_url and settings.embedding_model:
            logger.warning(
                "ALLOW_EXTERNAL_AI is disabled; using deterministic hashing "
                "embeddings instead of the configured external endpoint"
            )
        else:
            logger.info(
                "No embedding endpoint configured; using deterministic hashing vectors"
            )
    return HashingEmbeddingFunction(quiet=quiet)


def describe_embedding(function: Any) -> dict[str, Any]:
    """Return JSON-serialisable metadata for health checks.

    Args:
        function: Embedding function.

    Returns:
        dict[str, Any]: Backend name, dimension and semantic flag.
    """
    return {
        "backend": str(getattr(function, "name", lambda: "unknown")()),
        "dim": int(getattr(function, "dim", 0) or 0),
        "semantic": bool(getattr(function, "is_semantic", False)),
    }
