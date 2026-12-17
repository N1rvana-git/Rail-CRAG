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

import json
import logging
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..config import Settings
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
        """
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


class EmbeddingCache:
    """Disk cache mapping chunk ids to vectors for one model/version/variant."""

    def __init__(self, directory: str | Path, corpus_version: str) -> None:
        self._directory = Path(directory)
        safe_version = re.sub(r"[^0-9A-Za-z._-]+", "_", str(corpus_version or "unknown"))
        self._vectors_path = self._directory / f"{safe_version}.npy"
        self._ids_path = self._directory / f"{safe_version}.ids.json"
        self._ids: list[str] = []
        self._index: dict[str, int] = {}
        self._vectors: Optional[np.ndarray] = None
        self._load()

    @property
    def vectors_path(self) -> Path:
        """Path of the ``.npy`` vector matrix."""
        return self._vectors_path

    @property
    def ids_path(self) -> Path:
        """Path of the aligned id list."""
        return self._ids_path

    def _load(self) -> None:
        if not self._vectors_path.exists() or not self._ids_path.exists():
            return
        try:
            ids = json.loads(self._ids_path.read_text(encoding="utf-8"))
            vectors = np.load(self._vectors_path, allow_pickle=False)
            if (
                not isinstance(ids, list)
                or vectors.ndim != 2
                or vectors.shape[0] != len(ids)
            ):
                raise ValueError("cache shape does not match id list")
            self._ids = [str(item) for item in ids]
            self._index = {chunk_id: index for index, chunk_id in enumerate(self._ids)}
            self._vectors = np.asarray(vectors, dtype=np.float32)
        except Exception as exc:  # noqa: BLE001 - a corrupt cache is rebuilt
            logger.warning("Ignoring corrupt embedding cache %s: %s", self._vectors_path, exc)
            self._ids = []
            self._index = {}
            self._vectors = None

    def lookup(self, chunk_id: str) -> Optional[list[float]]:
        """Return a cached vector for one chunk id, if present."""
        index = self._index.get(chunk_id)
        if index is None or self._vectors is None:
            return None
        return [float(value) for value in self._vectors[index]]

    def put(self, chunk_ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        """Insert or update vectors, keeping the matrix aligned with ids."""
        if not chunk_ids:
            return
        incoming = np.asarray(vectors, dtype=np.float32)
        if incoming.ndim != 2 or incoming.shape[0] != len(chunk_ids):
            raise ValueError("vector batch does not align with chunk ids")
        new_ids: list[str] = []
        new_vectors: list[np.ndarray] = []
        for chunk_id, vector in zip(chunk_ids, incoming):
            index = self._index.get(chunk_id)
            if index is not None and self._vectors is not None:
                self._vectors[index] = vector
            else:
                new_ids.append(chunk_id)
                new_vectors.append(vector)
        if new_ids:
            block = np.vstack(new_vectors)
            if self._vectors is None:
                self._vectors = block
            else:
                self._vectors = np.vstack([self._vectors, block])
            start = len(self._ids)
            self._ids.extend(new_ids)
            for offset, chunk_id in enumerate(new_ids):
                self._index[chunk_id] = start + offset

    def save(self) -> None:
        """Persist the current ids and vector matrix."""
        if self._vectors is None or not self._ids:
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        np.save(self._vectors_path, self._vectors)
        self._ids_path.write_text(
            json.dumps(self._ids, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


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
    """Embed document texts, reusing cached vectors when available.

    Only semantic backends are cached; deterministic hashing vectors are cheap
    to recompute and remain uncached.  Contextual and non-contextual variants
    live in separate subdirectories so they can never be mixed.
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
    for version, indices in groups.items():
        directory = Path(cache_root) / slug
        if variant:
            directory = directory / variant
        cache = EmbeddingCache(directory, version)
        missing_indices: list[int] = []
        missing_ids: list[str] = []
        for index in indices:
            cached = cache.lookup(chunk_ids[index])
            if cached is None:
                missing_indices.append(index)
                missing_ids.append(chunk_ids[index])
            else:
                results[index] = cached
                hits += 1
        if missing_indices:
            fresh = _embed_texts(
                function, [texts[index] for index in missing_indices]
            )
            cache.put(missing_ids, fresh)
            cache.save()
            for index, vector in zip(missing_indices, fresh):
                results[index] = vector
            misses += len(missing_indices)
    log.info(
        "embedding cache: %d hits, %d misses (model=%s, variant=%s)",
        hits,
        misses,
        slug,
        variant or "base",
    )
    return [vector if vector is not None else [] for vector in results]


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
    """Build the deterministic embedding-only prefix from Phase-2 metadata."""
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
            return OpenAICompatibleEmbeddingFunction(
                base_url=base_url,
                model=settings.embedding_model,
                api_key=settings.embedding_api_key,
                dims=settings.embedding_dim,
                quiet=quiet,
            )
        raise ValueError(
            "EMBEDDING_BACKEND=openai requires EMBEDDING_BASE_URL (and EMBEDDING_MODEL)"
        )

    if settings.embedding_base_url and settings.embedding_model:
        return OpenAICompatibleEmbeddingFunction(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            dims=settings.embedding_dim,
            quiet=quiet,
        )

    if not quiet:
        logger.info("No embedding endpoint configured; using deterministic hashing vectors")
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
