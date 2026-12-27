"""Runtime settings for Rail-CRAG.

Every value comes from an environment variable so the same image can run
offline (deterministic hashing embeddings, no API key) or against an LLM /
embedding gateway. Invalid values fail at startup instead of surfacing as a
confusing runtime error during the first query.

Paid/external AI is double-keyed: a provider key plus an explicit
``ALLOW_EXTERNAL_AI`` opt-in captured from the real process environment before
``.env`` loading.  The opt-in in a dotenv file is deliberately ignored and
restored to its launch-time state, so putting a key (or even a flag) in
``.env`` cannot accidentally enable paid calls for a script.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # optional: .env support for local non-authorizing values
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - python-dotenv is in requirements.txt
    load_dotenv = None  # type: ignore[assignment]

_ALLOW_EXTERNAL_AI_ENV = "ALLOW_EXTERNAL_AI"
_STARTUP_ALLOW_EXTERNAL_AI = os.environ.get(_ALLOW_EXTERNAL_AI_ENV)

if load_dotenv is not None:
    # The opt-in is an operator launch decision, never a value discovered in a
    # file.  Snapshot and restore it around dotenv loading.  Keeping the keys
    # loadable from .env is compatible with existing local development, but
    # those keys alone leave every paid client unconstructed/offline.
    _dotenv_setting = os.environ.get("RAIL_CRAG_DOTENV_PATH")
    # The offline runner sets this sentinel so tests/evaluations do not even
    # open the developer's real .env.  Normal runs without it retain the
    # existing local-dotenv support, minus its ability to authorize paid AI.
    if _dotenv_setting != "__DISABLED__":
        load_dotenv(dotenv_path=_dotenv_setting or None, override=False)
    if _STARTUP_ALLOW_EXTERNAL_AI is None:
        os.environ.pop(_ALLOW_EXTERNAL_AI_ENV, None)
    else:
        os.environ[_ALLOW_EXTERNAL_AI_ENV] = _STARTUP_ALLOW_EXTERNAL_AI

RETRIEVAL_MODES = frozenset({"hybrid", "bm25", "vector"})
EMBEDDING_BACKENDS = frozenset({"auto", "hashing", "openai", "bge"})
RERANKER_MODES = frozenset({"heuristic", "bge"})

# Deployment-safety bounds for the optional online ingest endpoint.  The
# defaults are deliberately conservative; the endpoint stays closed until an
# administrator sets both INGEST_ENABLED and a non-empty INGEST_API_TOKEN.
DEFAULT_INGEST_MAX_BODY_BYTES = 256 * 1024
MIN_INGEST_MAX_BODY_BYTES = 1024
MAX_INGEST_MAX_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_INGEST_RATE_LIMIT_REQUESTS = 30
MIN_INGEST_RATE_LIMIT_REQUESTS = 1
MAX_INGEST_RATE_LIMIT_REQUESTS = 10_000
DEFAULT_INGEST_RATE_LIMIT_WINDOW_SECONDS = 60
MIN_INGEST_RATE_LIMIT_WINDOW_SECONDS = 1
MAX_INGEST_RATE_LIMIT_WINDOW_SECONDS = 86_400


class SettingsError(ValueError):
    """Raised when an environment variable has an unusable value."""


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SettingsError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise SettingsError(f"{name} must be a number, got {raw!r}") from exc


def _parse_bool(name: str, raw: str, default: bool) -> bool:
    value = (raw or "").strip().lower()
    if not value:
        return default
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise SettingsError(f"{name} must be a boolean, got {value!r}")


def _env_bool(name: str, default: bool) -> bool:
    return _parse_bool(name, _env(name), default)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration.

    Args:
        allow_external_ai: Explicit launch-time opt-in for paid/external AI.
            False means every paid client stays unconstructed and offline.
        openai_api_key: Key for the chat/embedding gateway (empty = offline mode).
        openai_base_url: Optional OpenAI-compatible gateway root (e.g. DeepSeek).
        tavily_api_key: Legacy/experimental web-search key.  Route A never calls
            it from the default graph; snippets are not official evidence.
        chroma_persist_dir: Directory holding the Chroma index.
        collection_name: Chroma collection used by the knowledge base.
        standards_full_collection: Chroma collection for tier A standards.
        amendments_collection: Chroma collection for tier B amendments.
        catalog_collection: Chroma collection for tier C catalogues.
        aux_collection: Chroma collection for tier D legacy material.
        corpus_dir: Directory of official Markdown transcriptions (CORPUS_DIR).
        corpus_version: Version recorded on every chunk (CORPUS_VERSION).
        retriever_k: Number of chunks returned to the graph.
        search_k: Number of results for the legacy/experimental web searcher.
        retrieval_mode: ``hybrid`` (BM25 + vector + RRF), ``bm25`` or ``vector``.
        rrf_k: Reciprocal-rank-fusion constant.
        rerank: Whether the fused candidate pool is reranked.
        candidate_pool: Fused candidates kept before reranking.
        upper_threshold: Retrieval score above which documents receive the
            "correct" evaluation label.
        lower_threshold: Retrieval score below which every document receives
            the "incorrect" evaluation label.
        embedding_backend: ``auto``, ``hashing`` or ``openai``.
        embedding_model: Embedding model name.
        embedding_base_url: OpenAI-compatible embedding endpoint (optional).
        embedding_api_key: Embedding key (falls back to the chat key).
        embedding_dim: Declared embedding dimension (0 = infer from the model).
        embedding_device: Device for local sentence-transformers models.
        embedding_batch_size: Batch size for local embedding inference.
        embedding_cache_dir: Directory for per-model/per-version vector caches.
        contextual_chunk: Whether chunk embeddings prepend parent context.
        reranker: ``heuristic`` or ``bge`` cross-encoder reranker.
        reranker_model: Cross-encoder model id (CPU-friendly base by default).
        reranker_device: Device for the cross-encoder.
        query_expansion: Whether controlled alias expansion is enabled.
        eval_model: Model used by the retrieval evaluator.
        gen_model: Model used by the answer generator.
        rewrite_model: Model used to rewrite queries for web search.
        ingest_enabled: Whether the online write-management endpoint is
            explicitly enabled.  Defaults to off; additionally requires a
            non-empty token.
        ingest_api_token: Shared single-administrator bearer token for
            ``POST /ingest``.  Excluded from ``repr``; empty means disabled.
        ingest_max_body_bytes: Hard byte cap for one ``/ingest`` request body,
            enforced before JSON parsing.  Defaults to 256 KiB.
        ingest_rate_limit_requests: Number of ``/ingest`` attempts allowed in
            one process-local sliding window.
        ingest_rate_limit_window_seconds: Sliding-window length in seconds.
    """

    allow_external_ai: bool
    openai_api_key: str = field(repr=False)
    openai_base_url: str
    tavily_api_key: str = field(repr=False)
    chroma_persist_dir: str
    collection_name: str
    standards_full_collection: str
    amendments_collection: str
    catalog_collection: str
    aux_collection: str
    corpus_dir: str
    corpus_version: str
    retriever_k: int
    search_k: int
    retrieval_mode: str
    rrf_k: int
    rerank: bool
    candidate_pool: int
    upper_threshold: float
    lower_threshold: float
    embedding_backend: str
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str = field(repr=False)
    embedding_dim: int
    embedding_device: str
    embedding_batch_size: int
    embedding_cache_dir: str
    contextual_chunk: bool
    reranker: str
    reranker_model: str
    reranker_device: str
    query_expansion: bool
    eval_model: str
    gen_model: str
    rewrite_model: str
    ingest_enabled: bool
    ingest_api_token: str = field(repr=False)
    ingest_max_body_bytes: int
    ingest_rate_limit_requests: int
    ingest_rate_limit_window_seconds: int

    @property
    def has_chat_model(self) -> bool:
        """Whether a paid chat model is explicitly enabled and configured."""
        return bool(self.allow_external_ai and self.openai_api_key)

    @property
    def has_web_search(self) -> bool:
        """Whether Tavily is explicitly enabled and configured."""
        return bool(self.allow_external_ai and self.tavily_api_key)


def load_settings(require_keys: bool = False) -> Settings:
    """Load settings from environment variables.

    Args:
        require_keys: Enforce that both API keys are present.

    Returns:
        Settings: Validated settings.

    Raises:
        SettingsError: If a variable is malformed or a required key is missing.
    """
    # Use the launch-time snapshot, not the post-dotenv environment.  A value
    # introduced only by .env was restored above and can never enable AI.
    allow_external_ai = _parse_bool(
        _ALLOW_EXTERNAL_AI_ENV,
        _STARTUP_ALLOW_EXTERNAL_AI or "",
        False,
    )
    openai_api_key = _env("OPENAI_API_KEY")
    tavily_api_key = _env("TAVILY_API_KEY")

    if require_keys and not openai_api_key:
        raise SettingsError("OPENAI_API_KEY is required")
    if require_keys and not tavily_api_key:
        raise SettingsError("TAVILY_API_KEY is required")

    retrieval_mode = _env("RETRIEVAL_MODE", "hybrid").lower()
    if retrieval_mode not in RETRIEVAL_MODES:
        raise SettingsError(
            f"RETRIEVAL_MODE must be one of {sorted(RETRIEVAL_MODES)}, got {retrieval_mode!r}"
        )

    embedding_backend = _env("EMBEDDING_BACKEND", "auto").lower()
    if embedding_backend not in EMBEDDING_BACKENDS:
        raise SettingsError(
            f"EMBEDDING_BACKEND must be one of {sorted(EMBEDDING_BACKENDS)}, got {embedding_backend!r}"
        )

    reranker = _env("RERANKER", "heuristic").lower()
    if reranker not in RERANKER_MODES:
        raise SettingsError(
            f"RERANKER must be one of {sorted(RERANKER_MODES)}, got {reranker!r}"
        )

    retriever_k = _env_int("RETRIEVER_K", 5)
    search_k = _env_int("SEARCH_K", 5)
    rrf_k = _env_int("RRF_K", 60)
    candidate_pool = _env_int("RETRIEVAL_POOL", 20)
    embedding_batch_size = _env_int("EMBEDDING_BATCH_SIZE", 32)
    embedding_dim = _env_int("EMBEDDING_DIM", 0)
    if embedding_batch_size < 1:
        raise SettingsError("EMBEDDING_BATCH_SIZE must be >= 1")
    if embedding_dim < 0:
        raise SettingsError("EMBEDDING_DIM must be >= 0")
    if retriever_k < 1:
        raise SettingsError("RETRIEVER_K must be >= 1")
    if search_k < 1:
        raise SettingsError("SEARCH_K must be >= 1")
    if rrf_k < 1:
        raise SettingsError("RRF_K must be >= 1")
    if candidate_pool < 1:
        raise SettingsError("RETRIEVAL_POOL must be >= 1")

    upper_threshold = _env_float("CRAG_UPPER_THRESHOLD", 0.5)
    lower_threshold = _env_float("CRAG_LOWER_THRESHOLD", -0.5)
    if upper_threshold <= lower_threshold:
        raise SettingsError(
            "CRAG_UPPER_THRESHOLD must be greater than CRAG_LOWER_THRESHOLD "
            f"({upper_threshold} <= {lower_threshold})"
        )

    collection_name = _env("COLLECTION_NAME", "rail_crag")
    collections = {
        "collection_name": collection_name,
        "standards_full_collection": _env("STANDARDS_FULL_COLLECTION", "standards_full"),
        "amendments_collection": _env("AMENDMENTS_COLLECTION", "amendments"),
        "catalog_collection": _env("CATALOG_COLLECTION", "catalog"),
        "aux_collection": _env("AUX_COLLECTION", "aux"),
    }
    if len(set(collections.values())) != len(collections):
        raise SettingsError(
            "COLLECTION_NAME, STANDARDS_FULL_COLLECTION, AMENDMENTS_COLLECTION, "
            "CATALOG_COLLECTION and AUX_COLLECTION must be distinct"
        )

    embedding_device = _env("EMBEDDING_DEVICE", "cpu")
    default_embedding_model = (
        "BAAI/bge-small-zh-v1.5"
        if embedding_backend == "bge"
        else "text-embedding-3-large"
    )

    ingest_enabled = _env_bool("INGEST_ENABLED", False)
    ingest_api_token = _env("INGEST_API_TOKEN")
    if ingest_enabled and not ingest_api_token:
        # Fail closed with a clear configuration error.  Never echo a token
        # value (there is none here) or log the configured value.
        raise SettingsError(
            "INGEST_ENABLED is true but INGEST_API_TOKEN is empty; "
            "online ingest stays disabled until an administrator token is set"
        )
    ingest_max_body_bytes = _env_int(
        "INGEST_MAX_BODY_BYTES", DEFAULT_INGEST_MAX_BODY_BYTES
    )
    if not (
        MIN_INGEST_MAX_BODY_BYTES
        <= ingest_max_body_bytes
        <= MAX_INGEST_MAX_BODY_BYTES
    ):
        raise SettingsError(
            "INGEST_MAX_BODY_BYTES must be between "
            f"{MIN_INGEST_MAX_BODY_BYTES} and {MAX_INGEST_MAX_BODY_BYTES}"
        )
    ingest_rate_limit_requests = _env_int(
        "INGEST_RATE_LIMIT_REQUESTS", DEFAULT_INGEST_RATE_LIMIT_REQUESTS
    )
    if not (
        MIN_INGEST_RATE_LIMIT_REQUESTS
        <= ingest_rate_limit_requests
        <= MAX_INGEST_RATE_LIMIT_REQUESTS
    ):
        raise SettingsError(
            "INGEST_RATE_LIMIT_REQUESTS must be between "
            f"{MIN_INGEST_RATE_LIMIT_REQUESTS} and {MAX_INGEST_RATE_LIMIT_REQUESTS}"
        )
    ingest_rate_limit_window_seconds = _env_int(
        "INGEST_RATE_LIMIT_WINDOW_SECONDS",
        DEFAULT_INGEST_RATE_LIMIT_WINDOW_SECONDS,
    )
    if not (
        MIN_INGEST_RATE_LIMIT_WINDOW_SECONDS
        <= ingest_rate_limit_window_seconds
        <= MAX_INGEST_RATE_LIMIT_WINDOW_SECONDS
    ):
        raise SettingsError(
            "INGEST_RATE_LIMIT_WINDOW_SECONDS must be between "
            f"{MIN_INGEST_RATE_LIMIT_WINDOW_SECONDS} and "
            f"{MAX_INGEST_RATE_LIMIT_WINDOW_SECONDS}"
        )

    return Settings(
        allow_external_ai=allow_external_ai,
        openai_api_key=openai_api_key,
        openai_base_url=_env("OPENAI_BASE_URL"),
        tavily_api_key=tavily_api_key,
        chroma_persist_dir=_env("CHROMA_PERSIST_DIR", "./data/chroma"),
        collection_name=collection_name,
        standards_full_collection=collections["standards_full_collection"],
        amendments_collection=collections["amendments_collection"],
        catalog_collection=collections["catalog_collection"],
        aux_collection=collections["aux_collection"],
        corpus_dir=_env("CORPUS_DIR"),
        corpus_version=_env("CORPUS_VERSION", "2026.12.16-1"),
        retriever_k=retriever_k,
        search_k=search_k,
        retrieval_mode=retrieval_mode,
        rrf_k=rrf_k,
        rerank=_env_bool("RAG_RERANK", True),
        candidate_pool=candidate_pool,
        upper_threshold=upper_threshold,
        lower_threshold=lower_threshold,
        embedding_backend=embedding_backend,
        embedding_model=_env("EMBEDDING_MODEL", default_embedding_model),
        embedding_base_url=_env("EMBEDDING_BASE_URL"),
        embedding_api_key=_env("EMBEDDING_API_KEY") or openai_api_key,
        embedding_dim=embedding_dim,
        embedding_device=embedding_device,
        embedding_batch_size=embedding_batch_size,
        embedding_cache_dir=_env("EMBEDDING_CACHE_DIR", "data/embeddings_cache"),
        contextual_chunk=_env_bool("CONTEXTUAL_CHUNK", False),
        reranker=reranker,
        reranker_model=_env("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        reranker_device=_env("RERANKER_DEVICE", embedding_device),
        query_expansion=_env_bool("QUERY_EXPANSION", True),
        eval_model=_env("OPENAI_EVAL_MODEL", "gpt-4o-mini"),
        gen_model=_env("OPENAI_GEN_MODEL", "gpt-4o"),
        rewrite_model=_env("OPENAI_REWRITE_MODEL", "gpt-4o"),
        ingest_enabled=ingest_enabled,
        ingest_api_token=ingest_api_token,
        ingest_max_body_bytes=ingest_max_body_bytes,
        ingest_rate_limit_requests=ingest_rate_limit_requests,
        ingest_rate_limit_window_seconds=ingest_rate_limit_window_seconds,
    )
