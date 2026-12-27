"""FastAPI service for Rail-CRAG."""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Literal, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field, ValidationError, field_validator
from starlette.concurrency import run_in_threadpool

from .components.answer_policy import official_source_payloads
from .config import Settings, load_settings
from .graph.builder import build_crag_graph
from .graph.nodes import CRAGNodes
from .ingest_security import (
    SINGLE_ADMIN_IDENTITY,
    SlidingWindowRateLimiter,
    extract_ingest_token,
    record_ingest_audit,
    verify_ingest_token,
)
from .ingestion.pipeline import Ingestor
from .rag.reranker import build_reranker
from .rag.retriever import HybridRetriever
from .rag.store import (
    MAX_UPLOAD_SOURCE_NAME_LENGTH,
    DenseIndexUnavailableError,
    IndexMismatchError,
    get_store,
    normalize_source_name,
)
from .utils.logging_utils import setup_logging

logger = setup_logging(name="rail-crag.api")
settings = load_settings(require_keys=False)
store = get_store(settings)

_RETRIEVER: Optional[HybridRetriever] = None
_GRAPH_CACHE: Dict[tuple[str, bool], Any] = {}

# Second-layer character bound for the Pydantic request model.  The byte cap
# in ``ingest_max_body_bytes`` is enforced on the raw request body first.
MAX_INGEST_MARKDOWN_CHARS = 131_072

# Process-local rate limiter for /ingest.  It is created lazily from the
# current immutable Settings and recreated when the configured budget changes.
_INGEST_RATE_LIMITER: Optional[SlidingWindowRateLimiter] = None
_INGEST_RATE_LIMITER_CONFIG: Optional[tuple[int, int]] = None
_INGEST_RATE_LIMITER_LOCK = threading.Lock()


def _rate_limiter_for(current: Settings) -> SlidingWindowRateLimiter:
    """Return the process-local limiter for the configured budget."""
    global _INGEST_RATE_LIMITER, _INGEST_RATE_LIMITER_CONFIG
    config = (
        int(current.ingest_rate_limit_requests),
        int(current.ingest_rate_limit_window_seconds),
    )
    with _INGEST_RATE_LIMITER_LOCK:
        if _INGEST_RATE_LIMITER is None or _INGEST_RATE_LIMITER_CONFIG != config:
            _INGEST_RATE_LIMITER = SlidingWindowRateLimiter(
                max_requests=config[0], window_seconds=config[1]
            )
            _INGEST_RATE_LIMITER_CONFIG = config
        return _INGEST_RATE_LIMITER


class _IngestBodyTooLarge(Exception):
    """Internal signal: the raw request body exceeded the configured cap."""

    def __init__(self, byte_count: int) -> None:
        super().__init__("ingest body too large")
        self.byte_count = byte_count


def _declared_content_length(request: Request) -> Optional[int]:
    """Parse Content-Length for early checking / audit metadata only.

    An absent, negative or non-numeric header returns ``None``.  The streamed
    byte counter below is authoritative in every case, so an invalid or short
    declaration can never bypass the cap.
    """
    raw = request.headers.get("content-length")
    if raw is None:
        return None
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


async def _read_limited_body(
    request: Request, limit: int, declared: Optional[int]
) -> bytes:
    """Read the body while enforcing ``limit`` on actual bytes.

    A declared oversize Content-Length is rejected before touching the
    request stream.  Otherwise every received chunk is counted, including for
    chunked/missing/invalid/understated Content-Length requests, and reading
    stops as soon as the cumulative byte count exceeds the limit.
    """
    if declared is not None and declared > limit:
        raise _IngestBodyTooLarge(declared)
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise _IngestBodyTooLarge(total)
        chunks.append(chunk)
    return b"".join(chunks)


def _validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Return only type/loc/msg; never echo submitted input or token headers."""
    errors: list[dict[str, Any]] = []
    for error in exc.errors():
        errors.append(
            {
                "type": str(error.get("type", "value_error")),
                "loc": list(error.get("loc") or ()),
                "msg": str(error.get("msg", "invalid value")),
            }
        )
    return errors

def _default_retriever() -> HybridRetriever:
    """Return the process-wide retriever used by ``/retrieve`` and warmup.

    Returns:
        HybridRetriever: Cached retriever configured from settings.
    """
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = HybridRetriever(
            store,
            rrf_k=settings.rrf_k,
            candidate_pool=settings.candidate_pool,
            default_mode=settings.retrieval_mode,
            default_rerank=settings.rerank,
            reranker=build_reranker(settings, logger=logger),
            query_expansion=settings.query_expansion,
            logger=logger,
        )
    return _RETRIEVER


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm the retrieval index so the first query does not pay for it.

    Args:
        _app: FastAPI application.

    Yields:
        None: Control back to the server.
    """
    try:
        logger.info("retrieval warmup: %s", _default_retriever().warmup())
        readiness = store.dense_readiness()
        if readiness.get("ready"):
            logger.info("dense readiness warmup: %s", readiness)
        else:
            logger.warning("dense readiness warmup failed: %s", readiness)
    except Exception:  # noqa: BLE001 - an empty index is a valid state
        logger.warning("retrieval warmup skipped", exc_info=True)
    yield


app = FastAPI(title="Rail-CRAG API", version="1.1", lifespan=lifespan)

RetrievalMode = Literal["hybrid", "bm25", "vector"]


class ChatRequest(BaseModel):
    """Chat request payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    mode: Optional[RetrievalMode] = None
    rerank: Optional[bool] = None


class RetrieveRequest(BaseModel):
    """Retrieval-only request payload (ablation / debugging)."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(3, ge=1, le=10)


class IngestRequest(BaseModel):
    """Markdown ingest request payload.

    ``source_name`` is trimmed to one canonical logical/display name before
    its 1..200 character bounds are checked.  Empty, whitespace-only, too-long
    or non-string names fail Pydantic validation (HTTP 422) before ingestion;
    surrounding whitespace on a non-blank name is intentionally ignored and
    ``" x "`` therefore addresses the same source as ``"x"``.
    """

    markdown_content: str = Field(
        ..., min_length=1, max_length=MAX_INGEST_MARKDOWN_CHARS
    )
    source_name: str = Field(
        "api_upload",
        min_length=1,
        max_length=MAX_UPLOAD_SOURCE_NAME_LENGTH,
    )

    @field_validator("source_name", mode="before")
    @classmethod
    def _normalize_source_name(cls, value: Any) -> str:
        """Normalize before Field's 1..200 limit checks the canonical value."""
        if not isinstance(value, str):
            # Pydantic v2 does not turn TypeError from a validator into a 422.
            raise ValueError("source_name must be a string")
        return normalize_source_name(
            value, max_length=MAX_UPLOAD_SOURCE_NAME_LENGTH
        )


def _graph_for(mode: Optional[str], rerank: Optional[bool]) -> Any:
    """Return a compiled graph for the requested retrieval configuration.

    Args:
        mode: Optional retrieval mode override.
        rerank: Optional rerank override.

    Returns:
        Any: Compiled LangGraph application.
    """
    resolved_mode = mode or settings.retrieval_mode
    resolved_rerank = settings.rerank if rerank is None else rerank
    key = (resolved_mode, resolved_rerank)
    if key not in _GRAPH_CACHE:
        config: Settings = dataclasses.replace(
            settings, retrieval_mode=resolved_mode, rerank=resolved_rerank
        )
        _GRAPH_CACHE[key] = build_crag_graph(CRAGNodes(config, logger=logger))
    return _GRAPH_CACHE[key]


@app.get("/")
def health_check() -> Dict[str, str]:
    """Liveness probe."""
    return {"status": "active", "system": "Rail-CRAG"}


@app.get("/healthz")
def healthz(response: Response) -> Dict[str, Any]:
    """Expose index, retrieval, dense-reader and model configuration.

    Liveness is the root ``/`` route.  This readiness probe actually performs
    two lightweight dense queries over the active evidence tiers (or one
    cached probe after the first pass) so a healthy-looking process with a
    missing HNSW reader returns HTTP 503 instead of a normal answer.
    """
    stats = store.stats()
    probe = getattr(store, "dense_readiness", None)
    if callable(probe):
        dense = probe()
    else:  # custom test store without the probe
        dense = {
            "ready": True,
            "status": "not_checked",
            "checked": False,
        }
    healthy = bool(dense.get("ready"))
    if not healthy:
        response.status_code = 503
    return {
        "status": "ok" if healthy else "degraded",
        "dense": dense,
        "index": stats,
        "retrieval": {
            "mode": settings.retrieval_mode,
            "rerank": settings.rerank,
            "rrf_k": settings.rrf_k,
            "candidate_pool": settings.candidate_pool,
            "retriever_k": settings.retriever_k,
        },
        "models": {
            "chat": settings.has_chat_model,
            "web_search": settings.has_web_search,
            "eval_model": settings.eval_model,
            "gen_model": settings.gen_model,
        },
    }


@app.get("/health")
def health(response: Response) -> Dict[str, Any]:
    """Compatibility alias for the documented readiness endpoint."""
    return healthz(response)


@app.post("/chat")
def chat_endpoint(req: ChatRequest) -> Dict[str, Any]:
    """Run retrieval evaluation plus controlled official-evidence answering.

    Args:
        req: Chat request.

    Returns:
        Dict[str, Any]: Answer with provenance and retrieval diagnostics.
        ``confidence`` is only the retrieval-evaluation label; ``sources`` are
        in the exact [1]..[N] order of the official evidence prompt/answer,
        with ``index`` and chunk ``id``.  A code refusal returns no sources.
    """
    started = time.perf_counter()
    try:
        result = _graph_for(req.mode, req.rerank).invoke({"question": req.query})
    except DenseIndexUnavailableError as exc:
        raise HTTPException(status_code=503, detail="dense_index_unavailable") from exc
    except IndexMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - keep the API contract stable
        logger.exception("Chat endpoint failed")
        raise HTTPException(status_code=500, detail="chat_failed") from exc

    return {
        "answer": result.get("final_answer", ""),
        "confidence": result.get("confidence", "unknown"),
        "confidence_meaning": "retrieval_evaluation_only",
        "retrieval": result.get("retrieval_trace", {}),
        "sources": official_source_payloads(result.get("answer_evidence", [])),
        "citation_check": result.get("citation_check", {}),
        "answer_policy": result.get("answer_policy", ""),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }


@app.post("/retrieve")
def retrieve_endpoint(req: RetrieveRequest) -> Dict[str, Any]:
    """Return BM25 / vector / hybrid / rerank results for one query.

    Args:
        req: Retrieval request.

    Returns:
        Dict[str, Any]: Four-way comparison with latencies.

    Raises:
        HTTPException: 409 when persisted rows fail schema/logical-id checks.
    """
    try:
        return _default_retriever().retrieve_with_trace(req.query, top_k=req.top_k)
    except DenseIndexUnavailableError as exc:
        raise HTTPException(status_code=503, detail="dense_index_unavailable") from exc
    except IndexMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _perform_ingest(req: IngestRequest) -> tuple[Any, Optional[Dict[str, Any]]]:
    """Run one validated ingest and refresh caches only after success."""
    ingestor = Ingestor(store, logger=logger)
    outcome = ingestor.ingest_text(req.markdown_content, req.source_name)
    if outcome.error:
        return outcome, None
    # Drop cached BM25 indexes and graphs so the next query sees the new corpus.
    _GRAPH_CACHE.clear()
    _default_retriever().reload()
    return outcome, {
        "status": "ok",
        "source": outcome.source,
        "chunks_added": outcome.chunks,
    }


@app.post("/ingest")
async def ingest_endpoint(request: Request, response: Response) -> Dict[str, Any]:
    """Explicitly enabled single-administrator Markdown ingest.

    Order matters: the endpoint stays closed unless both ``ingest_enabled``
    and a non-empty token are configured; the rate limit and constant-time
    token check run before any request body is read; the raw body is then
    capped by bytes while streaming and only afterwards JSON/Pydantic
    validated.  Nothing here relies on FastAPI's automatic body parsing for
    unauthorised or oversized requests.

    Returns:
        Dict[str, Any]: Ingest outcome (unchanged success shape).
    """
    request_id = secrets.token_hex(12)
    client_host = request.client.host if request.client is not None else "unknown"
    current = settings
    configured_token = current.ingest_api_token
    enabled = bool(current.ingest_enabled and configured_token)
    declared = _declared_content_length(request)

    if not enabled:
        record_ingest_audit(
            request_id=request_id,
            outcome="disabled",
            status_code=403,
            client=client_host,
            declared_bytes=declared,
        )
        raise HTTPException(status_code=403, detail="ingest_disabled")

    limiter = _rate_limiter_for(current)
    decision = limiter.check(f"{SINGLE_ADMIN_IDENTITY}:{client_host}")
    if not decision.allowed:
        retry_after = max(1, math.ceil(decision.retry_after_seconds))
        record_ingest_audit(
            request_id=request_id,
            outcome="rate_limited",
            status_code=429,
            client=client_host,
            declared_bytes=declared,
        )
        raise HTTPException(
            status_code=429,
            detail="ingest_rate_limited",
            headers={"Retry-After": str(retry_after)},
        )

    presented_token = extract_ingest_token(request.headers)
    if not verify_ingest_token(configured_token, presented_token):
        record_ingest_audit(
            request_id=request_id,
            outcome="unauthorized",
            status_code=401,
            client=client_host,
            declared_bytes=declared,
        )
        raise HTTPException(
            status_code=401,
            detail="ingest_unauthorized",
            headers={"WWW-Authenticate": 'Bearer realm="ingest"'},
        )

    try:
        body = await _read_limited_body(
            request, current.ingest_max_body_bytes, declared
        )
    except _IngestBodyTooLarge as exc:
        record_ingest_audit(
            request_id=request_id,
            outcome="body_too_large",
            status_code=413,
            byte_count=exc.byte_count,
            client=client_host,
            declared_bytes=declared,
        )
        raise HTTPException(
            status_code=413,
            detail="ingest_body_too_large",
            headers={"Connection": "close"},
        ) from None

    total_bytes = len(body)
    digest = hashlib.sha256(body).hexdigest()
    try:
        req = IngestRequest.model_validate_json(body)
    except ValidationError as exc:
        record_ingest_audit(
            request_id=request_id,
            outcome="invalid_request",
            status_code=422,
            byte_count=total_bytes,
            content_sha256=digest,
            client=client_host,
            declared_bytes=declared,
        )
        raise HTTPException(status_code=422, detail=_validation_errors(exc)) from None

    try:
        outcome, payload = await run_in_threadpool(_perform_ingest, req)
    except Exception:
        record_ingest_audit(
            request_id=request_id,
            outcome="error",
            status_code=500,
            byte_count=total_bytes,
            content_sha256=digest,
            source_name=req.source_name,
            client=client_host,
            declared_bytes=declared,
        )
        raise

    if payload is None:
        record_ingest_audit(
            request_id=request_id,
            outcome="ingest_error",
            status_code=400,
            byte_count=total_bytes,
            content_sha256=digest,
            source_name=req.source_name,
            client=client_host,
            declared_bytes=declared,
        )
        raise HTTPException(status_code=400, detail=outcome.error)

    record_ingest_audit(
        request_id=request_id,
        outcome="success",
        status_code=200,
        byte_count=total_bytes,
        content_sha256=digest,
        source_name=outcome.source,
        client=client_host,
        declared_bytes=declared,
    )
    response.headers["X-Request-ID"] = request_id
    return payload
