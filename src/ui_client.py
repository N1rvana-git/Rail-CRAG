"""HTTP-only client helpers for the Streamlit UI (Revision 6).

The UI is a read-only API consumer: it talks to ``POST /chat`` on the
configured backend and renders the returned answer, confidence label,
sources and citation check.  It never imports the store, retrieval graph or
settings and never opens a local Chroma directory.

Only the standard library and the already-installed ``httpx`` package are
used.  Errors are converted to small, stable, user-facing messages without
stack traces, filesystem paths, response bodies or request headers.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import httpx

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
BACKEND_URL_ENV = "BACKEND_URL"
DEFAULT_CONNECT_TIMEOUT_SECONDS = 3.0
DEFAULT_READ_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_ATTEMPTS = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 0.25

_RETRIEVAL_MODES = ("hybrid", "bm25", "vector")


def resolve_backend_url(environ: Optional[Mapping[str, str]] = None) -> str:
    """Return the configured backend root, defaulting to local loopback."""
    env = os.environ if environ is None else environ
    raw = str(env.get(BACKEND_URL_ENV) or "").strip()
    return (raw or DEFAULT_BACKEND_URL).rstrip("/")


@dataclass(frozen=True)
class UiError:
    """Safe, displayable failure information for one chat request."""

    kind: str
    message: str
    status_code: Optional[int] = None


@dataclass(frozen=True)
class ChatResult:
    """Parsed ``POST /chat`` response or a safe UI error."""

    ok: bool
    answer: str = ""
    confidence: str = ""
    confidence_meaning: str = ""
    sources: tuple[dict[str, Any], ...] = ()
    citation_check: dict[str, Any] = field(default_factory=dict)
    answer_policy: str = ""
    retrieval: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[UiError] = None


def _failure(error: UiError) -> ChatResult:
    return ChatResult(ok=False, error=error)


def build_chat_payload(
    question: str,
    *,
    mode: Optional[str] = None,
    rerank: Optional[bool] = None,
) -> dict[str, Any]:
    """Map UI controls to the backend ``ChatRequest`` JSON payload.

    ``/chat`` has no ``top_k`` parameter; retrieval depth is configured on the
    server (``RETRIEVER_K``) rather than silently invented by the UI.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be blank")
    payload: dict[str, Any] = {"query": question.strip()}
    if mode is not None:
        if mode not in _RETRIEVAL_MODES:
            raise ValueError("unsupported retrieval mode")
        payload["mode"] = mode
    if rerank is not None:
        payload["rerank"] = bool(rerank)
    return payload


def _safe_http_error(status_code: int) -> UiError:
    """Map a non-2xx status to a stable message without response content."""
    if status_code == 409:
        return UiError(
            "index_conflict",
            "后端索引或引用校验未通过（HTTP 409），当前暂不可用；请检查后端状态后重试。",
            status_code,
        )
    if status_code == 422:
        return UiError(
            "invalid_request",
            "请求参数未通过后端校验（HTTP 422），请调整问题或检索选项后重试。",
            status_code,
        )
    if status_code == 429:
        return UiError(
            "rate_limited",
            "请求过于频繁（HTTP 429），请稍后重试。",
            status_code,
        )
    if 500 <= status_code < 600:
        return UiError(
            "server_error",
            f"后端服务暂时不可用（HTTP {status_code}），请稍后重试。",
            status_code,
        )
    return UiError(
        "http_error",
        f"后端请求失败（HTTP {status_code}），请稍后重试。",
        status_code,
    )


_MALFORMED_RESPONSE = UiError(
    "malformed_response", "后端响应格式异常，请稍后重试。"
)


def _parse_chat_response(response: httpx.Response) -> ChatResult:
    try:
        data = response.json()
    except Exception:  # noqa: BLE001 - never surface decoder details to the UI
        return _failure(_MALFORMED_RESPONSE)
    if not isinstance(data, dict):
        return _failure(_MALFORMED_RESPONSE)
    answer = data.get("answer")
    if not isinstance(answer, str):
        return _failure(_MALFORMED_RESPONSE)
    raw_sources = data.get("sources", [])
    if not isinstance(raw_sources, list) or not all(
        isinstance(item, dict) for item in raw_sources
    ):
        return _failure(_MALFORMED_RESPONSE)
    sources = tuple(dict(item) for item in raw_sources)

    citation_check = data.get("citation_check")
    if not isinstance(citation_check, dict):
        citation_check = {}
    retrieval = data.get("retrieval")
    if not isinstance(retrieval, dict):
        retrieval = {}
    try:
        latency_ms = float(data.get("latency_ms") or 0.0)
    except (TypeError, ValueError):
        latency_ms = 0.0
    return ChatResult(
        ok=True,
        answer=answer,
        confidence=str(data.get("confidence") or ""),
        confidence_meaning=str(data.get("confidence_meaning") or ""),
        sources=sources,
        citation_check=dict(citation_check),
        answer_policy=str(data.get("answer_policy") or ""),
        retrieval=dict(retrieval),
        latency_ms=latency_ms,
    )


class RailCragApiClient:
    """Small synchronous HTTP client for the read-only ``/chat`` endpoint.

    Args:
        base_url: Backend root URL; defaults to ``BACKEND_URL`` or
            ``http://127.0.0.1:8000``.
        transport: Optional ``httpx`` transport (tests use ``MockTransport``).
        timeout: ``httpx.Timeout`` or seconds; defaults to a bounded connect
            (3 s) and read (30 s) timeout.
        max_attempts: Total attempts for connection/timeout failures.  Only
            transport failures are retried; HTTP error statuses are not.
        retry_backoff_seconds: Base backoff between transport retries.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        timeout: Optional[httpx.Timeout | float] = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    ) -> None:
        if int(max_attempts) < 1:
            raise ValueError("max_attempts must be >= 1")
        self.base_url = (base_url or resolve_backend_url()).strip().rstrip("/")
        self.max_attempts = int(max_attempts)
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        if timeout is None:
            timeout = httpx.Timeout(
                DEFAULT_READ_TIMEOUT_SECONDS,
                connect=DEFAULT_CONNECT_TIMEOUT_SECONDS,
            )
        self._client = httpx.Client(
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "RailCragApiClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _retry_delay(self, attempt: int) -> None:
        delay = self.retry_backoff_seconds * (2**attempt)
        if delay > 0:
            time.sleep(delay)

    def chat(
        self,
        question: str,
        *,
        mode: Optional[str] = None,
        rerank: Optional[bool] = None,
    ) -> ChatResult:
        """Call ``POST /chat`` and return a safe rendered result."""
        try:
            payload = build_chat_payload(question, mode=mode, rerank=rerank)
        except ValueError:
            return _failure(UiError("invalid_input", "请输入非空问题。"))
        url = f"{self.base_url}/chat"
        for attempt in range(self.max_attempts):
            try:
                response = self._client.post(
                    url, json=payload, headers={"Accept": "application/json"}
                )
            except httpx.TimeoutException:
                if attempt + 1 < self.max_attempts:
                    self._retry_delay(attempt)
                    continue
                return _failure(
                    UiError("timeout", "后端请求超时，请稍后重试。")
                )
            except httpx.TransportError:
                if attempt + 1 < self.max_attempts:
                    self._retry_delay(attempt)
                    continue
                return _failure(
                    UiError(
                        "connection",
                        "无法连接后端服务，请确认后端已启动后重试。",
                    )
                )
            if 200 <= response.status_code < 300:
                return _parse_chat_response(response)
            return _failure(_safe_http_error(response.status_code))
        return _failure(
            UiError("connection", "无法连接后端服务，请确认后端已启动后重试。")
        )
