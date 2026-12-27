"""Process-local controls for the optional online ingest endpoint.

This module contains only standard-library code so it can be unit-tested and
reviewed independently of FastAPI/Chroma.  The controls are intentionally
single-administrator, single-process protections:

* constant-time verification of one bearer token;
* a bounded sliding-window limiter with an injectable clock;
* a bounded ring of non-sensitive audit metadata (also emitted as one log line
  per attempt).  Raw Markdown, tokens and request headers are never recorded.
"""
from __future__ import annotations

import hmac
import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Mapping, Optional

AUDIT_LOGGER_NAME = "rail-crag.ingest.audit"
audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)

# Only the most recent audit events are retained in process memory.  Log
# shipping/rotation remains the responsibility of the deployment platform.
AUDIT_BACKLOG_CAPACITY = 256
_AUDIT_BACKLOG: Deque[dict[str, Any]] = deque(maxlen=AUDIT_BACKLOG_CAPACITY)
_AUDIT_LOCK = threading.Lock()

# One administrator identity exists in this deployment Revision.  Rate-limit
# buckets combine this identity with the source address.
SINGLE_ADMIN_IDENTITY = "single-admin"

DEFAULT_MAX_RATE_KEYS = 1024


def extract_ingest_token(headers: Mapping[str, str]) -> Optional[str]:
    """Return the presented token without logging or repeating the header.

    ``Authorization: Bearer <token>`` is the documented primary form.  The
    standalone ``X-Ingest-Token`` header is accepted as an alias when no
    non-empty ``Authorization`` header is present.
    """
    authorization = headers.get("authorization")
    if authorization is not None and authorization.strip():
        parts = authorization.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        token = parts[1].strip()
        return token or None
    direct = headers.get("x-ingest-token")
    if direct is not None:
        token = direct.strip()
        return token or None
    return None


def verify_ingest_token(configured_token: str, presented_token: Optional[str]) -> bool:
    """Compare the configured and presented token in constant time.

    An empty configured token never authenticates anything.  Comparison is on
    UTF-8 bytes so non-ASCII tokens are handled without a ``TypeError`` that
    could otherwise leak through as a 500 response.
    """
    if not configured_token or not presented_token:
        return False
    return hmac.compare_digest(
        configured_token.encode("utf-8"), presented_token.encode("utf-8")
    )


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of one rate-limit check."""

    allowed: bool
    remaining: int
    retry_after_seconds: float


class SlidingWindowRateLimiter:
    """Thread-safe, process-local sliding-window limiter.

    Args:
        max_requests: Requests allowed per key inside one window.
        window_seconds: Window length in seconds.
        max_keys: Hard bound on the number of tracked keys.
        clock: Injectable monotonic clock (defaults to ``time.monotonic``).
    """

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: float,
        max_keys: int = DEFAULT_MAX_RATE_KEYS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_requests, bool) or int(max_requests) < 1:
            raise ValueError("max_requests must be >= 1")
        if isinstance(max_keys, bool) or int(max_keys) < 1:
            raise ValueError("max_keys must be >= 1")
        if not math.isfinite(float(window_seconds)) or float(window_seconds) <= 0:
            raise ValueError("window_seconds must be > 0")
        self._max_requests = int(max_requests)
        self._window_seconds = float(window_seconds)
        self._max_keys = int(max_keys)
        self._clock = clock
        self._events: dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    @property
    def max_requests(self) -> int:
        return self._max_requests

    @property
    def window_seconds(self) -> float:
        return self._window_seconds

    def _prune(self, events: Deque[float], cutoff: float) -> None:
        while events and events[0] <= cutoff:
            events.popleft()

    def _evict(self, cutoff: float, limit: int) -> None:
        stale = [
            key
            for key, events in self._events.items()
            if not events or events[-1] <= cutoff
        ]
        for key in stale:
            del self._events[key]
        while len(self._events) > limit:
            oldest = min(
                self._events,
                key=lambda existing: (
                    self._events[existing][-1] if self._events[existing] else float("-inf")
                ),
            )
            del self._events[oldest]

    def check(self, key: str) -> RateLimitDecision:
        """Consume one unit for ``key`` if the sliding window permits it."""
        now = float(self._clock())
        cutoff = now - self._window_seconds
        with self._lock:
            events = self._events.get(key)
            if events is None:
                events = deque()
            self._prune(events, cutoff)
            if len(events) >= self._max_requests:
                retry_after = max(0.0, events[0] + self._window_seconds - now)
                return RateLimitDecision(False, 0, retry_after)
            events.append(now)
            if key not in self._events:
                if len(self._events) >= self._max_keys:
                    self._evict(cutoff, self._max_keys - 1)
                self._events[key] = events
            return RateLimitDecision(
                True, self._max_requests - len(events), 0.0
            )

    def reset(self) -> None:
        """Forget all tracked windows (used by tests and explicit resets)."""
        with self._lock:
            self._events.clear()

    def tracked_keys(self) -> int:
        """Return the number of keys currently retained."""
        with self._lock:
            return len(self._events)


def record_ingest_audit(
    *,
    request_id: str,
    outcome: str,
    status_code: int,
    byte_count: int = 0,
    content_sha256: str = "",
    source_name: str = "",
    client: str = "",
    declared_bytes: Optional[int] = None,
) -> dict[str, Any]:
    """Record one non-sensitive ingest-attempt event.

    The event contains only metadata: timestamp, server-generated request id,
    outcome/status, byte count, SHA-256 of the raw body (never the body), the
    validated/truncated source name and the source address.  Tokens,
    Authorization headers and full request headers are never accepted here.
    """
    event: dict[str, Any] = {
        "event": "ingest_attempt",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": str(request_id),
        "outcome": str(outcome),
        "status_code": int(status_code),
        "bytes": max(0, int(byte_count)),
        "content_sha256": str(content_sha256),
        "source_name": str(source_name)[:200],
        "client": str(client)[:100],
    }
    if declared_bytes is not None:
        event["declared_bytes"] = max(0, int(declared_bytes))
    line = json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if outcome == "success":
        audit_logger.info("ingest_audit %s", line)
    else:
        audit_logger.warning("ingest_audit %s", line)
    with _AUDIT_LOCK:
        _AUDIT_BACKLOG.append(event)
    return event


def recent_ingest_audit() -> list[dict[str, Any]]:
    """Return copies of the bounded in-process audit backlog (oldest first)."""
    with _AUDIT_LOCK:
        return [dict(event) for event in _AUDIT_BACKLOG]


def clear_ingest_audit_backlog() -> None:
    """Clear the in-process backlog (does not affect emitted log records)."""
    with _AUDIT_LOCK:
        _AUDIT_BACKLOG.clear()
