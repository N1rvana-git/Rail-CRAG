"""Single policy boundary for every paid/external-AI path.

The policy is an immutable startup snapshot held in :class:`Settings`.  A key
in the environment (including one loaded from ``.env``) is necessary but never
sufficient: the operator must also opt in with ``ALLOW_EXTERNAL_AI`` in the
process environment that starts the application.  Component constructors and
their actual call paths both consult this boundary, so injecting a client into
an offline-configured component does not silently re-enable paid calls.
"""
from __future__ import annotations

from typing import Any


class ExternalAIBlockedError(RuntimeError):
    """Raised when paid/external AI is requested without explicit startup opt-in."""


def external_ai_allowed(settings: Any) -> bool:
    """Return the immutable opt-in decision carried by ``settings``."""
    return bool(getattr(settings, "allow_external_ai", False))


def require_external_ai(settings: Any, purpose: str) -> None:
    """Fail closed for a script whose sole purpose is a paid external call."""
    if not external_ai_allowed(settings):
        raise ExternalAIBlockedError(
            f"{purpose} is blocked: set ALLOW_EXTERNAL_AI=1 in the startup "
            "process environment (a key or a .env entry alone is not consent)"
        )


def paid_chat_configured(settings: Any) -> bool:
    """Whether an OpenAI-compatible chat client may be constructed/called."""
    return external_ai_allowed(settings) and bool(
        getattr(settings, "openai_api_key", "")
    )


def paid_search_configured(settings: Any) -> bool:
    """Whether a Tavily client may be constructed/called."""
    return external_ai_allowed(settings) and bool(
        getattr(settings, "tavily_api_key", "")
    )


__all__ = [
    "ExternalAIBlockedError",
    "external_ai_allowed",
    "paid_chat_configured",
    "paid_search_configured",
    "require_external_ai",
]
