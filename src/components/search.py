"""LEGACY/EXPERIMENTAL Tavily snippet wrapper, disabled in Route A.

Snippets are unverified plain strings without official standard/clause/page
provenance.  The default graph never calls this component and the generator
never promotes them to official numbered evidence.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from tavily import TavilyClient

from ..config import Settings
from ..external_ai import external_ai_allowed, paid_search_configured


class WebSearcher:
    """Web search wrapper using Tavily."""

    def __init__(
        self,
        api_key: str | Settings,
        logger: Optional[logging.Logger] = None,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        """Initialize web searcher.

        Args:
            api_key: Tavily API key (legacy, never enables itself) or Settings.
            logger: Optional logger.
            settings: Settings carrying the explicit startup opt-in.  Required
                for construction when a plain key string is passed.
        """
        if isinstance(api_key, Settings):
            settings = api_key
            api_key = settings.tavily_api_key
        self._settings = settings
        self._api_key = str(api_key or "")
        self._logger = logger or logging.getLogger(__name__)
        self._client = (
            TavilyClient(api_key=self._api_key)
            if settings is not None and paid_search_configured(settings)
            else None
        )

    def search(self, query: str, top_k: int = 5) -> List[str]:
        """Search the web and return top-k snippets.

        Args:
            query: Search query.
            top_k: Number of results.

        Returns:
            List[str]: List of result snippets.
        """
        if (
            not self._api_key
            or self._client is None
            or self._settings is None
            or not external_ai_allowed(self._settings)
        ):
            self._logger.warning("TAVILY_API_KEY not set; skipping web search")
            return []

        try:
            response = self._client.search(query=query, max_results=top_k)
            results = response.get("results", [])
            snippets = [r.get("content", "") or r.get("snippet", "") for r in results]
            return [s for s in snippets if s]
        except Exception as exc:
            self._logger.exception("Web search failed: %s", exc)
            return []
