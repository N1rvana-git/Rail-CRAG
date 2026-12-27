"""LangGraph state for the retrieval-evaluation/answer workflow.

Every node returns a partial update, so the state is declared with
``total=False``: only ``question`` is guaranteed on entry, and downstream nodes
read optional keys defensively.
"""
from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class AgentState(TypedDict, total=False):
    """State shared by the CRAG nodes.

    Args:
        question: User question.
        retrieved_documents: Retrieved chunks (content + provenance + scores).
        retrieval_trace: Compact retrieval diagnostics for the UI/API.
        evaluation_scores: Relevance score per chunk id.
        confidence: Retrieval-evaluation label (correct/ambiguous/incorrect),
            never an answer-confidence probability.
        knowledge_strips: LEGACY/EXPERIMENTAL field; ignored by generation.
        search_results: LEGACY/EXPERIMENTAL unverified snippets; ignored.
        final_context: Actual official-evidence prompt context for an accepted
            answer; empty for a code refusal.
        final_answer: Final answer or deterministic code refusal.
        citation_check: Shared answer-contract gate result.
        answer_evidence: Ordered official evidence for [1]..[N], empty on refusal.
        answer_policy: Explicit shared-policy outcome label.
    """

    question: str
    retrieved_documents: List[Dict[str, Any]]
    retrieval_trace: Dict[str, Any]
    evaluation_scores: Dict[str, float]
    confidence: str
    knowledge_strips: List[str]
    search_results: List[str]
    final_context: str
    final_answer: str
    citation_check: Dict[str, Any]
    answer_evidence: List[Dict[str, Any]]
    answer_policy: str
