"""Rail-CRAG graph nodes: retrieval evaluation plus controlled answering.

Default Route A is ``retrieve → evaluate → generate | refuse``.  Only the
``correct`` retrieval-evaluation label may enter generation, using numbered
official evidence.  ``ambiguous`` and ``incorrect`` take the deterministic
code-refusal path.  The legacy refiner/rewriter/web-search methods remain as
experimental components for direct tests, but are not graph nodes and are
never called by the default workflow.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from ..components.answer_policy import (
    generate_trusted_answer,
    order_official_evidence,
    refuse_without_generation,
    select_official_evidence,
)
from ..components.evaluator import RetrievalEvaluator, determine_crag_action
from ..components.citation_check import (
    validate_answer,
)
from ..components.generator import AnswerGenerator
from ..components.refiner import KnowledgeRefiner
from ..components.rewriter import QueryRewriter
from ..components.search import WebSearcher
from ..config import Settings, load_settings
from ..rag.reranker import build_reranker
from ..rag.retriever import HybridRetriever
from ..rag.store import get_store
from ..utils.logging_utils import setup_logging
from .state import AgentState

_MAX_REFINE_DOCS = 3


class CRAGNodes:
    """Graph nodes for retrieval evaluation and controlled official answering.

    Args:
        settings: Optional settings override (tests).
        logger: Optional logger.
    """

    def __init__(self, settings: Settings | None = None, logger: logging.Logger | None = None) -> None:
        self._logger = logger or setup_logging(name="rail-crag")
        self._settings = settings or load_settings(require_keys=False)
        self._retriever = HybridRetriever(
            get_store(self._settings),
            rrf_k=self._settings.rrf_k,
            candidate_pool=self._settings.candidate_pool,
            default_mode=self._settings.retrieval_mode,
            default_rerank=self._settings.rerank,
            reranker=build_reranker(self._settings, logger=self._logger),
            query_expansion=self._settings.query_expansion,
            logger=self._logger,
        )
        self._evaluator = RetrievalEvaluator(self._settings, logger=self._logger)
        self._refiner = KnowledgeRefiner(self._evaluator)
        self._searcher = WebSearcher(self._settings, logger=self._logger)
        self._rewriter = QueryRewriter(self._settings, logger=self._logger)
        self._generator = AnswerGenerator(self._settings, logger=self._logger)

    def retrieve(self, state: AgentState) -> Dict[str, Any]:
        """Retrieve chunks with hybrid search.

        Args:
            state: Current state (``question`` required).

        Returns:
            Dict[str, Any]: ``retrieved_documents`` and ``retrieval_trace``.
        """
        question = state["question"]
        self._logger.info("[Node] retrieve mode=%s", self._settings.retrieval_mode)
        documents = self._retriever.retrieve(
            question,
            top_k=self._settings.retriever_k,
            mode=self._settings.retrieval_mode,
            rerank=self._settings.rerank,
        )
        trace = {
            "mode": self._settings.retrieval_mode,
            "rerank": self._settings.rerank,
            "top_k": self._settings.retriever_k,
            "returned": len(documents),
            "vector_error": next(
                (doc.get("vector_error") for doc in documents if doc.get("vector_error")), None
            ),
            "dense_degraded": any(
                bool(doc.get("dense_degraded")) for doc in documents
            ),
            "hits": [
                {
                    "id": doc.get("id"),
                    "path": doc.get("path"),
                    "source": doc.get("source"),
                    "score": doc.get("score"),
                    "bm25_rank": doc.get("bm25_rank"),
                    "vector_rank": doc.get("vector_rank"),
                }
                for doc in documents
            ],
        }
        return {"retrieved_documents": documents, "retrieval_trace": trace}

    def evaluate(self, state: AgentState) -> Dict[str, Any]:
        """Score retrieved chunks and return a retrieval-evaluation label.

        ``confidence`` here is an evaluator label about retrieval support, not
        the probability that the answer is true.  Route A uses it only to
        decide between official-evidence generation and controlled refusal.

        Args:
            state: Current state.

        Returns:
            Dict[str, Any]: ``evaluation_scores`` and ``confidence``.
        """
        self._logger.info("[Node] evaluate")
        documents = state.get("retrieved_documents", [])
        score_evidence = getattr(self._evaluator, "score_evidence", None)
        if callable(score_evidence):
            results = score_evidence(state["question"], documents)
        else:
            results = self._evaluator.score_documents(
                state["question"], [doc.get("content", "") for doc in documents]
            )
        scores = {
            str(doc.get("id") or index): result.score
            for index, (doc, result) in enumerate(zip(documents, results))
        }
        confidence = determine_crag_action(
            list(scores.values()),
            upper=self._settings.upper_threshold,
            lower=self._settings.lower_threshold,
        )
        return {"evaluation_scores": scores, "confidence": confidence}

    def refine_knowledge(self, state: AgentState) -> Dict[str, Any]:
        """LEGACY/EXPERIMENTAL: refine chunks into unverified strips.

        Not wired into the default graph and never called by generation.  The
        returned strings lack the full official source contract, so they must
        not be reused as answer evidence.

        Args:
            state: Current state.

        Returns:
            Dict[str, Any]: ``knowledge_strips``.
        """
        self._logger.info("[Node] refine_knowledge")
        documents = state.get("retrieved_documents", [])
        scores = state.get("evaluation_scores", {})
        # Refining every chunk multiplies the evaluator calls (one per strip).
        # Keep the best chunks by the score the evaluate node already computed.
        ranked = sorted(
            documents,
            key=lambda doc: scores.get(str(doc.get("id")), 0.0),
            reverse=True,
        )[:_MAX_REFINE_DOCS]

        refined: List[str] = []
        for doc in ranked:
            content = str(doc.get("content") or "")
            if not content:
                continue
            refined_text = self._refiner.refine(state["question"], content)
            if not refined_text:
                continue
            path = str(doc.get("path") or "")
            refined.append(f"【{path}】\n{refined_text}" if path else refined_text)
        return {"knowledge_strips": refined}

    def web_search(self, state: AgentState) -> Dict[str, Any]:
        """LEGACY/EXPERIMENTAL: fetch unverified web snippets.

        Not wired into the default graph.  Tavily snippets have no official
        standard/clause/page provenance and are never promoted to ``[n]``
        evidence or used to answer in Route A.

        Args:
            state: Current state.

        Returns:
            Dict[str, Any]: ``search_results``.
        """
        self._logger.info("[Node] web_search")
        rewritten = self._rewriter.rewrite(state["question"])
        results = self._searcher.search(rewritten, top_k=self._settings.search_k)
        return {"search_results": results}

    def generate(self, state: AgentState) -> Dict[str, Any]:
        """Generate only from ordered official evidence through shared policy.

        Legacy ``knowledge_strips``/``search_results`` state is ignored even
        if a caller prepopulates it.  Empty official evidence refuses without
        calling the generator.

        Args:
            state: Current state.

        Returns:
            Dict[str, Any]: official answer context/evidence, answer, validation
            and the explicit answer-policy outcome.
        """
        self._logger.info("[Node] generate")
        question = state["question"]
        evidence = select_official_evidence(
            question,
            state.get("retrieved_documents", []),
            limit=self._settings.retriever_k,
        )
        outcome = generate_trusted_answer(
            question, generator=self._generator, evidence=evidence
        )
        final_context = (
            ""
            if outcome.refused
            else self._generator._evidence_prompt(outcome.evidence)
        )
        return {
            "final_context": final_context,
            "final_answer": outcome.answer,
            "citation_check": outcome.validation,
            "answer_evidence": [] if outcome.refused else outcome.evidence,
            "answer_policy": outcome.reason,
        }

    def refuse(self, state: AgentState) -> Dict[str, Any]:
        """Deterministically refuse low-support retrieval without any API call."""
        self._logger.info("[Node] refuse")
        question = state["question"]
        evidence = select_official_evidence(
            question,
            state.get("retrieved_documents", []),
            limit=self._settings.retriever_k,
        )
        outcome = refuse_without_generation(
            question, generator=self._generator, evidence=evidence
        )
        return {
            "final_context": "",
            "final_answer": outcome.answer,
            "citation_check": outcome.validation,
            "answer_evidence": [],
            "answer_policy": outcome.reason,
        }

    @staticmethod
    def _numbered_evidence(evidence: List[Dict[str, Any]]) -> str:
        blocks: List[str] = []
        for index, item in enumerate(evidence, start=1):
            metadata = dict(item.get("metadata") or {})
            standard_no = metadata.get("standard_no") or "未知标准"
            clause = metadata.get("clause") or ""
            table_no = metadata.get("table_no") or ""
            page = metadata.get("page_start") or metadata.get("page") or ""
            locator = (
                "封面"
                if metadata.get("chunk_type") == "cover"
                else (table_no or (f"第{clause}条" if clause else "正文"))
            )
            blocks.append(
                f"[{index}] {standard_no} {locator}（第{page}页）\n"
                f"{str(item.get('content') or '').strip()}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _order_evidence(
        question: str, evidence: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Put the evidence type named by the question first."""
        return order_official_evidence(question, evidence)

    def _validate_answer(
        self,
        answer: str,
        evidence: List[Dict[str, Any]],
        *,
        attempt: int,
    ) -> Dict[str, Any]:
        return validate_answer(answer, evidence, attempt=attempt)
