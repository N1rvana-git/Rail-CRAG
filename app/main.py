"""Revision 5 T4: FastAPI service for Rail-CRAG.

The ``/ask`` endpoint calls the same answer-chain function as
``scripts/run_answers.py``; retrieval, evidence ordering, generation and
citation checking are not duplicated here.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_answers import answer_question  # noqa: E402
from src.components.citation_check import extract_citations  # noqa: E402
from src.components.generator import AnswerGenerator  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.rag.reranker import build_reranker  # noqa: E402
from src.rag.retriever import HybridRetriever  # noqa: E402
from src.rag.standard_ids import normalize  # noqa: E402
from src.rag.store import get_store  # noqa: E402

STANDARDS_META = ROOT / "data" / "standards_meta.json"
_MODEL_ROOT = ROOT / "models"


@dataclass
class Runtime:
    """Objects needed by the answer chain and health endpoint."""

    settings: Any
    store: Any
    retriever: Any
    generator: AnswerGenerator


_runtime: Runtime | None = None


def build_runtime() -> Runtime:
    """Construct the real offline-or-configured runtime lazily."""
    settings = load_settings(require_keys=False)
    store = get_store(settings)
    retriever = HybridRetriever(
        store,
        rrf_k=settings.rrf_k,
        candidate_pool=settings.candidate_pool,
        default_mode=settings.retrieval_mode,
        default_rerank=settings.rerank,
        reranker=build_reranker(settings),
        query_expansion=settings.query_expansion,
    )
    return Runtime(
        settings=settings,
        store=store,
        retriever=retriever,
        generator=AnswerGenerator(settings),
    )


def get_runtime() -> Runtime:
    """Return the cached runtime, building it on first use."""
    global _runtime
    if _runtime is None:
        _runtime = build_runtime()
    return _runtime


class AskRequest(BaseModel):
    """Request body for ``POST /ask``."""

    question: str = Field(min_length=1, max_length=4000)


class Citation(BaseModel):
    """One cited official-evidence entry in answer-number order.

    ``index`` is the ``[n]`` used in the answer and prompt; ``id`` is the
    corresponding evidence chunk id.  ``table_no`` is set for table evidence.
    """

    index: int
    id: str
    standard_no: str
    clause: str
    table_no: str = ""
    page: int | None = None
    source_file: str


class AskResponse(BaseModel):
    """Response body for ``POST /ask``."""

    answer: str
    refused: bool
    citations: list[Citation]
    version_status: str
    latency_ms: float


@lru_cache(maxsize=1)
def _standards_entries() -> tuple[dict[str, Any], ...]:
    if not STANDARDS_META.exists():
        return ()
    return tuple(json.loads(STANDARDS_META.read_text(encoding="utf-8")))


def _version_status(answer: str) -> str:
    import re

    match = re.search(r"【版本状态】(.*?)(?=【|$)", answer or "", re.S)
    return match.group(1).strip() if match else "未知"


def _citations(evidence: list[dict[str, Any]], answer: str) -> list[Citation]:
    cited_ids = set(extract_citations(answer))
    items = evidence if cited_ids else []
    citations: list[Citation] = []
    for index, item in enumerate(items, start=1):
        if index not in cited_ids:
            continue
        metadata = dict(item.get("metadata") or {})
        page = metadata.get("page_start", metadata.get("page"))
        citations.append(
            Citation(
                index=index,
                id=str(item.get("id") or ""),
                standard_no=str(metadata.get("standard_no") or ""),
                clause=str(metadata.get("clause") or ""),
                table_no=str(metadata.get("table_no") or ""),
                page=int(page) if page not in (None, "") else None,
                source_file=str(metadata.get("source_file") or metadata.get("source") or ""),
            )
        )
    return citations


def _embedding_model_ready(settings: Any) -> bool:
    backend = str(settings.embedding_backend or "").lower()
    if backend in {"hashing", "auto"}:
        return True
    if backend == "bge":
        model = str(settings.embedding_model or "")
        candidate = Path(model)
        if candidate.is_dir():
            return True
        short_name = model.rsplit("/", 1)[-1]
        return (_MODEL_ROOT / short_name / "config.json").exists()
    if backend == "openai":
        return bool(settings.embedding_api_key and (settings.embedding_base_url or settings.openai_base_url))
    return False


app = FastAPI(title="Rail-CRAG API", version="0.5.0")


@app.get("/health")
def health() -> dict[str, Any]:
    """Return index, embedding and model readiness information."""
    settings = load_settings(require_keys=False)
    index_dir = Path(settings.chroma_persist_dir)
    index_exists = index_dir.is_dir()
    chunks = 0
    if index_exists:
        try:
            chunks = int(get_store(settings).count())
        except Exception:  # noqa: BLE001 - health should still answer
            chunks = 0
    return {
        "index_exists": index_exists,
        "chunks": chunks,
        "embedding_backend": settings.embedding_backend,
        "embedding_model": settings.embedding_model,
        "model_ready": _embedding_model_ready(settings),
        "chat_model_ready": bool(settings.openai_api_key),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer one question with the shared Retrieval -> LLM -> citation chain."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be blank")
    runtime = get_runtime()
    result = answer_question(
        question,
        retriever=runtime.retriever,
        generator=runtime.generator,
        settings=runtime.settings,
    )
    evidence = list(result.get("evidence") or [])
    answer = str(result.get("answer") or "")
    return AskResponse(
        answer=answer,
        refused=bool(result.get("refused")),
        citations=_citations(evidence, answer),
        version_status=_version_status(answer),
        latency_ms=round(
            float(result.get("latency_ms") or 0.0)
            + float(result.get("retrieval_latency_ms") or 0.0),
            1,
        ),
    )


@app.get("/standards/{standard_no:path}")
def standard(standard_no: str) -> dict[str, Any]:
    """Return the ``standards_meta`` entry for one standard number."""
    entries = _standards_entries()
    exact = {str(entry.get("standard_no") or ""): entry for entry in entries}
    if standard_no in exact:
        return dict(exact[standard_no])
    wanted = normalize(standard_no)
    for entry in entries:
        if normalize(str(entry.get("standard_no") or "")) == wanted:
            return dict(entry)
    raise HTTPException(status_code=404, detail=f"standard not found: {standard_no}")
