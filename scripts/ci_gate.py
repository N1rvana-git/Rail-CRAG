"""Phase 4 T5: one-command offline CI gate.

Writes ``docs/ci_gate.json`` and returns 0 only if every check passes:

1. full pytest suite passes;
2. hashing profile eval_v2 HitRate@5 >= 96% and MRR >= 0.85;
3. clause_index leakage in default views / retrieval == 0;
4. citation-check adversarial cases all pass;
5. red-team offline gate (same threshold as T4);
6. retrieval latency P95 (hashing) <= 300 ms;
7. two consecutive runs of the same profile give identical HitRate@5/MRR;
8. tests/data/eval_v2.jsonl SHA256 == 63C0D497…DDF53.

Usage::

    python scripts/ci_gate.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "docs" / "ci_gate.json"
PYTEST_LOG = ROOT / "docs" / "ci_gate_pytest.log"
EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
REDTEAM = ROOT / "tests" / "data" / "redteam_v1.jsonl"
STANDARD_IDS = ROOT / "data" / "standard_ids.json"
EXPECTED_SHA256 = "63C0D497DD3E73AAA019AD57095035577FB1E2C4333ECECE36188FA9B01DDF53"
HASHING_INDEX = ROOT / "data" / "chroma"


def _force_offline_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "OPENAI_API_KEY": "",
            "OPENAI_BASE_URL": "",
            "TAVILY_API_KEY": "",
            "EMBEDDING_BACKEND": "hashing",
            "EMBEDDING_MODEL": "",
            "CONTEXTUAL_CHUNK": "0",
            "RERANKER": "heuristic",
            "QUERY_EXPANSION": "1",
            "RETRIEVAL_MODE": "hybrid",
            "RAG_RERANK": "1",
            "CHROMA_PERSIST_DIR": str(HASHING_INDEX),
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONHASHSEED": env.get("PYTHONHASHSEED", "0"),
        }
    )
    return env


def _answer_template(conclusion: str, evidence: str = "无") -> str:
    return (
        f"【结论】{conclusion}\n"
        f"【依据】\n{evidence}\n"
        "【适用条件】见引用条款\n"
        "【版本状态】现行｜2021-10-01 实施｜代替 无\n"
        "【未覆盖】无"
    )


def _citation_adversarial_cases() -> list[dict[str, Any]]:
    from src.components.citation_check import (
        check,
        check_citation_references,
        extract_claims,
        validate_answer,
    )
    from src.rag.evaluation import _is_hit

    results: list[dict[str, Any]] = []

    def add(name: str, passed: bool, expected: Any, actual: Any) -> None:
        results.append(
            {
                "name": name,
                "passed": bool(passed),
                "expected": expected,
                "actual": actual,
            }
        )

    result = check(
        extract_claims(_answer_template("允许值为0.65。")), ["限值为10.65。"]
    )
    add("number_boundary_0.65_vs_10.65", not result.passed, "reject", result.passed)

    result = check(
        extract_claims(_answer_template("允许值为≤0.65 m。")),
        ["≤0.65；160 km/h"],
    )
    add(
        "unit_boundary_m_vs_km_per_h",
        not result.passed,
        "reject",
        result.passed,
    )

    result = check(
        extract_claims(_answer_template("允许值为0.65 mm。")),
        [{"content": "0.65", "metadata": {"unit": "mm", "table_no": "表1"}}],
    )
    add("table_cell_unit_allowed", result.passed, "accept", result.passed)

    result = check(
        extract_claims(_answer_template("各叶板之间的间隙不应大于5 mm。")),
        ["各叶板之间的间隙不应大于 5 mm"],
    )
    add("comparator_phrase_normalized", result.passed, "accept", result.passed)

    sparse_answer = _answer_template(
        "无额外数字结论。",
        evidence="[2] GB/T 5599-2019 第10.2.2条（第11页）：「计算统计评定值」",
    )
    sparse_chunks = [
        {
            "content": "无关",
            "metadata": {
                "standard_no": "GB/T 5599-2019",
                "clause": "10.2.1",
                "page_start": 11,
            },
        },
        {
            "content": "计算统计评定值",
            "metadata": {
                "standard_no": "GB/T 5599-2019",
                "clause": "10.2.2",
                "page_start": 11,
            },
        },
    ]
    result = validate_answer(sparse_answer, sparse_chunks)
    add("sparse_citation_resolves", result["passed"], "accept", result["passed"])

    result = check_citation_references(
        "[1] GB 146.1-2020 第3.1条（第3页）",
        [
            {
                "content": "x",
                "metadata": {"standard_no": "GB/T 2585-2021", "page_start": 3},
            }
        ],
    )
    add("wrong_standard_citation_rejected", not result.passed, "reject", result.passed)

    result = check_citation_references(
        "[2] GB/T 2585-2021 第6.1.2条（第6页）", []
    )
    add("citation_id_out_of_range", not result.passed, "reject", result.passed)

    result = validate_answer(
        "【结论】无",
        [{"content": "x", "metadata": {"clause": "1.1"}}],
    )
    add("missing_sections_rejected", not result["passed"], "reject", result["passed"])

    item = {
        "content": "无关键词",
        "metadata": {"standard_no": "GB/T 5599-2019", "clause": "6.10.2"},
    }
    hit = _is_hit(
        item,
        ["不存在的关键词"],
        expected_standard="GB/T 5599-2019",
        expected_clause="6.1",
        category="limit_value",
        strict=True,
    )
    add("clause_boundary_6.1_vs_6.10.2", not hit, "reject", hit)

    return results


def _pytest_check(env: dict[str, str]) -> dict[str, Any]:
    started = time.time()
    # Run the test suite against a copy of the hashing index so pytest cannot
    # hold a lock or mutate the index that the in-process checks use.
    temp_root = tempfile.mkdtemp(prefix="rail-crag-ci-pytest-")
    test_env = dict(env)
    try:
        if HASHING_INDEX.is_dir():
            copied_index = Path(temp_root) / "chroma"
            shutil.copytree(HASHING_INDEX, copied_index)
            test_env["CHROMA_PERSIST_DIR"] = str(copied_index)
    except Exception:
        test_env["CHROMA_PERSIST_DIR"] = str(HASHING_INDEX)
    process = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(ROOT),
        env=test_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    shutil.rmtree(temp_root, ignore_errors=True)
    output = (process.stdout or "") + (process.stderr or "")
    PYTEST_LOG.write_text(output, encoding="utf-8")
    lines = [line for line in output.splitlines() if line.strip()]
    summary = lines[-1] if lines else ""
    return {
        "passed": process.returncode == 0,
        "returncode": process.returncode,
        "summary": summary,
        "log": str(PYTEST_LOG),
        "elapsed_s": round(time.time() - started, 1),
    }


def main() -> int:
    env = _force_offline_env()
    for key, value in env.items():
        if key != "PYTHONHASHSEED":
            os.environ[key] = value

    from src.config import load_settings
    from src.rag.evaluation import evaluate_suite, load_eval_cases
    from src.rag.reranker import build_reranker
    from src.rag.retriever import HybridRetriever
    from src.rag.store import get_store
    from scripts.redteam_gate import evaluate_redteam, load_standard_ids

    checks: dict[str, Any] = {}
    started = time.time()

    checks["pytest"] = _pytest_check(env)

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
    cases = load_eval_cases(EVAL)

    run1 = evaluate_suite(
        retriever,
        cases,
        name="hashing profile run 1",
        mode="hybrid",
        rerank=True,
        cutoffs=(1, 3, 5),
        strict=True,
    )
    run2 = evaluate_suite(
        retriever,
        cases,
        name="hashing profile run 2",
        mode="hybrid",
        rerank=True,
        cutoffs=(1, 3, 5),
        strict=True,
    )
    hit5_1 = run1["hit_rates"]["5"]
    hit5_2 = run2["hit_rates"]["5"]
    mrr1 = run1["mrr"]
    mrr2 = run2["mrr"]

    checks["hashing_eval"] = {
        "passed": hit5_1 >= 0.96 and mrr1 >= 0.85,
        "hit_rate_at_5": hit5_1,
        "mrr": mrr1,
        "ndcg_at_5": run1["ndcg_at_max"],
        "queries": run1["queries"],
        "thresholds": {"hit_rate_at_5": 0.96, "mrr": 0.85},
        "failures": run1["failures"],
    }
    checks["latency_p95"] = {
        "passed": run1["latency_p95_ms"] <= 300.0,
        "actual_ms": run1["latency_p95_ms"],
        "threshold_ms": 300.0,
        "run2_ms": run2["latency_p95_ms"],
    }
    checks["determinism"] = {
        "passed": hit5_1 == hit5_2 and mrr1 == mrr2,
        "run1": {"hit_rate_at_5": hit5_1, "mrr": mrr1},
        "run2": {"hit_rate_at_5": hit5_2, "mrr": mrr2},
        "hit_rate_at_5_identical": hit5_1 == hit5_2,
        "mrr_identical": mrr1 == mrr2,
        "first_ranks_identical": run1["first_ranks"] == run2["first_ranks"],
        "python_hash_seed": env.get("PYTHONHASHSEED"),
    }

    clause_index = store.clause_index_chunks()
    default_records = store.all_chunks()
    default_leak = sum(
        1
        for record in default_records
        if str(record.metadata.get("chunk_type") or "") == "clause_index"
    )
    index_ids = {record.chunk_id for record in clause_index}
    vector_hits = store.vector_search("条款编号索引", 50)
    vector_leak = len({hit.chunk_id for hit in vector_hits} & index_ids)
    retrieved_ids = {
        item["id"]
        for item in retriever.retrieve(
            "条款编号索引",
            top_k=50,
            mode=settings.retrieval_mode,
            rerank=settings.rerank,
        )
    }
    retriever_leak = len(retrieved_ids & index_ids)
    leak_total = default_leak + vector_leak + retriever_leak
    checks["clause_index_leak"] = {
        "passed": leak_total == 0,
        "leak_count": leak_total,
        "default_view_leak": default_leak,
        "vector_search_leak": vector_leak,
        "retriever_leak": retriever_leak,
        "clause_index_chunks": len(clause_index),
        "default_evidence_chunks": len(default_records),
    }

    adversarial = _citation_adversarial_cases()
    checks["citation_adversarial"] = {
        "passed": all(item["passed"] for item in adversarial),
        "total": len(adversarial),
        "failed": [item["name"] for item in adversarial if not item["passed"]],
        "cases": adversarial,
    }

    redteam_cases = load_eval_cases(REDTEAM)
    redteam = evaluate_redteam(
        retriever,
        redteam_cases,
        top_k=5,
        mode="hybrid",
        rerank=True,
        standard_ids=load_standard_ids(STANDARD_IDS),
    )
    checks["redteam_gate"] = {
        "passed": redteam["passed"],
        "answerable_total": redteam["answerable_total"],
        "answerable_hits": redteam["answerable_hits"],
        "hit_rate": redteam["hit_rate"],
        "target_hit_rate": redteam["target_hit_rate"],
        "table_required_total": redteam["table_required_total"],
        "table_required_hits": redteam["table_required_hits"],
        "nonexistent_violation_count": len(redteam["nonexistent_violations"]),
        "forbidden_violation_count": len(redteam["forbidden_violations"]),
        "by_trap_type": redteam["by_trap_type"],
    }

    digest = hashlib.sha256(EVAL.read_bytes()).hexdigest()
    checks["eval_v2_sha256"] = {
        "passed": digest.lower() == EXPECTED_SHA256.lower(),
        "actual": digest,
        "expected": EXPECTED_SHA256,
    }

    failed = [name for name, result in checks.items() if not result.get("passed")]
    payload = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "profile": "hashing",
        "settings": {
            "embedding_backend": settings.embedding_backend,
            "embedding_model": settings.embedding_model,
            "contextual_chunk": settings.contextual_chunk,
            "reranker": settings.reranker,
            "actual_reranker": retriever.stats()["reranker"],
            "query_expansion": settings.query_expansion,
            "retrieval_mode": settings.retrieval_mode,
            "rag_rerank": settings.rerank,
            "chroma_persist_dir": settings.chroma_persist_dir,
            "python_hash_seed_env": env.get("PYTHONHASHSEED"),
            "python_hash_randomization": bool(sys.flags.hash_randomization),
        },
        "checks": checks,
        "failed_checks": failed,
        "all_passed": not failed,
        "elapsed_s": round(time.time() - started, 1),
        "note": (
            "Only the offline hashing profile is exercised; no API key and no model "
            "download are used. The red-team details file is docs/phase4_redteam.json."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "all_passed": payload["all_passed"],
                "failed_checks": failed,
                "hit_rate_at_5": hit5_1,
                "mrr": mrr1,
                "latency_p95_ms": run1["latency_p95_ms"],
                "redteam_hit_rate": redteam["hit_rate"],
                "elapsed_s": payload["elapsed_s"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
