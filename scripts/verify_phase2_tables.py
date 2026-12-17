"""Verify the 8 Phase-2 condition questions through table_lookup and retrieval."""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
sys.path.insert(0, str(ROOT))

from src.config import load_settings
from src.rag.evaluation import evaluate, load_eval_cases
from src.rag.reranker import build_reranker
from src.rag.retriever import HybridRetriever
from src.rag.store import get_store
from src.rag.table_lookup import lookup

EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
OUT = ROOT / "docs" / "phase2_table_lookup_verification.json"

CASES = {
    "E-V2-123": [
        ("GB/T 2585-2021", "表1", "轨头宽度", "75 kg/m"),
        ("GB/T 2585-2021", "表1", "钢轨高度", "75 kg/m"),
    ],
    "E-V2-124": [
        ("GB/T 2585-2021", "表1", "钢轨高度", "38 kg/m、43 kg/m"),
        ("GB/T 2585-2021", "表1", "钢轨高度", "50 kg/m、60 kg/m"),
    ],
    "E-V2-125": [("GB/T 5599-2019", "表5", "2级", "平稳性指标")],
    "E-V2-126": [("GB/T 5599-2019", "表4", "货车", "曲线半径250 m≤R≤400 m")],
    "E-V2-127": [("GB/T 37439-2019", "表4", "桥梁全长", "L>16 m")],
    "E-V2-128": [
        ("GB/T 37330-2019", "表2", "两护轨承轨槽外侧底脚间距离", "速度大于200 km/h")
    ],
    "E-V2-129": [
        ("GB/T 16904.2-2025", "表2", "距轨面高350 mm以上部分垂向尺寸", "最大允许误差")
    ],
    "E-V2-130": [("GB/T 16904.1-2006", "表1", "乘务员", "全整备")],
}


def compact(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def main() -> None:
    logging.disable(logging.CRITICAL)
    cases = {case["id"]: case for case in load_eval_cases(EVAL)}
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
    unique_cases = [cases[case_id] for case_id in CASES]
    retrieval_report = evaluate(
        retriever,
        unique_cases,
        name="condition-choice-retrieval",
        top_k=5,
        mode="hybrid",
        rerank=settings.rerank,
        strict=True,
    )
    results = []
    correct = 0
    for case_id, queries in CASES.items():
        case = cases[case_id]
        cells = []
        for standard_no, table_no, row, col in queries:
            cells.extend(lookup(standard_no, table_no, row, col))
        values = [str(cell["value"]) for cell in cells]
        expected = str(case["expected_answer"])
        ok = bool(values) and all(value in expected for value in values)
        if ok:
            correct += 1
        results.append(
            {
                "id": case_id,
                "question": case["question"],
                "expected_answer": expected,
                "expected_table": case.get("expected_table"),
                "expected_row_condition": case.get("expected_row_condition"),
                "expected_col_condition": case.get("expected_col_condition"),
                "lookup_values": values,
                "lookup_units": [str(cell.get("unit") or "") for cell in cells],
                "lookup_table_nos": [str(cell.get("table_no") or "") for cell in cells],
                "correct": ok,
            }
        )
    payload = {
        "table_lookup_correct": correct,
        "table_lookup_total": len(CASES),
        "retrieval_hit_rate_at_5": retrieval_report.hit_rate,
        "retrieval_failures": retrieval_report.failures,
        "cases": results,
        "note": (
            "检索路径的 HitRate@5 在 T0 起点已是 8/8；本阶段新增的是逐格精确取值，"
            "不是把关键词命中率再抬高。"
        ),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("table_lookup_correct", "table_lookup_total", "retrieval_hit_rate_at_5")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
