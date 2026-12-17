"""Build the Phase-2 start baseline with both hit rules.

Runs the unchanged Phase-1 index on the revised 130-question eval_v2 and
writes docs/phase2_start_baseline.md plus a machine-readable JSON snapshot.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.rag.evaluation import evaluate_suite, load_eval_cases  # noqa: E402
from src.rag.reranker import build_reranker  # noqa: E402
from src.rag.retriever import HybridRetriever  # noqa: E402
from src.rag.store import get_store  # noqa: E402

EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
OUT_MD = ROOT / "docs" / "phase2_start_baseline.md"
OUT_JSON = ROOT / "docs" / "phase2_start_baseline.json"


def main() -> None:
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
    report = {
        "corpus_version": settings.corpus_version,
        "eval_version": json.loads((ROOT / "data" / "corpus_manifest.json").read_text(encoding="utf-8"))[
            "eval_v2_version"
        ],
        "queries": len(cases),
        "strict": evaluate_suite(retriever, cases, name="Hybrid + Rerank", strict=True),
        "legacy": evaluate_suite(retriever, cases, name="Hybrid + Rerank", strict=False),
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    strict = report["strict"]
    legacy = report["legacy"]
    lines = [
        "# Phase 2 起点基线",
        "",
        f"- 语料版本：`{report['corpus_version']}`（Phase 1 索引，未做 Phase 2 结构化改造）",
        f"- 评测集：`eval_v2` {report['eval_version']}，{report['queries']} 题",
        "- 配置：Hybrid + Rerank；hashing embedding；top_k=5",
        "- 命中规则：严格规则为 Phase 2 T0.1；旧规则为 Phase 1 实现（仅作对照）",
        "",
        "## 1. 新旧命中规则对照（answerable）",
        "",
        "| 规则 | HitRate@1 | HitRate@3 | HitRate@5 | MRR | nDCG@5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, item in (("严格规则（Phase 2）", strict), ("旧规则（Phase 1）", legacy)):
        lines.append(
            f"| {label} | {item['hit_rates']['1']:.2%} | {item['hit_rates']['3']:.2%} | "
            f"{item['hit_rates']['5']:.2%} | {item['mrr']:.4f} | {item['ndcg_at_max']:.4f} |"
        )
    lines += [
        "",
        "## 2. 按 category 的 HitRate@5（严格 vs 旧）",
        "",
        "| category | 题数 | 严格规则 | 旧规则 | 差值 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    categories = sorted(set(strict["by_category"]) | set(legacy["by_category"]))
    for category in categories:
        s = strict["by_category"][category]
        l = legacy["by_category"][category]
        delta = s["hit_rates"]["5"] - l["hit_rates"]["5"]
        lines.append(
            f"| {category} | {s['queries']} | {s['hit_rates']['5']:.2%} | "
            f"{l['hit_rates']['5']:.2%} | {delta:+.2%} |"
        )
    lines += [
        "",
        "## 3. negative 暴露（Top-5）",
        "",
        f"- 严格规则：A 级暴露率 {strict['negative']['a_tier_hit_rate']:.2%}，"
        f"Top-1 A 级暴露率 {strict['negative']['top1_a_tier_rate']:.2%}",
        f"- 旧规则：A 级暴露率 {legacy['negative']['a_tier_hit_rate']:.2%}，"
        f"Top-1 A 级暴露率 {legacy['negative']['top1_a_tier_rate']:.2%}",
        "",
        "## 4. 严格规则 Top-5 未命中清单",
        "",
    ]
    all_failures = []
    for category in categories:
        for detail in strict["by_category"][category].get("failure_details", []):
            all_failures.append(detail)
    if not all_failures:
        lines.append("无。")
    else:
        lines += [
            "| id | category | 问题 | 期望标准 | 期望条款 | Top-1 标准 | Top-1 条款 | Top-1 页 |",
            "| --- | --- | --- | --- | --- | --- | --- | ---: |",
        ]
        for detail in all_failures:
            lines.append(
                f"| {detail['id']} | {detail['category']} | {detail['question']} | "
                f"{detail.get('expected_standard') or ''} | {detail.get('expected_clause') or ''} | "
                f"{detail.get('top1_standard_no') or ''} | {detail.get('top1_clause') or ''} | "
                f"{detail.get('top1_page') or ''} |"
            )
    lines += [
        "",
        "## 5. 8 道条件选择题（E-V2-123～130）起点结果",
        "",
    ]
    by_id = {case["id"]: case for case in cases}
    new_ids = [f"E-V2-{n:03d}" for n in range(123, 131)]
    failed_ids = {detail["id"] for detail in all_failures}
    lines += [
        "| id | 是否 Top-5 命中 | 期望答案 | 期望表 | 行列条件 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for case_id in new_ids:
        case = by_id[case_id]
        lines.append(
            f"| {case_id} | {'否' if case_id in failed_ids else '是'} | "
            f"{case['expected_answer']} | {case['expected_table']} | "
            f"{case['expected_row_condition']} / {case['expected_col_condition']} |"
        )
    lines += [
        "",
        "说明：条件选择题的题面/期望答案来自 PDF 目视核对；起点索引仍是 Phase 1 的线性化表格，"
        "HitRate 只回答“正确标准且正文含关键词”，不检验是否选对行列。"
        "行列条件是否取对，将在 T3 用 `table_lookup` 与 PDF 答案做 8/8 对照。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
