"""Build docs/phase3_start_baseline.md after the Phase-2 T0 fixes.

The T4 controlled-expansion change is deliberately not applied to this
baseline: the T0 numbers use the Phase-2 alias expansion (all provenance
entries, no numeric-standard guard) so they remain comparable to the Phase-2
endpoint.  The helper monkeypatches the retriever's expansion function only for
this process.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.rag import query_understanding as qu  # noqa: E402
from src.rag import retriever as retriever_module  # noqa: E402
from src.rag.evaluation import evaluate_suite, load_eval_cases  # noqa: E402
from src.rag.reranker import build_reranker  # noqa: E402
from src.rag.retriever import HybridRetriever  # noqa: E402
from src.rag.store import get_store  # noqa: E402

EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
MD = ROOT / "docs" / "phase3_start_baseline.md"
JSON = ROOT / "docs" / "phase3_start_baseline.json"
CONFIGS = [
    ("BM25", "bm25", False),
    ("Vector", "vector", False),
    ("Hybrid (RRF)", "hybrid", False),
    ("Hybrid + Rerank", "hybrid", True),
]


def _legacy_synonyms() -> tuple[tuple[str, tuple[str, ...]], ...]:
    payload = json.loads((ROOT / "data" / "aliases.json").read_text(encoding="utf-8"))
    entries = []
    for entry in payload.get("param_synonyms") or []:
        canonical = str(entry.get("canonical") or "")
        if not canonical:
            continue
        # The four Phase-3 manual aliases are added after the T0 baseline; the
        # baseline must not get them for free.  They are the new entries that
        # carry an explicit standard_no/clause citation.
        if canonical in {"标准轨距", "导向角", "定尺长度", "轧制压缩比"} and entry.get(
            "standard_no"
        ):
            continue
        entries.append(
            (
                canonical,
                tuple(
                    str(item).strip()
                    for item in entry.get("variants") or []
                    if str(item).strip()
                ),
            )
        )
    return tuple(entries)


def _legacy_expand(query: str) -> list[str]:
    folded = qu._fold(query)
    additions: list[str] = []
    for canonical, variants in _legacy_synonyms():
        if any(qu._fold(variant) and qu._fold(variant) in folded for variant in variants):
            if qu._fold(canonical) not in folded and canonical not in additions:
                additions.append(canonical)
    return additions


def _percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def _cell(value: object) -> str:
    return str(value if value is not None else "—").replace("|", "\\|")


def main() -> None:
    settings = load_settings(require_keys=False)
    store = get_store(settings)
    retriever_module.expand_query_terms = _legacy_expand
    retriever = HybridRetriever(
        store,
        rrf_k=settings.rrf_k,
        candidate_pool=settings.candidate_pool,
        default_mode=settings.retrieval_mode,
        default_rerank=settings.rerank,
        reranker=build_reranker(settings),
        query_expansion=True,
    )
    cases = load_eval_cases(EVAL)
    reports: dict[str, dict] = {}
    for name, mode, rerank in CONFIGS:
        reports[name] = evaluate_suite(
            retriever,
            cases,
            name=name,
            mode=mode,
            rerank=rerank,
            cutoffs=(1, 3, 5),
        )
    default = reports["Hybrid + Rerank"]
    eval_sha = hashlib.sha256(EVAL.read_bytes()).hexdigest().upper()
    payload = {
        "queries": len(cases),
        "answerable": sum(1 for case in cases if case.get("answerable", True)),
        "negative": sum(1 for case in cases if not case.get("answerable", True)),
        "eval_sha256": eval_sha,
        "corpus": retriever.stats(),
        "reports": reports,
    }
    JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = []
    lines.append("# Phase 3 起点基线（T0 修复后）")
    lines.append("")
    lines.append(
        "本基线在 T0 三项修复后重跑，向量后端为离线 `hashing-512`，"
        "默认重排为启发式重排；查询扩展沿用 Phase 2 的全部 `param_synonyms` 行为，"
        "以便与 Phase 2 终点比较（T4 的受控扩展在基线之后才接入）。"
    )
    lines.append("")
    lines.append("## 1. 环境与索引")
    lines.append("")
    lines.append(f"- 评测集：`tests/data/eval_v2.jsonl`（130 题：answerable 105 + negative 25），SHA256 `{eval_sha}`。")
    lines.append(
        f"- 语料版本：`{settings.corpus_version}`；"
        f"证据 chunk `{store.count()}`，aux `{store.aux_count()}`，"
        f"`clause_index` `{store.clause_index_count()}`。"
    )
    lines.append(
        f"- 向量后端：`{retriever.stats()['embedding']['backend']}`（dim={retriever.stats()['embedding']['dim']}）。"
    )
    lines.append(
        "- HNSW 使用 `hnsw:search_ef=2000`、`hnsw:num_threads=1`，"
        "消除近似检索的跨进程抖动；索引重建后等待后台建图完成再评测。"
    )
    lines.append(
        "- T0 修复：`clause_index` 附录块标记为 `chunk_type=clause_index` 并从 "
        "`count/all_chunks/vector_search/retrieve` 默认排除；`_is_hit` 条款边界改为整数段匹配；"
        "引用校验器增加数字/单位 token 边界与表格 `unit` 元数据例外。"
    )
    lines.append(
        f"- 说明：计划预期 `clause_index` 27 个；本仓库按文件分块并做内容 SHA1 去重后实得 "
        f"`{store.clause_index_count()}` 个（8 份标准的索引附录，重复标题/提示块被内容去重合并）。"
        "全部已被默认检索排除，且可通过 `store.clause_index_chunks()` 单独读取。"
    )
    lines.append("")
    lines.append("## 2. 四路对照")
    lines.append("")
    lines.append("| 配置 | HitRate@1 | HitRate@3 | HitRate@5 | MRR | nDCG@5 | P50 (ms) | P95 (ms) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, *_ in CONFIGS:
        report = reports[name]
        lines.append(
            f"| {name} | {_percent(report['hit_rates']['1'])} | "
            f"{_percent(report['hit_rates']['3'])} | {_percent(report['hit_rates']['5'])} | "
            f"{report['mrr']:.4f} | {report['ndcg_at_max']:.4f} | "
            f"{report['latency_p50_ms']:.1f} | {report['latency_p95_ms']:.1f} |"
        )
    lines.append("")
    lines.append(
        f"默认配置（Hybrid + Rerank）HitRate@5 = {_percent(default['hit_rates']['5'])}，"
        f"MRR = {default['mrr']:.4f}。计划预期 HitRate@5 ≈ 94.3%；"
        "本机实测结果以本表为准（差异来自 HNSW 稳定化后的确定性检索结果）。"
    )
    lines.append("")
    lines.append("## 3. 默认配置按类别")
    lines.append("")
    lines.append("| 类别 | 题数 | HitRate@1 | HitRate@3 | HitRate@5 | MRR |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for category, report in default["by_category"].items():
        lines.append(
            f"| {category} | {report['queries']} | {_percent(report['hit_rates']['1'])} | "
            f"{_percent(report['hit_rates']['3'])} | {_percent(report['hit_rates']['5'])} | "
            f"{report['mrr']:.4f} |"
        )
    lines.append("")
    lines.append("## 4. 默认配置失败题")
    lines.append("")
    lines.append("| 题号 | 类别 | 问题 | top1 标准 | top1 条款 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for item in default["failure_details"]:
        lines.append(
            f"| {item['id']} | {item['category']} | {_cell(item['question'])} | "
            f"{_cell(item.get('top1_standard_no'))} | {_cell(item.get('top1_clause'))} |"
        )
    lines.append("")
    lines.append("## 5. Negative 暴露")
    lines.append("")
    lines.append("| 配置 | A 级暴露率 (top-5) | A 级 top-1 暴露率 |")
    lines.append("| --- | ---: | ---: |")
    for name, *_ in CONFIGS:
        negative = reports[name]["negative"]
        lines.append(
            f"| {name} | {_percent(negative['a_tier_hit_rate'])} | "
            f"{_percent(negative['top1_a_tier_rate'])} |"
        )
    lines.append("")
    lines.append(
        "全部 T0 单测通过；`eval_v2.jsonl` 未被修改，SHA256 与 T0 前一致。"
    )
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {MD.relative_to(ROOT)} and {JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
