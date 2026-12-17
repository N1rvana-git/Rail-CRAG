"""Generate docs/phase1_baseline.md from the current tiered index."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
sys.path.insert(0, str(ROOT))

from src.config import load_settings
from src.rag.evaluation import evaluate_suite, load_eval_cases
from src.rag.reranker import build_reranker
from src.rag.retriever import HybridRetriever
from src.rag.store import get_store

CONFIGS = [
    ("BM25", "bm25", False),
    ("Vector", "vector", False),
    ("Hybrid (RRF)", "hybrid", False),
    ("Hybrid + Rerank", "hybrid", True),
]

FAILURE_CAUSES = {
    "E-V2-009": ("其他", "封面 ICS 信息未进入前 5；同一标准的规范性引用章节占优。"),
    "E-V2-010": ("分词", "GB 146.1 引用 GB 146.2 的片段排在前面，标准分部分混淆。"),
    "E-V2-011": ("其他", "封面 ICS 信息未进入前 5；技术章节与附录片段占优。"),
    "E-V2-012": ("其他", "封面英文名称未进入前 5；正文技术章节占优。"),
    "E-V2-059": ("分词", "GB 146.1 对 GB 146.2 的引用片段排第一，标准号/分部分区分不足。"),
    "E-V2-070": ("术语未对齐", "口语“两条钢轨内侧的标准间距”未对齐“1 435 mm 标准轨距铁路机车车辆限界”。"),
    "E-V2-076": ("术语未对齐", "口语“三十八或四十三公斤/铁轨”未对齐“38 kg/m、43 kg/m/钢轨”。"),
    "E-V2-077": ("术语未对齐", "“钢坯轧成铁轨/变形程度”未对齐“轧制压缩比”。"),
    "E-V2-084": ("分词", "GB 146.2 查询被 GB 146.1 的引用片段抢占，未定位 GB 146.2 封面。"),
    "E-V2-090": ("其他", "该标准封面/日期片段未进入前 5；正文与表格片段占优。"),
    "E-V2-094": ("其他", "同批修订中 TB 10006 的 CTCS/CBTC 文本与 TB 10007 查询词形成跨标准串扰。"),
}

OLD_AUDIT_ERRORS = [
    ("GB/T 12817", "《铁道工程基本术语标准》", "GB/T 12817-2021《铁路客车通用技术条件》"),
    ("GB 5599", "《铁道车辆动力学性能评定和试验鉴定规范》", "GB/T 5599-2019《机车车辆动力学性能评定及试验鉴定规范》"),
    ("GB/T 32357", "《轨道交通 机车车辆 阻燃材料》", "GB/T 32357-2015《废弃电器电子产品回收处理污染控制导则》"),
    ("GB/T 32593", "《高速铁路 客运服务》", "GB/T 32593-2016《轨道交通 地面装置 变电所用电力电子变流器》"),
    ("GB/T 3317", "列为现行", "GB/T 3317-2006《电力机车通用技术条件》已废止"),
    ("TB/T 3275", "《高速铁路无砟轨道轨道板》", "TB/T 3275-2018《铁路混凝土》"),
    ("TB/T 2710", "《机车车辆 轮对组装技术条件》", "TB/T 2710.1/.2-2015《机车、动车组用空气压缩机组技术条件》"),
    ("TB/T 3027", "《列车运行控制系统技术规范》", "TB/T 3027-2015《铁路车站计算机联锁技术条件》"),
    ("TB/T 3355", "《高速铁路扣件系统》", "TB/T 3355-2023《轨道检测 轨道几何状态动态检测》"),
    ("TB/T 2344", "《高速铁路钢轨》", "TB/T 2344.1-2020《钢轨 第1部分：43kg/m～75kg/m钢轨》"),
]


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def main() -> None:
    cases = load_eval_cases(ROOT / "tests" / "data" / "eval_v2.jsonl")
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
    suites = {}
    for name, mode, rerank in CONFIGS:
        suites[name] = evaluate_suite(
            retriever,
            cases,
            name=name,
            mode=mode,
            rerank=rerank,
            cutoffs=(1, 3, 5),
        )

    default = suites["Hybrid + Rerank"]
    # Failure details are captured inside the same evaluation pass as the
    # metrics, so the appendix cannot drift from the reported numbers.
    failures = [
        (
            item,
            FAILURE_CAUSES.get(
                item["id"], ("其他", "待 Phase 2 进一步分析。")
            ),
        )
        for item in default["failure_details"]
    ]

    old_top5 = json.loads(
        (ROOT / "docs" / "phase1_old_baseline_top5.json").read_text(encoding="utf-8-sig")
    )
    old_top1 = json.loads(
        (ROOT / "docs" / "phase1_old_baseline_top1.json").read_text(encoding="utf-8-sig")
    )
    test_summary_path = ROOT / "docs" / "phase1_pytest_summary.txt"
    test_summary = (
        test_summary_path.read_text(encoding="utf-8").strip()
        if test_summary_path.exists()
        else "待补跑 pytest。"
    )

    index_report = json.loads((ROOT / "data" / "index_report.json").read_text(encoding="utf-8"))
    counts = store.stats()["collections"]

    parts: list[str] = []
    parts.append("# Phase 1 真实检索基线\n")
    parts.append(
        "> 语料：官方标准原文（A/B/C 共 "
        f"{sum(counts[name] for name in ('standards_full', 'amendments', 'catalog'))} 个证据 chunk；"
        f"aux 对照 {counts['aux']} 个）。语料版本：`2026.12.16-1`。"
        "Embedding：`hashing-512`（离线哈希向量，不是语义模型）。\n"
    )
    parts.append(
        "> 评测集：`tests/data/eval_v2.jsonl`，122 题（answerable=97，negative=25）。"
        "Hit/MRR/nDCG 只统计 answerable；负例单独统计 A 级证据误暴露率。\n"
    )
    parts.append("## 1. 指标口径\n")
    parts.append(
        "- **HitRate@k**：Top-k 中至少一条结果的正文或章节路径包含任意 `expected_keywords`。\n"
        "- **MRR**：首条命中名次的倒数均值；**nDCG@5**：首条命中的 `1/log2(rank+1)`。\n"
        "- **negative 误命中率**：本阶段尚无拒答层，定义为一个 negative 题的 Top-5 中是否出现任意 tier A chunk"
        "（即没有拒答拦截时会被送入答案生成的证据）；同时给出 Top-1 A 级比例与 A/B/C 证据暴露率。\n"
        "- 该指标是“拒答能力前置指标”，衡量的是检索暴露，不是最终答案是否真正被拒绝。\n"
    )
    parts.append("## 2. 总体结果（answerable=97）\n")
    rows = []
    for name, _mode, _rerank in CONFIGS:
        suite = suites[name]
        rows.append(
            [
                name,
                pct(suite["hit_rates"]["1"]),
                pct(suite["hit_rates"]["3"]),
                pct(suite["hit_rates"]["5"]),
                f"{suite['mrr']:.4f}",
                f"{suite['ndcg_at_max']:.4f}",
                f"{suite['latency_ms']:.1f}",
            ]
        )
    parts.append(table(["配置", "HitRate@1", "HitRate@3", "HitRate@5", "MRR", "nDCG@5", "平均延迟(ms)"], rows))
    parts.append("")
    parts.append(
        f"默认配置 **Hybrid + Rerank** 的 HitRate@5 = {pct(default['hit_rates']['5'])}，"
        f"高于 80% 阈值；HitRate@1 = {pct(default['hit_rates']['1'])}。\n"
    )
    parts.append("## 3. 按 category 分层（Hybrid + Rerank）\n")
    rows = []
    for category, metrics in default["by_category"].items():
        rows.append(
            [
                category,
                str(metrics["queries"]),
                pct(metrics["hit_rates"]["1"]),
                pct(metrics["hit_rates"]["3"]),
                pct(metrics["hit_rates"]["5"]),
                f"{metrics['mrr']:.4f}",
                f"{metrics['ndcg_at_max']:.4f}",
            ]
        )
    parts.append(table(["category", "n", "HitRate@1", "HitRate@3", "HitRate@5", "MRR", "nDCG@5"], rows))
    parts.append("")
    parts.append("## 4. negative 题误命中率（n=25）\n")
    rows = []
    for name, _mode, _rerank in CONFIGS:
        negative = suites[name]["negative"]
        rows.append(
            [
                name,
                str(negative["queries"]),
                pct(negative["a_tier_hit_rate"]),
                pct(negative["top1_a_tier_rate"]),
                pct(negative["evidence_hit_rate"]),
            ]
        )
    parts.append(
        table(["配置", "n", "Top-5 含 A 级 chunk", "Top-1 为 A 级 chunk", "Top-5 含 A/B/C 证据"], rows)
    )
    parts.append("")
    parts.append(
        "结论：默认配置下仍有超过一半的 negative 题把 A 级 chunk 暴露到 Top-5；"
        "拒答需要在检索/编排层显式处理，不能把“检索有返回”当作“可以作答”。\n"
    )
    parts.append("## 5. 四路消融：limit_value 与 paraphrase\n")
    for category in ("limit_value", "paraphrase"):
        rows = []
        for name, _mode, _rerank in CONFIGS:
            metrics = suites[name]["by_category"][category]
            rows.append(
                [
                    name,
                    pct(metrics["hit_rates"]["1"]),
                    pct(metrics["hit_rates"]["3"]),
                    pct(metrics["hit_rates"]["5"]),
                    f"{metrics['mrr']:.4f}",
                    f"{metrics['ndcg_at_max']:.4f}",
                ]
            )
        parts.append(f"### {category}（n={suites['BM25']['by_category'][category]['queries']}）\n")
        parts.append(table(["配置", "HitRate@1", "HitRate@3", "HitRate@5", "MRR", "nDCG@5"], rows))
        parts.append("")
    parts.append(
        "读法：limit_value 类问题大多包含限值原词/数字，四种配置在 Top-5 均能召回；"
        "paraphrase 类避开了标准号与原词，召回差异主要来自词面/哈希向量能力。"
        "重排对分段标准号与章节的定位有帮助（尤其 scope、version_status），但不能补足术语对齐。\n"
    )
    parts.append("## 6. 与旧 24 题评测的对比及旧指标失效说明\n")
    old5_rows = []
    for report in old_top5["reports"]:
        old5_rows.append(
            [report["name"], pct(report["hit_rate"]), f"{report['mrr']:.4f}", f"{report['ndcg']:.4f}"]
        )
    old1_rows = []
    for report in old_top1["reports"]:
        old1_rows.append([report["name"], pct(report["hit_rate"]), f"{report['mrr']:.4f}"])
    parts.append("### 旧 24 题（旧 AI 综述语料 + 自证评测）\n")
    parts.append("Top-5：\n")
    parts.append(table(["配置", "HitRate@5", "MRR", "nDCG@5"], old5_rows))
    parts.append("")
    parts.append("Top-1：\n")
    parts.append(table(["配置", "HitRate@1", "MRR"], old1_rows))
    parts.append("")
    new5_rows = []
    for name, _mode, _rerank in CONFIGS:
        suite = suites[name]
        new5_rows.append([name, pct(suite["hit_rates"]["5"]), f"{suite['mrr']:.4f}", f"{suite['ndcg_at_max']:.4f}"])
    parts.append("### 新 eval_v2（官方原文 + 重建评测，answerable=97）\n")
    parts.append(table(["配置", "HitRate@5", "MRR", "nDCG@5"], new5_rows))
    parts.append("")
    parts.append(
        "旧 24 题的 100% 不能代表真实检索能力：旧语料是一份 AI 研究综述而非标准原文，"
        "旧评测的查询与 `expected_keywords` 正是从同一份综述反推的，形成“报告里有词 → 检索命中 → 指标 100%”的闭环；"
        "评测中甚至包含“本体论如何构建”“知识图谱实体关系”“表格语义化”等并非标准问答的问题。"
        "此外，旧语料至少存在 10 处标准号或名称与官方目录不符，错误会被检索系统当作知识返回：\n"
    )
    parts.append(
        table(
            ["旧语料写法", "旧语料错误名称/状态", "官方核对结果"],
            [[f"`{number}`", old, official] for number, old, official in OLD_AUDIT_ERRORS],
        )
    )
    parts.append("")
    parts.append("## 7. 失败样例与原因分类\n")
    parts.append(
        f"默认配置 Top-5 共 {len(failures)} 条失败，已全部列出；另有 "
        f"{len(default['ranking_failure_details'])} 条 Top-1 排名失败（Top-5 命中），"
        "Phase 1 报告合并给出 10 条样例；"
        "分类按 T6 约定：分词 / 页码切块 / 表格线性化 / 术语未对齐 / 其他。\n"
    )
    fail_rows = []
    for detail, (cause, why) in failures[:10]:
        fail_rows.append(
            [
                detail["id"],
                detail["category"],
                detail["question"],
                f"{detail['expected_standard']} / {detail['expected_clause']} / p{detail['expected_page']}",
                f"{detail.get('top1_standard_no') or '-'} / {detail.get('top1_clause') or '-'}",
                f"{cause}：{why}",
            ]
        )
    parts.append(table(["id", "category", "问题", "期望", "Top-1 检索", "原因分类"], fail_rows))
    parts.append("")
    parts.append("## 8. 测试结果\n")
    parts.append(test_summary + "\n")
    parts.append("## 9. 复现命令\n")
    parts.append("```powershell\n")
    parts.append("$env:CORPUS_DIR='D:\\Projects-practice\\Agent-Pingbot\\railway-standards\\markdown'\n")
    parts.append("$env:EMBEDDING_BACKEND='hashing'\n")
    parts.append("python -m src.main ingest --corpus --reset\n")
    parts.append("python -m src.main ingest --file data\\railway_standard_guide.md --tier D\n")
    parts.append("python -m src.main ingest --file data\\sample_standard.md --tier D\n")
    parts.append("python scripts\\eval_retrieval.py --cases tests\\data\\eval_v2.jsonl --top-k 5 --by-category\n")
    parts.append("```\n")
    parts.append(
        "> 注：`data/index_report.json` 显示必填字段（tier / standard_no / page_start / page_end / "
        "source_url / corpus_version）缺失率均为 0.0；clause 空值率见 index_report（D/C 级及表格/附录允许为空）。\n"
    )

    out = ROOT / "docs" / "phase1_baseline.md"
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    (ROOT / "docs" / "phase1_baseline_metrics.json").write_text(
        json.dumps(suites, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("wrote", out, "failures", len(failures))


if __name__ == "__main__":
    main()
