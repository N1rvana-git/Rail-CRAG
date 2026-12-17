# Rail-CRAG 项目总结（一页）

> 更新时间：2026-12-17。本文保留当前项目组成、评测摘要和已知限制；内部阶段报告与原始实验产物不随公开版本分发。

## 1. 项目目标

面向铁路国家标准的中文检索增强问答：在只读官方 OCR 语料上建立可溯源索引，支持条款/表格/版本状态问答，回答必须给出标准号、条款、页码等证据，证据不足时拒答；并用冻结评测集、红队与离线 CI 门禁保证结果可复现。

## 2. 架构分层：语料 → 结构 → 检索 → 回答 → 评测

| 层 | 关键实现 |
| --- | --- |
| 语料 | 官方 Markdown 为只读源；A/B/C 级为证据/目录，D 级辅助材料不进入默认证据；当前索引总块数 2338（证据块 2274、`clause_index` 34、aux 30）。 |
| 结构 | 页码锚点、8 份条款树、表格语义层（17 个分片/12 张唯一表）、封面元数据、术语/别名；`chunk_type=clause_index` 的附录条款索引只用于条款号→页码路由，默认检索与证据计数排除。 |
| 检索 | 两套可复现 profile：hashing-512 与本地 BGE-small；BM25 + 向量 + RRF 混合检索、启发式重排、受控查询扩展；支持 strict 命中规则与表格条件检索。 |
| 回答 | CRAG 图：检索 → 证据排序 → DeepSeek 生成/离线抽取式生成 → 固定五段回答契约与引用校验 → 失败重试/拒答；FastAPI 提供 `/ask`、`/health`、`/standards/{standard_no}`。 |
| 评测 | 冻结 `eval_v2.jsonl`（130 题：105 可答、25 负例）与 `redteam_v1.jsonl`（36 题，28 可答）；离线 CI 门禁、红队门禁、引用对抗检查、确定性/哈希/延迟检查；RAGAS 式四指标为自实现 LLM judge。 |

OCR 校正层：`data/ocr_corrections.json` 共 38 条页级规则，`data/text_normalization.json` 的 `guarded_global_rules` 共 5 条全局守卫；另有 `data/ocr_whitelist.json` 19 条已核实无需修改条目（标记 22 个候选）。

## 3. 两套 profile 的关键数字

| profile | embedding | 重排 | HitRate@5 | MRR | nDCG@5 | 红队可答命中 | 红队表题 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| hashing | hashing-512 | heuristic | 96.19% | 0.8675 | 0.8908 | 28/28 | 9/9 |
| bge | `BAAI/bge-small-zh-v1.5` | heuristic | 99.05% | 0.8960 | 0.9201 | 28/28 | 9/9 |

- 指标来源：本仓库 README 的当前检索结果与公开的 `docs/ci_gate.json`。
- 评测口径：`eval_v2` 105 道可答题，strict 命中规则；hashing 检索 P95 为 130.5 ms（`docs/ci_gate.json`，阈值 300 ms）。
- 回答层（Phase 5 报告）：可答题 103 道作答、2 道拒答；作答引用校验 103/103；负例拒答 25/25；自实现 RAGAS 式 faithfulness 0.9419。
- 离线门禁：`all_passed=true`、`failed_checks=[]`；pytest 394 passed（2506 subtests）；hashing 两次运行 HitRate/MRR 完全一致；`eval_v2.jsonl` SHA256 检查通过。

## 4. 复现命令

```powershell
$env:CORPUS_DIR = "D:\path\to\railway-standards\markdown"
$env:RERANKER = "heuristic"; $env:QUERY_EXPANSION = "1"; $env:CONTEXTUAL_CHUNK = "0"

# hashing profile
$env:EMBEDDING_BACKEND = "hashing"; $env:EMBEDDING_MODEL = ""
$env:CHROMA_PERSIST_DIR = "./data/chroma"
python -m src.main ingest --corpus --reset
python -m src.main ingest --file data\railway_standard_guide.md --tier D
python -m src.main ingest --file data\sample_standard.md --tier D
python scripts/eval_retrieval.py --cases tests\data\eval_v2.jsonl --top-k 5 --by-category
python scripts/redteam_gate.py --output docs\phase10_redteam_hashing.json
python scripts/ci_gate.py

# bge profile：替换以下两行环境变量，并将 redteam 输出改为 *_bge.json 后重复上述 ingest、eval 与 redteam 命令
$env:EMBEDDING_BACKEND = "bge"; $env:EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
$env:CHROMA_PERSIST_DIR = "./data/chroma_bge"

# OCR 审计与测试
python scripts/scan_ocr_suspects.py
python scripts/build_phase9_rule_hits.py
python -m pytest -q
```

## 5. 已知限制

1. **E-V2-070**：OCR 修复后仍未命中，原因待查；未改评测集。
2. **OCR 校正已收口**：38 条页级规则、5 条全局守卫、19 条白名单，待核实 0。
3. **RAGAS 为自实现**：四指标使用自实现 LLM judge 按 RAGAS 指标定义计算，**不是 ragas 库**；历史测得 faithfulness 0.9419，具体数值会随模型、提示词和语料变化。
4. **bge-reranker CPU 延迟**：可选 `RERANKER=bge` 的 CPU P95 历史测量约 9 s，超过默认延迟约束，因此只保留开关、不作为默认。

## 6. 主要产物

- 可公开核验的资产：`data/ocr_corrections.json`、`data/ocr_whitelist.json`、`docs/ocr_suspects.md`、`docs/ci_gate.json`。
