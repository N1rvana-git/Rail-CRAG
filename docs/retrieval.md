# 检索与评测

本文介绍 Rail-CRAG 当前的检索流程、配置入口和评测口径。主要实现位于 `src/rag/`，CLI 位于 `src/main.py`，评测脚本位于 `scripts/eval_retrieval.py`。

## 检索流程

```text
官方 Markdown 语料
  -> 按文档结构解析，保留标准编号、条款、页码和版本 metadata
  -> BM25 精确检索 + embedding 向量检索
  -> Reciprocal Rank Fusion 合并候选
  -> 标准号/标题识别、受控查询扩展和重排
  -> 条款树与表格查询补充结构化证据
  -> CRAG 评估、答案引用校验或拒答
```

标准编号、条款号、单位和数值查询需要精确命中，BM25 为这些内容提供词法召回；向量检索覆盖不同表述和口语化提问。RRF 按名次合并两路候选，避免直接相加不同量纲的分数。重排会结合融合名次、查询覆盖、章节路径和标准编号等信息。

检索不等同于标准合规判定。回答应结合引用的标准版本、条款和上下文核验；证据缺失或引用校验未通过时，系统可能拒答。

## 索引与配置

标准全文通过 `CORPUS_DIR` 从外部目录读取，入库前需确认来源、使用权限和版本。离线默认 profile 不需要下载模型：

```powershell
$env:CORPUS_DIR = "D:\path\to\railway-standards\markdown"
$env:EMBEDDING_BACKEND = "hashing"
$env:CHROMA_PERSIST_DIR = ".\data\chroma"
python -m src.main ingest --corpus --reset
python -m src.main stats
```

常用配置在 `.env.example`：

- `EMBEDDING_BACKEND`：`auto`、`hashing`、`bge` 或 OpenAI 兼容 embedding。
- `RERANKER`：`heuristic` 或可选的 `bge` cross-encoder；后者 CPU 延迟较高。
- `QUERY_EXPANSION`：启用受控术语扩展。
- `CONTEXTUAL_CHUNK`：在 embedding 输入中加入父条款上下文，不改变原始条文。
- `CORPUS_VERSION`、`CHROMA_PERSIST_DIR`：语料版本和索引位置。

embedding 配置或维度变化时，应使用新的索引目录或执行带 `--reset` 的完整重建，避免在旧向量上混用不同后端。

## 当前评测结果

`tests/data/eval_v2.jsonl` 是冻结的 130 题评测集，其中 105 题可答、25 题为负例。检索指标按 105 道可答题计算，strict 命中规则要求证据属于预期标准，并满足对应条款或正文条件；负例另由红队门禁检查。

Phase 10 结果：

| 配置 | HitRate@5 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: |
| hashing-512 + heuristic | 96.19% | 0.8675 | 0.8908 |
| BGE-small + heuristic | 99.05% | 0.8960 | 0.9201 |

HitRate@k 表示前 k 条是否至少召回一条相关证据；MRR 衡量首条相关证据的排序位置；nDCG 衡量前 k 条的排序质量。以上结果仅对应固定评测集、配置和语料版本，不代表对所有铁路标准问题的准确率保证。

复跑检索评测：

```powershell
python scripts/eval_retrieval.py --cases tests\data\eval_v2.jsonl --top-k 5 --by-category
```

准备好语料和索引后，可运行完整离线门禁：

```powershell
python scripts/ci_gate.py
```

门禁还会检查确定性、延迟、条款索引泄漏和引用对抗用例。公开结果见[项目总结](PROJECT_SUMMARY.md)和[CI 门禁 JSON](ci_gate.json)。

## 排查

- **无法使用 `ingest --corpus`**：检查 `CORPUS_DIR` 是否指向包含 Markdown 文件的目录。
- **检索无结果**：确认语料已入库，检查 `python -m src.main stats` 中的 chunk 数和集合名。
- **embedding 维度/后端不匹配**：用当前配置重建索引；不要复用其他 embedding 后端生成的 Chroma 数据。
- **回答被拒绝**：检查检索到的证据、标准状态和引用校验输出；拒答意味着当前证据链未满足回答契约，不应简单通过关闭校验来规避。
- **API 健康检查**：启动服务后查看 `GET /health`；交互问答使用 `POST /ask`，API 文档位于 `/docs`。
