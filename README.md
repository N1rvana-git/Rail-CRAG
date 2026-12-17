<div align="center">

# Rail-CRAG

### 面向铁路标准的可溯源问答与质量校验

**以标准原文为证据，融合混合检索、条款/表格结构化、OCR 校正和拒答校验。**

中文铁路标准 · Corrective RAG · FastAPI · LangGraph · ChromaDB

[![CI](https://github.com/N1rvana-git/Rail-CRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/N1rvana-git/Rail-CRAG/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-394%20passed-2E8B57?logo=pytest&logoColor=white)

[功能](#功能) · [架构](#工作流程) · [快速开始](#快速开始) · [评测](#评测) · [API](#api) · [限制](#已知限制)

</div>

---

## 项目简介

Rail-CRAG 是一个面向铁路标准文档的中文 RAG 项目。它针对标准号、条款号、表格参数和版本状态等工程查询，提供可追溯的证据检索、引用校验与证据不足时的拒答。

项目以官方标准全文和国家铁路局公开文件作为证据来源。标准 Markdown 语料通过 `CORPUS_DIR` 从外部目录读取，原始语料、PDF、模型权重和运行时向量索引不随本仓库分发。每条证据保留标准编号、条款和页码等元数据；旧综述仅作为隔离的辅助材料，不作为默认证据来源。

## 功能

| 能力 | 实现 |
| --- | --- |
| 混合检索 | BM25 精确匹配 + 向量召回 + Reciprocal Rank Fusion |
| 结构化证据 | 条款树、表格查询、封面字段、术语/别名和版本状态 |
| OCR 质量控制 | 页级校正规则、全局守卫、白名单和候选扫描 |
| 可信回答 | CRAG 评估、答案引用校验、固定回答契约；证据不足时拒答 |
| 可复现评测 | 冻结检索评测集、红队用例、离线 CI 门禁和阶段报告 |
| 灵活运行 | 无密钥离线 hashing 配置；可选本地 BGE embedding 或兼容 LLM API |

## 工作流程

```mermaid
flowchart LR
    Q[问题] --> R[BM25 + 向量检索]
    R --> F[RRF 融合与重排]
    F --> E{证据评估}
    E -->|充分| G[生成答案]
    E -->|不足/冲突| C[纠错、补充检索或拒答]
    C --> G
    G --> V[引用与数值校验]
    V --> A[答案 + 标准/条款/页码]
```

```text
app/                 FastAPI 服务入口
src/
  components/        评估、改写、生成、引用校验
  graph/             LangGraph CRAG 流程
  ingestion/         标准语料解析、切分、OCR 校正与入库
  rag/               检索、结构化查询、embedding、评测
data/                标准元数据、条款树、表格、术语和 OCR 规则
tests/data/          冻结检索评测集与红队用例
scripts/             语料构建、评测、审计和 CI 门禁
docs/                使用指南、阶段报告和评测证据（见文档导航）
```

## 快速开始

需要 Python 3.11。先安装依赖并创建本地配置：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

默认配置使用离线 hashing，不需要 API 密钥。`data/` 中的结构化元数据不等于完整标准语料；请先取得有权使用的官方 Markdown 语料，并将 `CORPUS_DIR` 指向其目录：

```powershell
$env:CORPUS_DIR = "D:\path\to\railway-standards\markdown"
$env:EMBEDDING_BACKEND = "hashing"
python -m src.main ingest --corpus --reset
```

提问（CLI）：

```powershell
python -m src.main chat --query "GB/T 5599-2019 中的脱轨系数如何评价？"
```

启动 HTTP API：

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- `POST /ask`：检索证据并生成带引用的回答。
- `GET /health`：查看索引和模型就绪状态。
- `GET /standards/{standard_no}`：查询标准元数据。
- API 文档：<http://127.0.0.1:8000/docs>

`.env` 已被 Git 忽略。请勿提交密钥、个人配置、未经授权的标准全文或模型权重。

## 评测

冻结评测集 `tests/data/eval_v2.jsonl` 共 130 题（105 道可答题、25 道负例）。以下结果来自 Phase 10；检索指标按 105 道可答题、strict 命中口径计算：

| 配置 | HitRate@5 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: |
| hashing + heuristic | 96.19% | 0.8675 | 0.8908 |
| BGE-small + heuristic | 99.05% | 0.8960 | 0.9201 |

离线门禁记录 394 项测试通过，红队检索 28/28，表格题 9/9；详情、复现条件和指标定义见[项目总结](docs/PROJECT_SUMMARY.md)和[离线门禁结果](docs/ci_gate.json)。这些是固定语料和评测集上的实验结果，不代表对所有标准或问题的准确率保证。

本地复跑：

```powershell
python -m pytest -q
python scripts/eval_retrieval.py --cases tests\data\eval_v2.jsonl --top-k 5 --by-category
```

完整离线门禁需要先准备语料并构建索引：

```powershell
python scripts/ci_gate.py
```

## 文档

- [文档导航](docs/README.md)
- [项目总结与复现命令](docs/PROJECT_SUMMARY.md)
- [检索设计与排障](docs/retrieval.md)
- [PDF 接入](docs/pdf_ingestion.md)
- [五分钟演示脚本](docs/demo_script.md)
- [OCR 核验状态](docs/ocr_suspects.md)

## 已知限制

- 完整标准语料、PDF、模型和 Chroma 索引不包含在仓库中；须自行取得并配置语料。
- 公开全文不覆盖所有铁路行业标准；标准版本、局部修订和适用条件仍需结合官方来源核验。
- OCR 结果及表格解析仍可能有误，不能替代人工查阅标准原文。
- 无模型离线模式使用 hashing embedding；语义召回能力有限。BGE 和 LLM 运行效果受模型、硬件与配置影响。
- 项目适用于研究、演示和辅助检索，不是工程合规审查或安全决策的替代品。

## 贡献

欢迎提交问题和改进建议。改动后请至少运行：

```powershell
python -m pytest -q
```

新增或调整标准证据时，请保留来源、版本、条款和页码等可核验信息；不要以模型生成的摘要替代标准原文。
