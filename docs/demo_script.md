# 五分钟演示

## 演示前

准备 Python 3.11、依赖和有权使用的铁路标准 Markdown 语料。语料不随仓库提供，先在 PowerShell 配置语料目录并构建离线索引：

```powershell
pip install -r requirements-dev.txt
Copy-Item .env.example .env
$env:CORPUS_DIR = "D:\path\to\railway-standards\markdown"
$env:EMBEDDING_BACKEND = "hashing"
python -m src.main ingest --corpus --reset
python -m src.main stats
```

`.env` 中可选 LLM / embedding 密钥留空即可运行离线检索；回答生成能力会按当前配置降级。不要用 D 级综述材料替代标准原文作为演示证据。

## 0:00–1:00：介绍目标

说明项目解决的问题：标准号、条款和数值依赖精确检索；工程人员的口语提问又需要语义召回。系统把 BM25 与向量检索通过 RRF 合并，并保留标准编号、条款和页码等证据 metadata。

## 1:00–2:30：展示带证据的回答

一个终端启动 API：

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

另一个 PowerShell 终端提问：

```powershell
$body = @{ question = "GB/T 5599-2019 中的脱轨系数如何评价？" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post `
  -ContentType "application/json" -Body $body
```

查看回答、`refused` 状态、引用中的标准编号/条款/页码，以及 `GET http://127.0.0.1:8000/health` 的索引状态。具体回答取决于语料、模型和配置，不预设回答内容。

## 2:30–3:30：观察检索评测

```powershell
python scripts/eval_retrieval.py --cases tests\data\eval_v2.jsonl --top-k 5 --by-category
```

说明这是一套冻结的 130 题评测：105 道可答题用于 strict 检索指标，25 道负例用于拒答/红队测试。展示指标时以[项目总结](PROJECT_SUMMARY.md)和[公开的门禁结果](ci_gate.json)为准；不要把检索命中率解释成答案正确率。

## 3:30–4:30：解释质量门禁

```powershell
python -m pytest -q
python scripts/ci_gate.py
```

测试覆盖检索、条款与表格结构、OCR 规则、引用校验和 API 路径；离线门禁还检查检索指标、确定性、延迟和反例。CI 工作流在仓库没有预构建索引时只运行 pytest。

## 4:30–5:00：说明边界

- 原始标准文本、PDF、模型权重和向量索引不随仓库分发。
- OCR 解析与模型回答仍需对照官方标准原文核验。
- 系统用于研究和辅助检索，不替代工程合规审查或安全决策。

继续了解：根目录 [README](../README.md)、[检索与评测](retrieval.md)、[文档导航](README.md)。
