# Rail-CRAG

面向中文铁路标准证据的可溯源检索与受控问答。

系统使用条款、表格、封面和版本元数据辅助检索，并只把有来源的标准证据交给回答层。数值、单位、比较方向或引用结构无法验证时，系统返回受控拒答，不将猜测包装成确定结论。

## 能力

- **混合检索**：BM25、向量召回、RRF 融合与启发式重排。
- **结构化证据**：条款定位、表格语义查询、标准名称/版本元数据、OCR 校正。
- **受控回答**：先评估检索支持度，再生成五段式回答；引用校验失败时重试一次，仍失败则固定拒答。
- **可追溯来源**：回答中的 `[n]` 与返回的 `sources` 使用同一证据编号和顺序。
- **离线可用**：不配置模型即可使用确定性 hashing 向量、启发式重排和抽取式回答。

## 目录

```text
app/                 有来源编号的问答 API
src/components/      回答策略、引用校验、生成器、评估器等
src/graph/           检索评估与受控拒答流程
src/ingestion/       标准 Markdown 解析、切分、OCR 校正与入库
src/rag/             检索、嵌入、重排与版本化存储
data/                运行所需的条款树、表格、标准元数据和规则
scripts/run_answers.py  问答 API 复用的回答链
ui.py                Streamlit 界面，只调用后端 API
```

## 快速开始

需要 Python 3.11。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

不配置模型时默认使用离线模型无关模式。外部标准全文不在仓库内；请自行准备有权使用的 Markdown 语料，并把 `CORPUS_DIR` 指向它：

```powershell
$env:CORPUS_DIR = "D:\path\to\railway-standards\markdown"
$env:EMBEDDING_BACKEND = "hashing"
python -m src.main ingest --corpus --reset
```

启动 API：

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- `POST /ask`：官方证据问答、引用与拒答。
- `GET /health`：索引与模型配置状态。
- `GET /standards/{standard_no}`：标准元数据。

另有 `src.server:app` 供 Docker Compose 和 Streamlit 演示使用：

```powershell
docker compose up --build
```

默认仅绑定本机回环地址；后台只读查询公开用于演示，在线写入 `/ingest` 默认关闭。启用时必须设置随机管理 token，并在可信环境中使用；它不是多用户身份系统。

## 配置与数据

常用环境变量见 `.env.example`。真实凭据只放本地 `.env`，该文件不会被版本控制跟踪，也不应写入镜像。

- 仓库只带结构化元数据，不带外部标准全文、PDF、模型权重或运行时索引。
- `CHROMA_PERSIST_DIR` 默认为 `./data/chroma`。
- 存储格式与旧索引不兼容时请用 `--reset` 重建，系统不会自动删除未知目录。

## 已知边界

- 本项目面向研究、演示和辅助检索，不能替代人工查阅标准原文、工程合规审查或安全决策。
- 引用检查保证结构、来源和局部数值关系，不构成完整的语义证明；回答仍需专业复核。
- 默认离线配置适合确定性验证。真实模型的质量取决于模型、提示词、证据覆盖和配置。
- 当前未提供多租户权限、集群限流或长期运维证明；用于生产前需要独立的安全、恢复和容量评估。
