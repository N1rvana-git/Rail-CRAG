<div align="center">

# Rail-CRAG

### 面向铁路标准的可溯源检索与受控问答

以标准原文为证据，融合混合检索、条款/表格结构化、证据评估与严格的引用校验。

Python 3.11 · FastAPI · LangGraph · ChromaDB · Streamlit · Docker

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C?style=flat-square)](https://www.langchain.com/langgraph)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.4-FF6B6B?style=flat-square)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.53-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

[项目简介](#项目简介) · [核心特性](#核心特性) · [系统架构](#系统架构) · [快速开始](#快速开始) · [API](#api) · [配置](#配置) · [限制](#已知限制)

</div>

---

## 项目简介

**Rail-CRAG** 是一个面向中文铁路标准文档的可溯源问答与辅助检索项目。铁路标准中的限值、适用范围和版本状态通常对**数值方向、单位、条款位置和原文措辞**非常敏感，普通语义检索的回答很容易丢失限定条件。

项目把检索增强拆成三个互相约束的环节：

1. **先找对证据**：BM25、向量召回、RRF 融合和领域重排协同工作，同时利用条款、表格、封面元数据与受控查询扩展；
2. **再判断证据是否足够**：检索评估只允许有支持证据的问题进入生成，其余情况进入受控拒答；
3. **最后验证回答是否守住原文**：引用检查核对标准号、条款、表号、页码、比较方向、单位换算和同一证据块内的局部数值关系。任何一条不满足，回答都不会以正常答案交付。

> 这不是一个“让大模型自由作答”的演示。它优先保证**答案有来源、数值不变形、证据不足会拒答**。

## 核心特性

| 能力 | 实现 |
| --- | --- |
| **混合检索** | BM25 精确匹配 + 向量召回 + RRF 融合 + 启发式重排 |
| **铁路领域结构化** | 标准号规范化、条款定位、表格语义查询、封面/版本元数据、术语与别名扩展 |
| **可靠语料入库** | 条款与表格感知切分、页级 OCR 校正、公式/单位规范化、来源级原子替换 |
| **检索支持评估** | 根据证据评分区分 `correct / ambiguous / incorrect`；仅 `correct` 进入回答 |
| **可信回答契约** | 固定五段式输出：结论、依据、适用条件、版本状态、未覆盖 |
| **引用与数值校验** | 核对引用元数据、局部数值/单位/比较方向、科学计数法与等价单位换算 |
| **受控拒答** | 证据不足、校验失败或重试仍不通过时，返回代码生成的固定拒答，而不是猜测 |
| **可追溯来源** | `/ask` 与 `/chat` 返回的 citations/sources 与答案 `[n]` 一一对应 |
| **离线优先** | 默认 hashing 向量与抽取式回答，无需 API key；外部付费模型默认禁用 |

## 系统架构

```mermaid
flowchart TD
    U["用户 / Streamlit / API 客户端"] --> API["FastAPI"]
    API --> R["混合检索：BM25 + 向量 + RRF + 重排"]
    R --> E{"检索支持评估"}
    E -->|correct| G["官方编号证据 + 回答生成"]
    E -->|ambiguous / incorrect| F["受控拒答"]
    G --> V{"引用与数值门禁"}
    V -->|通过| A["带来源的回答 [n]"]
    V -->|失败一次后仍不通过| F
    A --> S["标准号 / 条款 / 表号 / 页码"]
```

### 两个入口

| 入口 | 用途 | 说明 |
| --- | --- | --- |
| `app.main:app` | 轻量问答 API | `/ask` 直接执行“检索 → 编号证据 → 生成/校验 → 拒答/回答” |
| `src.server:app` + `ui.py` | 完整服务与演示界面 | `/chat` 经过检索评估与受控拒答；UI 只通过后端 API 获取答案 |

两者复用同一回答策略与引用门禁，不各自维护一套回答规则。

## 快速开始

### 环境要求

- Python **3.11**
- 可选：Docker Desktop（容器部署）
- 提问不需要 API key；如需接入自有兼容模型，请显式配置并开启外部 AI 开关

### 1. 安装

```powershell
git clone https://github.com/N1rvana-git/Rail-CRAG.git
cd Rail-CRAG

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

依赖版本已经精确固定；默认离线模式使用确定性 hashing 向量与启发式重排。

### 2. 准备标准语料

仓库只包含运行时结构化元数据，不包含完整标准正文或运行时索引。请自行准备有权使用的 Markdown 语料，并将 `CORPUS_DIR` 指向它：

```powershell
$env:CORPUS_DIR = "D:\path\to\railway-standards\markdown"
python -m src.main ingest --corpus --reset
```

> 详细 OCR、PDF 解析与语料规范见仓库内的代码注释与配置示例。没有语料时仍可启动服务；检索不到证据时会返回拒答。

### 3. 启动

**方式 A：本地问答 API**

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000/docs> 查看 OpenAPI 文档。

**方式 B：完整服务 + UI（Docker Compose）**

```powershell
docker compose up --build
```

- API：<http://127.0.0.1:8000/healthz>
- UI：<http://127.0.0.1:8501>
- 前端只调用后端 `/chat`，不挂载或直接读取 Chroma 数据目录
- `POST /ingest` 默认关闭；它是需要独立管理 token 的可选维护入口

## API

### 问答 API（`app.main:app`）

| 方法 | 端点 | 说明 |
| --- | --- | --- |
| `POST` | `/ask` | 返回答案、是否拒答、带编号的来源以及版本状态 |
| `GET` | `/health` | 索引、模型与就绪状态 |
| `GET` | `/standards/{standard_no}` | 查询结构化标准元数据 |

### 服务 API（`src.server:app`）

| 方法 | 端点 | 说明 |
| --- | --- | --- |
| `POST` | `/chat` | 返回回答、检索支持标签、有序 sources、引用校验与延迟 |
| `POST` | `/retrieve` | 返回检索结果与各阶段延迟 |
| `GET` | `/healthz` | 索引、模型和 dense 就绪状态 |
| `POST` | `/ingest` | 在线写入；默认关闭，需显式启用并配置随机管理 token |

示例：

```powershell
$body = @{ question = "高速铁路设计规范中的最小曲线半径是多少？" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType 'application/json' -Body $body
```

返回中的 `sources[i].index` 对应答案里的 `[index]`，便于将结论逐条回溯到标准、条款、表号与页码。

## 配置

复制 `.env.example` 为 `.env` 后按需修改。核心变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `EMBEDDING_BACKEND` | `auto` | `auto` / `hashing` / `openai` / `bge` |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` / `bm25` / `vector` |
| `RAG_RERANK` | `1` | 是否启用重排 |
| `RETRIEVER_K` | `5` | 提供给回答层的证据数量 |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | 索引目录或绑定挂载 |
| `CORPUS_DIR` | 空 | 外部标准 Markdown 目录 |
| `ALLOW_EXTERNAL_AI` | `0` | 外部付费 AI 的总开关，默认禁用 |

### 关于外部模型

系统默认**不创建** OpenAI、DeepSeek、Tavily 或其他远程计费客户端，即使 `.env` 中存在 API key 也是如此。需要启用时，必须在可信运行环境中显式设置 `ALLOW_EXTERNAL_AI=1` 并提供对应凭据；模型输出仍必须经过同一套引用与数值门禁。

> 默认离线配置与外部 LLM 配置应分别评估。引用门禁能验证来源与数值关系，但不能代替对所答问题语义的人工复核。

## 项目结构

```text
.
├── app/                    问答 API：/ask、/health、/standards/...
├── src/
│   ├── components/         回答策略、引用校验、生成、评估、改写等
│   ├── graph/              LangGraph 检索评估与受控拒答流程
│   ├── ingestion/          标准 Markdown 解析、OCR 校正、切分入库
│   ├── rag/                嵌入、混合检索、重排、版本化 Chroma 存储
│   └── utils/              日志等基础设施
├── data/                   条款树、表格、标准元数据、OCR 与规范化规则
├── scripts/run_answers.py  API 复用的回答链
├── ui.py                   Streamlit 界面（只读 API 客户端）
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 设计说明

- **证据优先**：回答只使用带标准来源的编号证据；没有检索支持就拒答。
- **门禁只看可验证事实**：标准的数值、单位、比较方向、引用条款/页码均为硬约束；不满足即重试或拒答。
- **版本化索引**：Chroma 中按来源维护活跃版本，整批替换可原子切换；`--corpus --reset` 可重建当前索引格式。
- **外部能力最小化**：默认离线；外部 AI 需显式授权，在线写入需独立 token。
- **模型无关**：可接 OpenAI 兼容模型，也可完全离线运行抽取式回答。

## 已知限制

- 本仓库**不包含**完整标准语料、PDF、模型权重或运行时 Chroma 索引，需要用户自行按授权准备。
- 本项目的输出用于研究、演示和辅助检索，**不能替代原标准查阅、工程合规或安全决策**。
- 引用门禁验证结构与局部数值关系，不代表完整的语义蕴含或问题对象判断。
- 默认离线配置偏向确定性与可复现；真实模型的表现受模型、提示词、检索证据和配置影响。
- 查询服务默认面向本机演示；对外部署时应增加 TLS、身份认证、网关限流与备份策略。
- 当前未提供多租户 RBAC、分布式或集群事务；用于生产前需独立的安全与运维评估。

## License

本项目采用 [MIT License](LICENSE) 开源。

## 参考

- [FastAPI](https://fastapi.tiangolo.com/) · [LangGraph](https://www.langchain.com/langgraph) · [ChromaDB](https://www.trychroma.com/) · [Streamlit](https://streamlit.io/)
- [Rail-CRAG 仓库](https://github.com/N1rvana-git/Rail-CRAG)

如果这个项目对你有帮助，欢迎 Star、提 Issue 或分享改进建议。
