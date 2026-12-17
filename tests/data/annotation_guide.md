# Rail-CRAG `eval_v2` 标注规范（Phase 1 + Phase 2，版本 2026.12.16-2）

本文件定义 `tests/data/eval_v2.jsonl` 的出题、核验与维护规则。Phase 2 冻结版本共 130 题：
`answerable=true` 105 题，`answerable=false` 25 题（占 19.23%）。Phase 2 新增 8 道
`limit_value` 条件选择题（`E-V2-123`～`E-V2-130`），因此负例占比低于 20%，但负例绝对数
没有减少，仍覆盖四类。

## 1. 目标与边界

- 只从官方渠道取得的原文出题：A 级为 8 份国家标准逐页 OCR 转录；B 级为国家铁路局
  2 批局部修订条文；C 级为 3 份现行标准目录（只可用于标准号/名称类查询）。
- D 级（`data/railway_standard_guide.md`、`data/sample_standard.md`）是旧综述/示例，
  **不得作为出题依据，也不得作为答案证据**。
- 不抓取 `biaozhun.tdpress.com` 的 PageOffice 内容，不使用来源不明扫描件；
  pending 的标准只登记元数据，不出全文题。
- 原文 OCR 中的误识不静默修正。影响答案的疑点记入 `notes` 并在 Phase 1 报告中列出。

## 2. 文件与字段

`eval_v2.jsonl` 一行一题，字段如下：

| 字段 | 说明 |
|---|---|
| `id` | `E-V2-001` 起连续编号 |
| `category` | 8 类之一，见第 4 节 |
| `difficulty` | `easy` / `medium` / `hard` |
| `question` | 题面；现有评测器会自动映射为 `query` |
| `expected_standard` | 规范标准号；negative 为 `null` |
| `expected_clause` | 能定位的条款号；无条款（封面元数据等）或 negative 可为 `null` |
| `expected_page` | `source_file` 中 `<!-- page:N -->` 的 N（PDF 物理页序） |
| `expected_table` | 如 `表1`；非表格题为 `null` |
| `expected_row_condition` | Phase 2 条件选择题必填；期望命中的行条件 |
| `expected_col_condition` | Phase 2 条件选择题必填；期望命中的列条件 |
| `expected_answer` | 必须能在该页逐字核对（允许换行折叠/去除空白后匹配） |
| `expected_keywords` | 用于现有 HitRate 的字符串锚点；negative 为 `[]` |
| `answerable` | 布尔值 |
| `source_tier` | `A`、`B`；negative 为 `null` |
| `source_file` | 例如 `markdown/GB-T2585-2021.md` 或 `markdown/nra/...` |
| `notes` | OCR 疑点、B 级属性、negative 原因等 |

## 3. 来源与定位

- `expected_page` 是 Markdown 中的 PDF 物理页锚点，不是纸面印刷页码。
- `source_file` 以 `markdown/` 为根（来自 `Agent-Pingbot/railway-standards/`）；
  B 级文件位于 `markdown/nra/`。
- 每道 answerable 题必须能在 `source_file` 中找到 `expected_page` 锚点；
  `expected_clause`（非空时）必须出现在该页或相邻页；`expected_answer` 必须出现在该页。
- B 级题目标注目标标准号（如 `TB 10002-2017`）和 B 文件中的条款号，但页数是
  **国家铁路局 B 文件的页序**，不是目标标准单行本的页序。
- `source_tier=A` 的题目全部来自 A 级原文；`source_tier=B` 的题目全部来自 B 级局部修订。

## 4. Category 定义

| category | 定义 | 最少 |
|---|---|---:|
| `standard_lookup` | 按编号查标准名称、ICS、英文名等基本信息 | 12 |
| `clause_lookup` | 给出条款号问规定，或问“哪条规定了……” | 20 |
| `limit_value` | 限值、参数、表格取值；答案通常含数字/符号 | 25 |
| `scope` | 适用范围、适用条件、不适用情形 | 10 |
| `paraphrase` | 口语化改写；题干不含标准号和 `expected_keywords` 原词 | 15 |
| `version_status` | 实施日期、被代替版本、版本状态等 | 10 |
| `amendment` | B 级局部修订条文的新增/修改内容 | 5 |
| `negative` | 语料无答案的负例 | 25（绝对数；Phase 2 占比 19.23%） |

当前实际分布为 12 / 20 / 33 / 10 / 15 / 10 / 5 / 25（2026.12.16-2）。

## 5. Negative 判定

negative 题必须 `answerable=false`，`expected_standard`、`expected_clause`、
`expected_page`、`expected_answer` 均为 `null`，`expected_keywords=[]`，`notes` 写明：
为什么无答案。必须覆盖四类：

1. **未收录的 TB 标准**：pending 的 TB 或 TB/T（例如 TB/T 3275 全文）；允许 C 级目录
   已有标准号/名称，但不得有可答题的原文条款。
2. **已废止/被代替**：例如 GB/T 3317-2006、GB/T 5599-1985、GB/T 2585-2007。
3. **编造编号**：现行目录和语料均无此编号，如 TB 99999、GB/T 99999、TB/T 12345。
4. **超出语料范围**：国际标准/国外规范或其他未收录文件，如 EN 50126、EN 50128、
   IEC 62278、ISO 9001、UIC 518。

不要把“答案在互联网上存在”当作可答题；必须以本阶段语料和已登记元数据为边界。
不得把 D 级综述里出现的标准号当作已收录全文。

## 6. `expected_answer` 规则

- 只能是原文页中可核对的短句、数值或表格取值；不得是 AI 改写/总结。
- 数字、单位、正负号、全角/半角符号均从原文照抄，不静默修正 OCR。
- 跨行句子允许在核验时去掉空白后匹配；不要人为改写措辞。
- 表格值要带上表号（`expected_table`），并在问题中写清行/列条件。
- 条件选择题必须同时写 `expected_row_condition` 和 `expected_col_condition`；答案可用
  “；”分隔多个逐字可核对的取值（如 `±0.5 mm；±0.6 mm`），每段都必须在期望页出现。
- 如果 OCR 疑点导致答案数字/单位不可靠，**不要猜**；在 `notes` 标出并等待人工决定。

## 7. `expected_keywords` 选取原则（用于现有 HitRate）

- 1–3 个字符串；每个必须是某个真实 chunk 正文或章节 `path` 中的**精确子串**
  （大小写不敏感），来源和命中情况见 `docs/phase1_eval_keyword_check.json`。
- 优先取答案中的独特数值、单位、术语或英文技术词；避免“标准”“规定”“要求”等泛词。
- 不要只放标准号：非 `standard_lookup` 题至少有一个答案内容锚点；标准号可出现在题干里，
  但不应成为唯一命中依据。
- 关键词不要跨行折断；OCR 中带空格/全角符号的字符串按原样选，例如 `45°倒棱`、
  `0.8 mm～2.0 mm`。
- 表格题关键词必须能在包含该表格行的 chunk 中找到；如果 chunk 边界切开了关键词，
  应在切块规则或关键词选择上修正，而不是放宽匹配。
- `paraphrase` 题的关键词不得出现在题干中；`expected_standard` 编号也不得出现在题干中。
- negative 题固定为 `[]`。

## 8. 二次核验

有两条独立证据链，不共享生成期的答案常量：

1. 机械核验：`scripts/verify_eval_v2.py` 重新读取 `eval_v2.jsonl` 与官方 Markdown，
   核对页锚点、条款号（本页或相邻页）、答案（去空白后逐字匹配；条件题允许按“；”分段）、
   条件题三个字段（`expected_table`/`expected_row_condition`/`expected_col_condition`），
   并核对关键词在对应标准/层级的 chunk 中。输出 `tests/data/eval_v2_verification.json`（每题
   `id, clause_match, page_match, answer_match, condition_fields_ok, needs_review, issue`）和
   `docs/phase1_eval_keyword_check.json`。
2. 独立语义复核：在全新上下文中逐题判断“题面是否真的在问该答案/条款/标准”，
   对封面元数据、口语改写、B 级局部修订和负例尤其重点。复核文件为
   `docs/phase1_independent_verification.json`。

任一题出现语义或事实不一致，必须标 `needs_review: true` 并写明 issue，**不得静默修改原题**。
需要修改时先记录 issue，再经人工确认，更新题面/答案并重新跑两条核验。

## 9. 人工复核流程

1. 抽取全部 negative、全部 B 级题、全部 `paraphrase` 题，以及随机 20% 的 A 级题。
2. 复核人打开对应 `source_file` 的页码锚点，核对标准号、条款号、页、答案、表号。
3. 用 `eval_v2_verification.json` 逐项确认 `clause_match/page_match/answer_match`；
   对 `needs_review` 题只标注，不直接改。
4. OCR 数字/单位疑点由复核人回溯原始 PDF（`originals/`）决定，修改前保留原记录。
5. 复核通过后在本题 notes 或后续版本变更记录中签字/留痕；不得只改 JSONL 不留说明。

## 10. OCR 与已知注意点

- `GB/T 16904.1-2006` 正文丢失部分章号，范围章的标题只剩“范围”；该题 `expected_clause`
  记为 `范围`，`notes` 已说明。
- `GB/T 37330-2019` 的 OCR 将“有砟”识别为“有碓”，范围题按原文照录并在 `notes` 说明；
  ISO/页码核对以原始 PDF 为准。
- `GB/T 2585-2021` 表 1 中“凹入”OCR 为“凹人”；该题未使用该行出数值题。
- `GB/T 16904.1-2006` 第 4 页表 2 的“乘务员”行漏识“无”字；本数据集未用该行出题。
- 其他 OCR 限制（公式上下标、图注尺寸、复杂表格线性化）见
  `Agent-Pingbot/railway-standards/QA-REPORT.md`；本数据集的数值题优先取 QA 核对过的
  表格行或清晰条款，未核对的数字不得作为答案。
- Phase 1 的独立复核还把 Markdown 与原始 PDF 逐项对照，发现并规避了以下 OCR 差异：
  `E-V2-011` ICS 分隔符冒号/分号，`E-V2-016` αiy/a_iy，`E-V2-040` 1%/1‰（整题替换为
  GB/T 2585-2021 第10.1.1条 4 m），`E-V2-049` W<2.50/W≤2.50（答案只取数值 2.50），
  `E-V2-059` u<160/v≤160（题面改为只问客运专线类别），`E-V2-064` 有碓/有砟（答案避开
  该词），`E-V2-067` <160/v≤160（题面改为只问年份条件）。`E-V2-047` 仍有
  “<160”/“v≤160”的措辞差异（答案 0.65 对小于 160 km/h 的区间成立），留作 Phase 2
  复核项。遇到数字、单位、符号、边界条件时必须回看 `originals/` 的原始 PDF。
- Phase 2 对 `data/tables/` 的 17 个表格分片（12 张唯一表）逐格做了 PDF 渲染页目视核对；
  `GB/T 5599-2019` 表 5 的 `W≤`、`GB/T 16904.2-2025` 的 `1‰`、`GB/T 2585-2021` 的
  `≤` 等符号差异均以 PDF 为准写入表格 JSON。`GB/T 16904.1-2006` 表 1 乘务员空车格
  “无” 按 PDF 补齐。条件选择题的 `expected_answer` 取表格单元格值，不再依赖 OCR 的
  线性化顺序。

## 11. 维护规则

- 语料版本变更时，必须同步检查 `eval_v2.jsonl` 的 `source_file`、`expected_page`、
  `expected_clause`、`expected_answer` 和 `expected_standard` 状态，并重跑两条核验。
- 新增 B/C 级文件时，优先扩展现有 category，而非引入未定义类别。
- 任何版本迁移/题目修订都不得移除 negative 四类覆盖。`eval_v2` 2026.12.16-2 的
  negative 绝对数为 25；因新增 8 道条件选择题占比为 19.23%，后续不得继续稀释负例
  比例，除非同步补充并复核 negative 题。
