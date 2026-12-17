"""Contract-shaped answer generation grounded in retrieved evidence (T6)."""
from __future__ import annotations

import json
import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Optional, Sequence

from openai import OpenAI

from ..config import Settings
from ..rag.query_understanding import detect_standard_references

_SYSTEM_PROMPT = """你是铁路标准问答助手。只能使用下面编号的证据作答，禁止使用证据外的数字、单位、比较符或标准名称。
输出必须严格包含以下五个部分，顺序不变：
【结论】……
【依据】[n] 标准号-年份 条款号（第P页）：「原文」
【适用条件】……
【版本状态】现行｜YYYY-MM-DD 实施｜代替 ……
【未覆盖】……
规则：
1. 结论中的每个数字、单位、比较符都必须逐字出现在 [n] 引用的证据中，或由证据原值经等价单位换算得到（见规则9）。
2. 【依据】每条引用必须带「标准号-年份 条款号 页码」，标准号、条款号、页码必须与证据头部给出的元数据一致；表格用表号，无条款号时写“正文”。
3. 证据必须优先引用条款号、表格或封面元数据；目录条目可用于确认标准名称/现行状态；只有既没有条款号、也没有表格/封面/目录元数据时，才写明“本语料未收录……，相近的标准有……”。
4. 不得编造未检索到的标准、版本、日期、限值或适用条件。
5. 如果检索结果不能支撑回答，【结论】必须逐字输出固定拒答句：抱歉，现行语料中无法确认该问题，请查阅原标准。其余部分按合同输出（【依据】无、【适用条件】不适用、【版本状态】不适用、【未覆盖】说明原因），不得编造标准号、条款或页码。
6. 回答使用用户提问的语言。
7. 证据头部的“版本状态”字段来自语料元数据；【版本状态】必须采用该字段，不得自行推断或编造日期、代替关系。
8. 证据头部的【标准名称】与【查询标准】来自语料元数据；标准名称必须采用这些字段，不得自行推断或编造。若用户给出的标准名称与元数据不一致，必须纠正并给出正确名称。目录条目与【查询标准】元数据可用于确认标准名称/现行状态，不得当作条款内容或限值依据；问题只要求核对标准名称或现行状态时，这些元数据即足以作答，不得以“证据中没有目录条目/条款”为由拒答。
9. 单位换算：问题要求单位换算时，必须对证据中的数值做等价单位换算（如 160 km/h≈44.4 m/s、1‰=0.1%、15 mm=0.015 m、4 m=4000 mm、2.5×10⁻⁴%=2.5 ppm、5×10³ km=5 000 000 m）；通用换算系数（1 m/s=3.6 km/h、1 m=1000 mm、1 km=1000 m、1%=10‰、1%=10000 ppm）不需要证据收录，不得以“证据未给出换算系数/换算关系”为由拒答；换算值必须由证据原值精确计算并保持比较关系，保留与原值相称的精度（如 5 km/h≈1.39 m/s，不要四舍五入成 1.4 m/s）；换算系数与推导过程写在【适用条件】，【结论】只写证据原值和换算结果，不要把 3.6、1000 等系数写成结论中的独立数字；按问题要求的单位作答，问题未明确要求换算时，不要额外换算成其他单位；【依据】仍引用原值证据。
10. 若问题中的标准号或版本在证据或【查询标准】元数据中不存在，不得在回答中重复该伪造标准号；用“该版本”等指代，并在【未覆盖】列出证据中存在的现行版本。
11. 口语化问题：若证据中有与问题对应的通用条款或限值（如“最宽”对应“最大容许宽度”），应引用并作答；不得以问题缺少车型、测量部位、场景等证据之外的细节为由拒答。
12. 口语化、比喻式的问法按最接近的标准术语理解（例如“一节车厢横着量”即机车车辆最大宽度）；仅当证据确实不含对应限值时才拒答。
"""

REFUSAL_SENTENCE = "抱歉，现行语料中无法确认该问题，请查阅原标准。"
SYSTEM_PROMPT = _SYSTEM_PROMPT

_SECTION_RE = re.compile(r"【(结论|依据|适用条件|版本状态|未覆盖)】")
_UNIT_HINT_RE = re.compile(
    r"相当于|换算|等于多少|合多少",
    re.IGNORECASE,
)


def is_refusal(answer: str) -> bool:
    """Whether the answer contains the fixed refusal sentence (code-decided)."""
    return REFUSAL_SENTENCE in str(answer or "")


def _first_text(content: str, limit: int = 260) -> str:
    value = re.sub(r"\s+", " ", str(content or "")).strip()
    return value[:limit]


class AnswerGenerator:
    """Generate the final answer from retrieved evidence.

    Args:
        settings: Runtime settings.
        logger: Optional logger.
    """

    def __init__(self, settings: Settings, logger: Optional[logging.Logger] = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger(__name__)
        self._client = (
            OpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url or None,
            )
            if settings.openai_api_key
            else None
        )
        self._standards_meta = self._load_standards_meta()
        self.last_usage: dict[str, int] = {}
        self.last_error: Optional[str] = None
        self.last_used_llm = False
        self.last_prompt_hash = ""
        self.last_messages: list[dict[str, str]] = []
        self.usage_totals: dict[str, int] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 0,
        }

    @staticmethod
    def _load_standards_meta() -> dict[str, dict[str, Any]]:
        path = Path(__file__).resolve().parents[2] / "data" / "standards_meta.json"
        if not path.exists():
            return {}
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {str(entry.get("standard_no")): entry for entry in entries if entry.get("standard_no")}

    # -- public API -------------------------------------------------------
    def generate(
        self,
        question: str,
        context: str,
        *,
        evidence: Optional[Sequence[dict[str, Any]]] = None,
        retry: bool = False,
    ) -> str:
        """Generate a contract-shaped answer.

        Args:
            question: User question.
            context: Human-readable context (kept for callers/tests).
            evidence: Retrieved evidence dictionaries, numbered ``[1]``, ``[2]``...
            retry: Whether this is the single retry after citation validation.

        Returns:
            str: Contract-shaped answer or the refusal template.
        """
        items = [dict(item) for item in (evidence or [])]
        self.last_usage = {}
        self.last_error = None
        self.last_used_llm = False
        if not items and context.strip():
            items = [{"content": context, "metadata": {}}]
        if not items:
            return self.refusal(question)
        if not self._client:
            self._logger.info("No chat model configured; using extractive contract answer")
            return self.offline_answer(question, items)

        evidence_prompt = self._evidence_prompt(items)
        query_context = self._query_standard_context(question)
        if query_context:
            evidence_prompt = f"{evidence_prompt}\n\n{query_context}"
        retry_note = (
            "\n注意：上一次输出存在未被引用原文支持的数字、单位或比较符。"
            "本次只能引用证据中逐字出现的值。"
            if retry
            else ""
        )
        unit_hint = (
            "\n注意：本题涉及单位换算。按规则9必须直接换算；通用换算系数不需要证据收录，"
            "不得以“证据未给出换算系数/换算关系”为由拒答；换算系数与推导写在【适用条件】，"
            "【结论】只写证据原值和换算结果。"
            if _UNIT_HINT_RE.search(question)
            else ""
        )
        prompt = (
            f"Evidence:\n{evidence_prompt}\n\nQuestion: {question}"
            f"{unit_hint}\n{retry_note}\n请按固定五部分输出。"
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        self.last_messages = messages
        self.last_prompt_hash = hashlib.sha256(
            json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        try:
            response = self._client.chat.completions.create(
                model=self._settings.gen_model,
                messages=messages,
                temperature=0.1,
            )
            if not response.choices:
                return self.offline_answer(question, items)
            self._record_usage(response)
            self.last_used_llm = True
            answer = (response.choices[0].message.content or "").strip()
            if not answer:
                return self.offline_answer(question, items)
            return answer
        except Exception as exc:  # noqa: BLE001 - degrade to extractive answer
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._logger.warning("Generator LLM error, falling back to extractive answer: %s", exc)
            return self.offline_answer(question, items)

    def _record_usage(self, response: Any) -> None:
        """Record token usage (DeepSeek cache hit/miss fields included)."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        if hasattr(usage, "model_dump"):
            data = usage.model_dump()
        elif isinstance(usage, dict):
            data = usage
        else:
            data = {}
        keys = (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "prompt_cache_hit_tokens",
            "prompt_cache_miss_tokens",
        )
        self.last_usage = {key: int(data.get(key) or 0) for key in keys}
        self.usage_totals["calls"] += 1
        for key in keys:
            self.usage_totals[key] += self.last_usage.get(key, 0)

    # -- extractive contract ---------------------------------------------
    def _evidence_prompt(self, items: Sequence[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for index, item in enumerate(items[:5], start=1):
            metadata = dict(item.get("metadata") or {})
            standard_no = metadata.get("standard_no") or "未知标准"
            clause = metadata.get("clause") or ""
            table_no = metadata.get("table_no") or ""
            page = metadata.get("page_start") or metadata.get("page") or ""
            locator = (
                f"封面"
                if metadata.get("chunk_type") == "cover"
                else (table_no or (f"第{clause}条" if clause else "正文"))
            )
            version = self._evidence_version_line(metadata)
            version_suffix = f"｜版本状态：{version}" if version else ""
            title = self._evidence_title(metadata)
            title_suffix = f"\n【标准名称】{title}" if title else ""
            catalog_suffix = ""
            if str(metadata.get("doc_kind") or "") == "catalog":
                catalog_suffix = (
                    "\n【证据类型】目录条目：仅可确认标准名称/现行状态，"
                    "不含条款内容，不得作为限值依据。"
                )
            blocks.append(
                f"[{index}] {standard_no} {locator}（第{page}页）{version_suffix}"
                f"{title_suffix}{catalog_suffix}\n"
                f"{str(item.get('content') or '').strip()}"
            )
        return "\n\n".join(blocks)

    def _evidence_title(self, metadata: dict[str, Any]) -> str:
        """Return the corpus-side standard title for an evidence header."""
        standard_no = str(metadata.get("standard_no") or "")
        meta = self._standards_meta.get(standard_no, {})
        return str(meta.get("title") or metadata.get("title") or "").strip()

    def _query_standard_context(self, question: str) -> str:
        """Return trusted metadata for standards explicitly named in the question."""
        lines: list[str] = []
        seen: set[str] = set()
        for reference in detect_standard_references(question):
            canonical = str(reference.canonical or "")
            if not canonical or canonical in seen:
                continue
            meta = self._standards_meta.get(canonical)
            if not meta:
                continue
            seen.add(canonical)
            title = str(meta.get("title") or "").strip()
            if title:
                lines.append(f"{canonical}《{title}》")
        if not lines:
            return ""
        return (
            "【查询标准】（来自 data/standards_meta.json，仅用于标准名称/状态核对，"
            "不得作为条款或限值依据）\n" + "\n".join(lines)
        )

    def unknown_question_standards(self, question: str) -> list[str]:
        """Return standard numbers named in the question but absent from metadata."""
        unknown: list[str] = []
        for reference in detect_standard_references(question):
            canonical = str(reference.canonical or "")
            if canonical and canonical not in self._standards_meta and canonical not in unknown:
                unknown.append(canonical)
        return unknown

    def _evidence_version_line(self, metadata: dict[str, Any]) -> str:
        """Return the corpus-side version line for an evidence header."""
        standard_no = str(metadata.get("standard_no") or "")
        meta = self._standards_meta.get(standard_no, {})
        if not meta and not metadata.get("status"):
            return ""
        return self._version_status(metadata)

    def _version_status(self, metadata: dict[str, Any]) -> str:
        standard_no = str(metadata.get("standard_no") or "")
        meta = self._standards_meta.get(standard_no, {})
        status = str(meta.get("status") or metadata.get("status") or "未知")
        implement_date = str(
            meta.get("implement_date")
            or metadata.get("implement_date")
            or metadata.get("publish_date")
            or "未知"
        )
        replaces = str(
            meta.get("replaces")
            or metadata.get("replaces")
            or "无"
        )
        return f"{status}｜{implement_date} 实施｜代替 {replaces}"

    def offline_answer(
        self,
        question: str,
        evidence: Sequence[dict[str, Any]],
    ) -> str:
        """Build a deterministic answer directly from the evidence text."""
        top = evidence[0]
        top_metadata = dict(top.get("metadata") or {})
        conclusion = _first_text(str(top.get("content") or ""))
        if not conclusion:
            return self.refusal(question)
        lines: list[str] = [f"【结论】{conclusion}", "【依据】"]
        for index, item in enumerate(evidence[:5], start=1):
            metadata = dict(item.get("metadata") or {})
            standard_no = metadata.get("standard_no") or "未知标准"
            clause = metadata.get("clause") or ""
            table_no = metadata.get("table_no") or ""
            page = metadata.get("page_start") or metadata.get("page") or ""
            locator = (
                "封面"
                if metadata.get("chunk_type") == "cover"
                else (table_no or (f"第{clause}条" if clause else "正文"))
            )
            quote = _first_text(str(item.get("content") or ""), limit=500)
            lines.append(f"[{index}] {standard_no} {locator}（第{page}页）：「{quote}」")
        applicability = str(top.get("parent_context") or "").strip()
        if not applicability:
            applicability = str(
                top_metadata.get("parent_title")
                or top_metadata.get("parent_first_sentence")
                or "见引用条款"
            )
        lines.append(f"【适用条件】{applicability}")
        lines.append(f"【版本状态】{self._version_status(top_metadata)}")
        lines.append("【未覆盖】无")
        return "\n".join(lines)

    def refusal(self, question: str = "", evidence: Sequence[dict[str, Any]] | None = None) -> str:
        """Return the contract-shaped refusal template."""
        related = [
            f"{entry.get('standard_no')}《{entry.get('title')}》"
            for entry in self._standards_meta.values()
            if entry.get("corpus_tier") == "A"
        ][:4]
        related_text = "、".join(related) if related else "见语料目录"
        return (
            f"【结论】{REFUSAL_SENTENCE}\n"
            "【依据】无\n"
            "【适用条件】不适用\n"
            "【版本状态】不适用\n"
            f"【未覆盖】本语料未收录该标准、条款或表格；相近的标准有：{related_text}。"
        )


__all__ = [
    "AnswerGenerator",
    "REFUSAL_SENTENCE",
    "SYSTEM_PROMPT",
    "is_refusal",
]
