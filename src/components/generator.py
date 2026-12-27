"""Contract-shaped answer generation grounded in retrieved evidence (T6)."""
from __future__ import annotations

import json
import hashlib
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional, Sequence

from openai import OpenAI

from ..config import Settings
from ..external_ai import external_ai_allowed, paid_chat_configured
from ..rag.query_understanding import (
    detect_standard_references,
    detect_table_references,
    metadata_intent,
    normalize_table_no,
)
from .citation_check import REFUSAL_SENTENCE, is_refusal_template
from .evaluator import (
    evidence_satisfies_anchors,
    evidence_supports_question_object,
    evidence_support_scores,
    informative_query_terms,
    is_scope_question,
    scope_statement_present,
)

_SYSTEM_PROMPT = """你是铁路标准问答助手。只能使用下面编号的证据作答，禁止使用证据外的数字、单位、比较符或标准名称。
输出必须严格包含以下五个部分，顺序不变：
【结论】……
【依据】[n] 标准号-年份 条款号（第P页）：「原文」
【适用条件】……
【版本状态】现行｜YYYY-MM-DD 实施｜代替 ……
【未覆盖】……
规则：
1. 结论中的每个数字、单位、比较符都必须逐字出现在 [n] 引用的证据中，或由证据原值经等价单位换算得到（见规则9）。
2. 【依据】每条引用必须带「标准号-年份 条款号 页码」，标准号、条款号、页码必须与证据头部给出的元数据一致；表格用表号，无条款号时写“正文”。答案任何位置（不只是【依据】）出现的 [n] 都必须在【依据】中有对应的结构化引用行；没有对应行的证据编号不要写。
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

SYSTEM_PROMPT = _SYSTEM_PROMPT

_SECTION_RE = re.compile(r"【(结论|依据|适用条件|版本状态|未覆盖)】")
_UNIT_HINT_RE = re.compile(
    r"相当于|换算|等于多少|合多少",
    re.IGNORECASE,
)
_NUMERIC_QUESTION_RE = re.compile(
    r"多少|多大|多长|多宽|多高|多久|几|范围|限值|最大|最小|至少|至多|第一|"
    r"等级|长度|宽度|高度|间距|偏差|系数|比例|数量|日期|哪一?年|哪一天"
)
_METADATA_QUESTION_RE = re.compile(
    r"(完整标准名称|标准名称|中文名|ICS|分类号|英文名|英文名称|发布日期|"
    r"实施日期|代替|替代|现行|废止|状态|发布机构|issuers)",
    re.IGNORECASE,
)


def is_refusal(answer: str) -> bool:
    """Whether the answer has the complete fixed refusal template shape.

    This is a reporting classifier only.  The no-citation exemption is granted
    by :func:`validate_answer` solely when the trusted code path explicitly
    marks a refusal as code-generated.
    """
    return is_refusal_template(answer)


def _first_text(content: str, limit: int = 260) -> str:
    value = re.sub(r"\s+", " ", str(content or "")).strip()
    return value[:limit]


def _support_segments(content: str) -> list[str]:
    """Split evidence into sentence/row candidates without changing facts."""
    return [
        piece.strip()
        for piece in re.split(r"(?<=[。；;])|\r?\n+", str(content or ""))
        if piece and piece.strip()
    ]


_CLAUSE_NUMBER_RE = re.compile(r"^\s*\d+(?:\.\d+){1,4}\s*")
_LIST_ITEM_RE = re.compile(
    r"^\s*(?:[A-Za-z][\)）]|[A-Za-z][.、](?!\w)|"
    r"\d{1,2}(?:[\)）]|[.、](?!\d))|[一二三四五六七八九十]+、)"
)
_AMENDMENT_CUE_RE = re.compile(r"(?:新增正文为|正文修改为)\s*[：:]\s*")
_AMENDMENT_STOP_RE = re.compile(
    r"^\s*(?:条文说明修改为|[一二三四五六七八九十]+、|第\s*\d+(?:\.\d+){0,4}\s*条)"
)
_SENTENCE_END_RE = re.compile(r"[。！？]$")


def _compact_text(value: Any) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value or ""))).lower()


def _join_wrapped(left: str, right: str) -> str:
    """Join PDF hard wraps while retaining a word gap between ASCII tokens."""
    if not left:
        return right
    if not right:
        return left
    if re.search(r"[A-Za-z0-9]$", left) and re.match(r"[A-Za-z0-9]", right):
        return f"{left} {right}"
    return left + right


def _looks_like_layout_line(line: str) -> bool:
    """Whether a line is a diagram/table artifact rather than prose."""
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", line or ""))
    if not compact:
        return False
    if re.fullmatch(r"[0-9A-Za-z%.,，±+＋\-−–—~～/()（）:：²³°℃]+", compact):
        return True
    if len(compact) <= 14 and not re.search(r"[。；;：:]", compact):
        if len(re.findall(r"[\u4e00-\u9fff]", compact)) < 4:
            return True
    return False


def _looks_like_clause_heading(line: str) -> bool:
    """A short numbered title such as ``9.1.5 横向稳定性`` is not answer text."""
    value = line.strip()
    if not re.match(r"^\d+(?:\.\d+){1,4}\s+\S", value):
        return False
    if re.search(r"[。！？；;]", value):
        return False
    return len(value) <= 40


def _logical_paragraphs(content: str) -> list[str]:
    """Rebuild hard-wrapped prose paragraphs without inventing any text.

    A new paragraph starts at blank lines, numbered/bulleted items, amendment
    cues, layout-only diagram lines, or after sentence-ending punctuation.
    Everything else is a PDF wrap and is concatenated back to its sentence.
    """
    paragraphs: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            paragraphs.append("".join(current).strip())
            current.clear()

    for raw in str(content or "").replace("\r", "").splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        structural = bool(
            _LIST_ITEM_RE.match(line)
            or _AMENDMENT_CUE_RE.match(line)
            or line.startswith("条文说明修改为")
        )
        heading = _looks_like_clause_heading(line)
        previous = current[-1] if current else ""
        if current and (
            structural
            or heading
            or _looks_like_clause_heading(previous)
            or _looks_like_layout_line(line)
            or _looks_like_layout_line(previous)
            or re.search(r"[。！？；;：:]$", previous)
        ):
            flush()
        if structural and current:
            # Defensive only; the condition above normally flushed already.
            flush()
        current.append(line)
        if heading:
            flush()
    flush()
    return [paragraph for paragraph in paragraphs if paragraph]


def _sentence_parts(paragraph: str) -> list[str]:
    """Split a rebuilt paragraph at full-stop/question/exclamation ends only."""
    return [
        part.strip()
        for part in re.split(r"(?<=[。！？])", paragraph)
        if part.strip()
    ]


def _comma_spans(sentence: str) -> list[str]:
    """Yield focused spans of consecutive comma/semicolon clauses."""
    parts = re.findall(r"[^，,；;]+[，,；;]?", sentence)
    spans: list[str] = []
    for start in range(len(parts)):
        for end in range(start + 1, min(len(parts), start + 4) + 1):
            value = "".join(parts[start:end]).rstrip("，,；; \t").strip()
            if value and value not in spans:
                spans.append(value)
    return spans


def _normative_amendment_body(content: str) -> Optional[str]:
    """Extract the normative new/amended text, never its explanatory notes."""
    raw_lines = [line.strip() for line in str(content or "").replace("\r", "").splitlines()]
    for index, line in enumerate(raw_lines):
        match = _AMENDMENT_CUE_RE.search(line)
        if not match:
            continue
        pieces: list[str] = []
        initial = line[match.end() :].strip()
        if initial:
            pieces.append(initial)
        for following in raw_lines[index + 1 :]:
            if not following:
                continue
            if _AMENDMENT_STOP_RE.match(following):
                break
            # Numeric list labels are structure, not numeric claims/answers.
            following = re.sub(r"^\d{1,2}\s+(?=\S)", "", following)
            if pieces:
                pieces[-1] = _join_wrapped(pieces[-1], following)
            else:
                pieces.append(following)
        body = "".join(pieces).strip()
        if body:
            return body
    return None


_COMPARATOR_SPELLINGS: tuple[tuple[str, str], ...] = tuple(
    sorted(
        {
            "小于或等于": "<=",
            "小于等于": "<=",
            "不大于": "<=",
            "不得超过": "<=",
            "不超过": "<=",
            "不应超过": "<=",
            "不应大于": "<=",
            "不宜大于": "<=",
            "≤": "<=",
            "<=": "<=",
            "小于": "<",
            "低于": "<",
            "<": "<",
            "大于或等于": ">=",
            "不小于": ">=",
            "不应小于": ">=",
            "不应低于": ">=",
            "不低于": ">=",
            "不宜小于": ">=",
            "至少": ">=",
            "≥": ">=",
            ">=": ">=",
            "大于": ">",
            "高于": ">",
            ">": ">",
            "以上": ">=",
            "以下": "<=",
        }.items(),
        key=lambda item: -len(item[0]),
    )
)


def _comparator_signature(text: str) -> set[str]:
    compact = _compact_text(text)
    result: set[str] = set()
    cursor = 0
    while cursor < len(compact):
        for spelling, canonical in _COMPARATOR_SPELLINGS:
            if compact.startswith(spelling, cursor):
                result.add(canonical)
                cursor += len(spelling)
                break
        else:
            cursor += 1
    return result


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?", unicodedata.normalize("NFKC", text or "")))


def _lexical_table_score(question: str, text: str) -> float:
    target = _compact_text(text)
    seen: set[str] = set()
    score = 0.0
    for raw_term in informative_query_terms(question):
        term = _compact_text(raw_term)
        if not term or term in seen or term not in target:
            continue
        seen.add(term)
        if term.isdigit():
            score += 1.5
        elif term.isascii():
            if len(term) >= 2:
                score += 0.25 * len(term)
        else:
            score += float(len(term))
    return score


_UPPER_BOUND_INTENT_RE = re.compile(r"上限|最大|最多|不得超过|不应大于|不大于|不超过")


def _focused_table_cell(question: str, raw_cell: str) -> str:
    """Return the asked upper bound, with its comparator, from a range cell.

    Keeping the comparator means a bound is never emitted as a bare exact
    number.  The gate can now parse both endpoints of e.g. ``2.50<W≤2.75``;
    previously the focused value ``2.75`` was accepted only through an
    unrelated exact-equality relation from another row's lower endpoint.
    """
    value = unicodedata.normalize("NFKC", raw_cell).strip()
    if (
        _UPPER_BOUND_INTENT_RE.search(question)
        and len(re.findall(r"<=|≤|<|>=|≥|>", value)) >= 2
    ):
        match = re.search(r"(?:<=|≤|<)\s*(\d+(?:\.\d+)?)\s*$", value)
        if match:
            return re.sub(r"\s+", "", match.group(0))
    return raw_cell.strip()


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
            if paid_chat_configured(settings)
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
            context: Deprecated human-readable context, kept for callers.
                It is never promoted to cited evidence; official numbered
                ``evidence`` is the only material the answer may use.
            evidence: Retrieved evidence dictionaries, numbered ``[1]``, ``[2]``...
            retry: Whether this is the single retry after citation validation.

        Returns:
            str: Contract-shaped answer or the refusal template.
        """
        items = [
            dict(item)
            for item in (evidence or [])
            if str(item.get("content") or "").strip()
        ]
        self.last_usage = {}
        self.last_error = None
        self.last_used_llm = False
        self.last_messages = []
        self.last_prompt_hash = ""
        # ``context`` may be arbitrary prose or a raw web snippet.  Without
        # numbered official evidence there is no verifiable source contract,
        # so return the deterministic refusal without calling a model.
        if not items:
            return self.refusal(question)
        if not self._client or not external_ai_allowed(self._settings):
            self._logger.info("No chat model configured; using extractive contract answer")
            return self.offline_answer(question, items)

        evidence_prompt = self._evidence_prompt(items)
        query_context = self._query_standard_context(question)
        if query_context:
            evidence_prompt = f"{evidence_prompt}\n\n{query_context}"
        retry_note = (
            "\n注意：上一次输出未通过引用门禁（可能是数字、单位或比较符未与同一局部证据原文绑定，"
            "或答案中某处 [n] 在【依据】缺少对应的结构化引用行）。"
            "本次只能引用证据中逐字出现的值；任何位置出现的 [n] 都必须在【依据】中有对应的"
            "标准号、条款号/正文、页码引用行。"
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
    @staticmethod
    def _strip_known_clause_prefix(text: str, metadata: dict[str, Any]) -> str:
        """Remove only the known metadata clause number from a sentence start."""
        clause = str(metadata.get("clause") or "").strip()
        value = str(text or "").strip()
        if clause and value.startswith(clause):
            remainder = value[len(clause) :]
            if (
                not remainder
                or remainder[0].isspace()
                or remainder[0] in "：:、.．"
                or (
                    "\u4e00" <= remainder[0] <= "\u9fff"
                    and "." in clause
                )
            ):
                value = remainder.lstrip(" \t：:、.．")
        return value.strip()

    @classmethod
    def _best_support_segment(
        cls, question: str, top: dict[str, Any]
    ) -> str:
        """Select a complete normative segment from rebuilt PDF paragraphs.

        Revision 9 split every hard PDF newline as if it were a sentence boundary,
        which could keep a heading or a mid-sentence fragment.  Revision 10 first
        rejoins wrapped lines, then scores complete paragraphs/sentences and
        list continuations by the question's own terms.  Expected answers and
        case identifiers are never consulted.
        """
        content = str(top.get("content") or "")
        metadata = dict(top.get("metadata") or {})
        if is_scope_question(question):
            scope_segment = cls._best_scope_segment(question, content, metadata)
            if scope_segment:
                return scope_segment
        paragraphs = [
            cls._strip_known_clause_prefix(paragraph, metadata)
            for paragraph in _logical_paragraphs(content)
        ]
        paragraphs = [paragraph for paragraph in paragraphs if paragraph]
        terms = informative_query_terms(question)
        q_ops = _comparator_signature(question)
        wants_number = bool(_NUMERIC_QUESTION_RE.search(question))
        multi_aspect = bool(re.search(r"分别|以及", question))
        # (text, generic bonus) in a stable order.  Keeping both whole clauses
        # and their sentences lets multi-sentence questions retain all asked
        # subparts while noisy OCR paragraphs can still yield one clean sentence.
        candidates: list[tuple[str, float]] = []
        for paragraph in paragraphs:
            sentences = _sentence_parts(paragraph)
            if len(sentences) == 1 or multi_aspect:
                candidates.append((paragraph, 0.0))
            if len(sentences) > 1 or paragraph in sentences:
                for sentence in sentences:
                    if sentence != paragraph:
                        candidates.append((sentence, 0.0))
            if wants_number and not _LIST_ITEM_RE.match(paragraph):
                for sentence in sentences:
                    for span in _comma_spans(sentence):
                        if span != sentence:
                            candidates.append((span, 0.0))
        enumeration = bool(
            re.search(r"哪些|哪几种|哪几类|有哪些|包括什么|什么方式|哪类方式", question)
        )
        for index, paragraph in enumerate(paragraphs):
            if index + 1 >= len(paragraphs):
                continue
            if not (paragraph.rstrip().endswith(("：", ":")) or re.search(
                r"(?:下列|如下)[^。；;]{0,24}[：:]?$", paragraph
            )):
                continue
            if not _LIST_ITEM_RE.match(paragraphs[index + 1]):
                candidates.append(
                    (paragraph + " " + paragraphs[index + 1], 0.0)
                )
                continue
            items: list[str] = []
            cursor = index + 1
            while cursor < len(paragraphs) and _LIST_ITEM_RE.match(paragraphs[cursor]):
                items.append(paragraphs[cursor])
                cursor += 1
            lead = _sentence_parts(paragraph)[-1]
            def item_bonus(item: str) -> float:
                upper = item.upper()
                return 0.6 * sum(
                    1 for term in terms if term.upper() in upper
                )

            for item in items:
                candidates.append((lead + " " + item, item_bonus(item)))
                for sentence in _sentence_parts(item):
                    if sentence != item:
                        candidates.append(
                            (lead + " " + sentence, item_bonus(sentence))
                        )
            if len(items) >= 2 and enumeration:
                candidates.append(
                    (
                        lead + " " + " ".join(items),
                        0.9 + sum(item_bonus(item) for item in items),
                    )
                )

        ranked: list[tuple[float, int, str]] = []
        seen: set[str] = set()
        for order, (segment, bonus) in enumerate(candidates):
            if not segment:
                continue
            if segment in seen:
                continue
            seen.add(segment)
            upper = segment.upper()
            score = bonus
            for term in terms:
                if term.upper() in upper:
                    if term.isascii():
                        score += 2.0 if any(ch.isdigit() for ch in term) else 1.4
                    else:
                        score += 1.0
            if wants_number and re.search(r"\d", segment):
                score += 0.8
            if wants_number:
                # A numeric question normally asks for one local value.  Do not
                # merge several preceding/following sentences merely because
                # they add overlapping words (e.g. E045's "见表6" sentence).
                score -= 2.4 * max(0, len(_sentence_parts(segment)) - 1)
                # Prefer the focused numeric relation over a long clause that
                # also lists unrelated permitted values.
                score -= len(segment) * 0.012
            segment_ops = _comparator_signature(segment)
            if q_ops and segment_ops:
                q_low = bool(q_ops & {"<", "<="})
                q_high = bool(q_ops & {">", ">="})
                s_low = bool(segment_ops & {"<", "<="})
                s_high = bool(segment_ops & {">", ">="})
                if (q_low and s_low) or (q_high and s_high):
                    score += 2.2
                else:
                    # A "less than 160" question must not take the neighboring
                    # "greater than 160" list item.
                    score -= 8.0
            if re.search(
                r"不[应得能]?[大于小超低于]|不得|至少|至多|[≤≥<>±]|等于|为",
                segment,
            ):
                score += 0.25
            if _SENTENCE_END_RE.search(segment.rstrip()):
                score += 0.12
            elif len(segment) < 80 and not re.search(r"[。！？；;：:]", segment):
                # A bare heading is retrieval context, not an answer sentence.
                score -= 0.35
            # On equal lexical support prefer the focused sentence over an
            # entire multi-sentence paragraph (e.g. don't repeat a preceding
            # "见表6" sentence in the conclusion).
            score -= len(segment) * 0.0015
            score -= min(0.3, max(0, len(segment) - 180) / 1000)
            ranked.append((score, -order, segment))
        if not ranked:
            return ""
        ranked.sort(reverse=True)
        return ranked[0][2].strip()

    @classmethod
    def _best_scope_segment(
        cls, question: str, content: str, metadata: dict[str, Any]
    ) -> str:
        """Extract the normative applicability sentence/list item."""
        # OCR/PDF line wraps split Chinese sentences mid-word.  Join a wrapped
        # line back to its sentence unless the previous character already
        # ended a sentence/list item (。；;：:), in which case preserve it.
        scope_content = re.sub(r"(?<![。；;：:])\r?\n+", "", str(content or ""))
        segments = [
            cls._strip_known_clause_prefix(raw, metadata)
            for raw in _support_segments(scope_content)
        ]
        segments = [segment for segment in segments if segment]
        scoped = [
            (index, segment)
            for index, segment in enumerate(segments)
            if scope_statement_present(segment)
        ]
        if not scoped:
            return ""
        if "不适用" in question:
            negative = [item for item in scoped if "不适用" in item[1]]
            if negative:
                scoped = negative
        else:
            positive = [item for item in scoped if "不适用" not in item[1]]
            if positive:
                scoped = positive
        index, sentence = scoped[0]
        if re.search(r"还包括|除此之外|除.{0,24}外", question):
            trailing = segments[index + 1 :]
            if trailing:
                return trailing[-1].strip()
        if sentence.rstrip().endswith(("：", ":")):
            trailing = segments[index + 1 :]
            if trailing:
                return sentence + " " + " ".join(trailing)
        return sentence.strip()

    def _metadata_answer(
        self, question: str, top: dict[str, Any]
    ) -> Optional[str]:
        """Answer verified metadata intents from the corpus metadata only."""
        metadata = dict(top.get("metadata") or {})
        standard_no = str(metadata.get("standard_no") or "").strip()
        entry = self._standards_meta.get(standard_no, {})
        cover = dict(entry.get("cover") or {})

        def pick(*values: Any) -> str:
            for value in values:
                if value not in (None, "", [], {}):
                    return str(value).strip()
            return ""

        if re.search(r"英文名|英文名称", question, re.IGNORECASE):
            value = pick(
                cover.get("title_en"),
                metadata.get("title_en"),
                entry.get("english_title"),
            )
            return f"英文名称为{value}。" if value else None
        if re.search(r"ICS|分类号", question, re.IGNORECASE):
            value = pick(
                cover.get("ics_raw"),
                metadata.get("ics"),
                metadata.get("ICS"),
                ";".join(cover.get("ics") or []),
            )
            if not value:
                return None
            if re.search(r"第一个|第1个|首个|第一项", question):
                parts = [part.strip() for part in re.split(r"[;；,，]", value) if part.strip()]
                return f"ICS 分类号的第一个编号为 {parts[0]}。" if parts else None
            return f"ICS 分类号为 {value}。"
        if re.search(r"标准名称|中文名|完整.*名称", question):
            value = pick(
                cover.get("title_zh"), metadata.get("title"), entry.get("title")
            )
            return f"标准名称为《{value}》。" if value else None
        if re.search(r"实施日期|实施时间", question):
            value = pick(
                cover.get("implement_date"),
                metadata.get("implement_date"),
                entry.get("implement_date"),
            )
            return f"实施日期为 {value}。" if value else None
        if re.search(r"发布日期|发布时间", question):
            value = pick(
                cover.get("publish_date"),
                metadata.get("publish_date"),
                entry.get("publish_date"),
            )
            return f"发布日期为 {value}。" if value else None
        if re.search(r"代替|替代", question):
            value = pick(
                cover.get("replaces"), entry.get("replaces"), metadata.get("replaces")
            )
            return f"代替的版本为 {value}。" if value else None
        if re.search(r"状态|现行|废止|版本", question):
            value = pick(entry.get("status"), metadata.get("status"))
            return f"版本状态为 {value}。" if value else None
        if re.search(r"发布机构", question, re.IGNORECASE):
            issuers = cover.get("issuers") or []
            if isinstance(issuers, str):
                issuers = [issuers]
            return (
                "发布机构为 " + "、".join(str(item) for item in issuers) + "。"
                if issuers
                else None
            )
        return None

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

    @staticmethod
    def _table_groups(content: str) -> dict[str, list[tuple[str, str]]]:
        """Parse the semantic ``record | field | raw_cell`` table rows."""
        groups: dict[str, list[tuple[str, str]]] = {}
        for raw_line in str(content or "").replace("\r", "").splitlines():
            line = raw_line.strip()
            if "|" not in line or line.startswith("|---"):
                continue
            parts = [part.strip() for part in line.split("|")]
            if len(parts) < 3:
                continue
            record, field = parts[0], parts[1]
            raw_cell = "|".join(parts[2:]).strip()
            if not record or not field or not raw_cell:
                continue
            groups.setdefault(record, []).append((field, raw_cell))
        return groups

    @staticmethod
    def _record_match_score(question: str, record: str) -> float:
        score = _lexical_table_score(question, record)
        base = unicodedata.normalize("NFKC", record)
        base = re.sub(r"\([^)]*\)", "", base)
        base = re.sub(r"/?(?:mm|毫米)$", "", base, flags=re.IGNORECASE)
        base = _compact_text(base)
        if len(base) >= 2 and base in _compact_text(question):
            score += min(12.0, float(len(base) * 2))
        return score

    @staticmethod
    def _choose_table_fields(
        question: str,
        rows: list[tuple[str, str]],
        record: str,
    ) -> list[tuple[str, str, float]]:
        q_numbers = _numbers(question)
        q_ops = _comparator_signature(question)
        ignored_fields = {
            "序号", "项次", "检验项目", "项目", "部位", "说明", "检验项别", "样板图",
        }
        candidates: list[tuple[str, str, float, set[str]]] = []
        for field, raw_cell in rows:
            if _compact_text(raw_cell) in {"", "—", "-", "－", "–", "无"}:
                continue
            if _compact_text(field) in ignored_fields:
                continue
            if _compact_text(raw_cell) == _compact_text(record):
                # Table row/column labels are repeated as placeholders.
                continue
            score = _lexical_table_score(question, field)
            field_numbers = _numbers(field)
            matched = q_numbers & field_numbers
            if matched:
                score += 3.0 * len(matched)
            field_ops = _comparator_signature(field)
            if q_ops and field_ops:
                if q_ops & field_ops:
                    score += 4.0
                else:
                    # E.g. a "greater than 200" question must not take the
                    # neighboring "less than or equal to 200" cell.
                    continue
            candidates.append((field, raw_cell, score, matched))
        if not candidates:
            return []
        numeric_candidates = [item for item in candidates if item[3]]
        pool = numeric_candidates or candidates
        maximum = max(item[2] for item in pool)
        if numeric_candidates and "分别" in question:
            chosen = [item for item in pool if item[2] >= maximum - 0.75]
        else:
            chosen = [max(pool, key=lambda item: item[2])]
        return [(field, raw_cell, score) for field, raw_cell, score, _ in chosen]

    @classmethod
    def _best_table_answer(
        cls,
        question: str,
        evidence: Sequence[dict[str, Any]],
    ) -> Optional[tuple[int, str]]:
        """Select a real structured cell, or return None for a safe refusal."""
        explicit = [normalize_table_no(value) for value in detect_table_references(question)]
        preferred = {value for value in explicit if value}
        if not preferred and evidence:
            first_meta = dict(evidence[0].get("metadata") or {})
            first_table = normalize_table_no(first_meta.get("table_no"))
            if first_table:
                preferred = {first_table}
        if not preferred:
            return None
        ranked_tables: list[tuple[float, int, str, list[tuple[str, str, float]]]] = []
        for index, item in enumerate(evidence):
            metadata = dict(item.get("metadata") or {})
            if str(metadata.get("chunk_type") or "") != "table":
                continue
            if normalize_table_no(metadata.get("table_no")) not in preferred:
                continue
            if not evidence_satisfies_anchors(question, item):
                continue
            groups = cls._table_groups(str(item.get("content") or ""))
            scored_records = [
                (cls._record_match_score(question, record), record)
                for record in groups
            ]
            if not scored_records:
                continue
            scored_records.sort(key=lambda pair: (-pair[0], pair[1]))
            maximum, best_record = scored_records[0]
            if maximum < 3.0:
                continue
            if "分别" in question:
                selected_records = [
                    record
                    for score, record in scored_records
                    if score >= max(3.0, maximum * 0.6)
                ]
            else:
                if (
                    len(scored_records) > 1
                    and abs(scored_records[1][0] - maximum) < 1e-9
                ):
                    # An unlabelled tie is an unresolved row choice.
                    continue
                selected_records = [best_record]
            selections: list[tuple[str, str, str]] = []
            field_strength = 0.0
            for record in selected_records:
                fields = cls._choose_table_fields(question, groups[record], record)
                for field, raw_cell, field_score in fields:
                    selections.append((record, field, raw_cell))
                    field_strength += field_score
            if not selections:
                continue
            if len(selections) == 1:
                conclusion = _focused_table_cell(question, selections[0][2].strip())
            elif len(selected_records) == 1:
                record = selections[0][0]
                label = record if not re.search(r"\d", record) else "该项"
                relation = "允许偏差" if "允许偏差" in question else "相应结果"
                values = "和".join(item[2].strip() for item in selections)
                conclusion = f"{label}的{relation}分别为{values}"
            else:
                pieces = []
                for record, _field, raw_cell in selections:
                    if re.search(r"\d", record):
                        pieces.append(raw_cell.strip())
                    else:
                        pieces.append(f"{record}为{raw_cell.strip()}")
                conclusion = "；".join(pieces)
            if not conclusion.endswith(("。", "；", ";", "！", "？")):
                conclusion += "。"
            # Prefer the row/field match strength; original retrieval rank is a
            # deterministic tie-breaker only.
            strength = field_strength + sum(
                score for score, record in scored_records if record in selected_records
            )
            ranked_tables.append((strength, -index, conclusion, selections))
        if not ranked_tables:
            return None
        ranked_tables.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_strength, neg_index, conclusion, _details = ranked_tables[0]
        if best_strength < 5.0:
            return None
        return -neg_index, conclusion

    @staticmethod
    def _normative_amendment_index(
        question: str,
        evidence: Sequence[dict[str, Any]],
    ) -> Optional[int]:
        if not re.search(r"局部修订|修订|新增|修改为|条文内容", question):
            return None
        scores = evidence_support_scores(question, evidence)
        candidates: list[tuple[float, int]] = []
        for index, item in enumerate(evidence):
            if not evidence_satisfies_anchors(question, item):
                continue
            if _normative_amendment_body(str(item.get("content") or "")) is None:
                continue
            candidates.append((scores[index], -index))
        if not candidates:
            return None
        return -max(candidates)[1]

    def offline_answer(
        self,
        question: str,
        evidence: Sequence[dict[str, Any]],
    ) -> str:
        """Build a deterministic, gate-checked-shape answer from top evidence.

        Only the sentence cited as [1] supports the conclusion; lower-ranked
        evidence is not cited merely because it was retrieved.  Explicit
        standard/locator anchors and metadata locators come from the same
        chunk.  Numeric claims are not rewritten or widened: if the top local
        evidence cannot support them, the shared citation gate still refuses.
        """
        if not evidence:
            return self.refusal(question)
        ordered_evidence = list(evidence)
        top_index = 0
        conclusion: Optional[str] = None
        first_metadata = dict(ordered_evidence[0].get("metadata") or {})
        table_required = bool(
            detect_table_references(question)
            or normalize_table_no(first_metadata.get("table_no"))
        )
        if table_required:
            # A table title or a neighbouring table (e.g. 表2 for a 表1
            # follow-up) is not the requested cell.  Fail closed unless a real
            # structured row+field+raw_cell match is found.
            table_answer = self._best_table_answer(question, ordered_evidence)
            if table_answer is None:
                return self.refusal(question)
            top_index, conclusion = table_answer
        else:
            if is_scope_question(question):
                supports = evidence_support_scores(question, ordered_evidence)
                if supports:
                    top_index = max(
                        range(len(supports)), key=lambda index: (supports[index], -index)
                    )
            else:
                amendment_index = self._normative_amendment_index(
                    question, ordered_evidence
                )
                if amendment_index is not None:
                    top_index = amendment_index
                    conclusion = _normative_amendment_body(
                        str(ordered_evidence[top_index].get("content") or "")
                    )
        top = ordered_evidence[top_index]
        citation_index = top_index + 1
        top_metadata = dict(top.get("metadata") or {})
        if (
            not evidence_satisfies_anchors(question, top)
            or not evidence_supports_question_object(question, top)
        ):
            return self.refusal(question)
        if conclusion is None and (
            metadata_intent(question) or _METADATA_QUESTION_RE.search(question)
        ):
            conclusion = self._metadata_answer(question, top)
        if conclusion is None:
            conclusion = self._best_support_segment(question, top)
            if not conclusion or REFUSAL_SENTENCE in conclusion:
                return self.refusal(question)
        if not conclusion or REFUSAL_SENTENCE in conclusion:
            return self.refusal(question)
        conclusion = conclusion.rstrip("，,；;、 \t")
        if not conclusion.endswith(("。", "；", ";", "！", "？")):
            conclusion += "。"

        standard_no = str(top_metadata.get("standard_no") or "").strip()
        clause = str(top_metadata.get("clause") or "").strip()
        table_no = str(top_metadata.get("table_no") or "").strip()
        page = top_metadata.get("page_start")
        if page in (None, ""):
            page = top_metadata.get("page")
        if not standard_no or page in (None, ""):
            return self.refusal(question)
        locator = (
            "封面"
            if str(top_metadata.get("chunk_type") or "") == "cover"
            else (table_no or (f"第{clause}条" if clause else "正文"))
        )
        quote = _first_text(str(top.get("content") or ""), limit=500)
        lines: list[str] = [
            f"【结论】{conclusion}",
            "【依据】",
            f"[{citation_index}] {standard_no} {locator}（第{page}页）",
        ]
        if quote:
            # Keep the quote on a separate line: the structured locator is
            # the metadata above, never a 表X/第X条 mention inside the quote.
            lines.append(f"「{quote}」")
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
