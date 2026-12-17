"""Phase 4 T3: RAGAS-style evaluation with a self-implemented LLM judge.

The ``ragas`` package could not be installed in this environment: pip's
dependency resolution in an isolated virtualenv stalled beyond the Phase 4
30-minute allowance.  Per T3 this script therefore implements the four RAGAS
metric definitions directly with the same DeepSeek key/model
(``OPENAI_EVAL_MODEL=deepseek-chat``) and marks the result as
"self-implemented, not the ragas library".

Metric definitions used:
* faithfulness: LLM splits the answer into atomic claims and marks each as
  supported by the retrieved contexts; score = supported / claims.
* answer_relevancy: LLM generates 3 questions from the answer; score = mean
  cosine similarity between the original question and the generated questions
  (BGE-small local embeddings).
* context_precision: LLM judges each ranked context as relevant/not;
  score = average precision over relevant contexts.
* context_recall: LLM splits the reference answer into claims and marks each as
  attributable to the retrieved contexts; score = attributed / claims.

Convention for answerable cases where the system returned the fixed
refusal sentence: faithfulness is recorded as 1.0 (no unsupported factual
claim) and answer_relevancy as 0.0 (it does not answer), while
context_precision/context_recall are still computed from the retrieved
contexts and the reference answer."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.components.generator import is_refusal  # noqa: E402
from src.config import load_settings  # noqa: E402

ANSWERS = ROOT / "docs" / "phase4_answers.jsonl"
CASES = ROOT / "tests" / "data" / "eval_v2.jsonl"
OUTPUT = ROOT / "docs" / "phase4_ragas.json"
BGE_MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"
STANDARDS_META = ROOT / "data" / "standards_meta.json"

_SYSTEM_FAITHFULNESS = (
    "你是 RAGAS 的 faithfulness 评测器。只依据用户给出的检索上下文，把回答拆成原子事实主张，"
    "并逐条判断该主张是否能由上下文直接支持。只输出 JSON："
    '{"claims":[{"text":"主张原文","supported":true}]}'
)
_SYSTEM_RECALL = (
    "你是 RAGAS 的 context_recall 评测器。把标准答案拆成原子事实主张，并逐条判断该主张"
    "能否从用户给出的检索上下文中归因或推出。只输出 JSON："
    '{"claims":[{"text":"主张原文","attributed":true}]}'
)
_SYSTEM_PRECISION = (
    "你是 RAGAS 的 context_precision 评测器。给定问题和按顺序排列的检索上下文，"
    "判断每个上下文是否有助于回答该问题。只输出 JSON："
    '{"verdicts":[{"index":1,"relevant":true}]}'
)
_SYSTEM_RELEVANCY = (
    "你是 RAGAS 的 answer_relevancy 评测器。给定回答，生成 3 个该回答能够回答的问题，"
    "问题应自然、具体且尽量覆盖回答的要点。只输出 JSON："
    '{"questions":["问题1","问题2","问题3"]}'
)
_REFUSAL_SENTENCE = "抱歉，现行语料中无法确认该问题，请查阅原标准。"


class UsageTracker:
    """Thread-safe token/call accumulator for the evaluator LLM."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls = 0
        self.totals: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 0,
        }
        self.errors = 0

    def record(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            data: dict[str, Any] = {}
        elif hasattr(usage, "model_dump"):
            data = usage.model_dump()
        elif isinstance(usage, dict):
            data = usage
        else:
            data = {}
        with self.lock:
            self.calls += 1
            for key in self.totals:
                self.totals[key] += int(data.get(key) or 0)

    def error(self) -> None:
        with self.lock:
            self.errors += 1

    def snapshot(self) -> dict[str, int]:
        with self.lock:
            return {"calls": self.calls, "judge_errors": self.errors, **dict(self.totals)}


def _fold_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "yes", "1", "是", "支持", "有"}


def _mean(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


class Judge:
    """LLM judge with fixed system prompts and JSON-mode responses."""

    def __init__(
        self,
        model: str,
        client: OpenAI,
        usage: UsageTracker,
        *,
        attempts: int = 3,
    ) -> None:
        self.model = model
        self.client = client
        self.usage = usage
        self.attempts = attempts

    def _json_call(self, system: str, user: str, max_tokens: int) -> tuple[dict[str, Any] | None, str | None]:
        last_error: str | None = None
        for attempt in range(self.attempts):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                    max_tokens=max_tokens,
                )
                self.usage.record(response)
                content = (response.choices[0].message.content or "").strip()
                data = json.loads(content)
                if not isinstance(data, dict):
                    raise ValueError("judge response is not a JSON object")
                return data, None
            except Exception as exc:  # noqa: BLE001 - retry judge calls
                last_error = f"{type(exc).__name__}: {exc}"
                self.usage.error()
                if attempt + 1 < self.attempts:
                    time.sleep(1.5 * (attempt + 1))
        return None, last_error

    def faithfulness(self, answer: str, contexts: list[str]) -> dict[str, Any]:
        user = (
            "回答：\n" + answer + "\n\n检索上下文（按编号）：\n"
            + "\n\n".join(f"[{index}] {text}" for index, text in enumerate(contexts, start=1))
            + "\n\n要求：1) 忽略纯格式、引用编号、页码、标准号等元信息，但保留数值、单位、比较符和适用条件；"
            "2) 每条主张判断是否能在上下文中找到直接依据。"
        )
        data, error = self._json_call(_SYSTEM_FAITHFULNESS, user, 1600)
        if data is None:
            return {"score": None, "error": error, "claims": []}
        claims = data.get("claims")
        if not isinstance(claims, list):
            return {"score": None, "error": "missing claims list", "claims": []}
        supported = 0
        detail = []
        for item in claims:
            if not isinstance(item, dict):
                continue
            flag = _fold_bool(item.get("supported"))
            supported += int(flag)
            detail.append({"text": str(item.get("text") or ""), "supported": flag})
        score = supported / len(detail) if detail else None
        return {"score": score, "error": None, "claims": detail}

    def context_recall(self, reference: str, contexts: list[str]) -> dict[str, Any]:
        user = (
            "标准答案：\n" + reference + "\n\n检索上下文（按编号）：\n"
            + "\n\n".join(f"[{index}] {text}" for index, text in enumerate(contexts, start=1))
            + "\n\n要求：逐条判断该主张能否从上下文中归因或推出。"
        )
        data, error = self._json_call(_SYSTEM_RECALL, user, 1600)
        if data is None:
            return {"score": None, "error": error, "claims": []}
        claims = data.get("claims")
        if not isinstance(claims, list):
            return {"score": None, "error": "missing claims list", "claims": []}
        attributed = 0
        detail = []
        for item in claims:
            if not isinstance(item, dict):
                continue
            flag = _fold_bool(
                item.get("attributed", item.get("supported", False))
            )
            attributed += int(flag)
            detail.append({"text": str(item.get("text") or ""), "attributed": flag})
        score = attributed / len(detail) if detail else None
        return {"score": score, "error": None, "claims": detail}

    def context_precision(self, question: str, contexts: list[str]) -> dict[str, Any]:
        user = (
            "问题：\n" + question + "\n\n检索上下文（按顺序）：\n"
            + "\n\n".join(f"[{index}] {text}" for index, text in enumerate(contexts, start=1))
        )
        data, error = self._json_call(_SYSTEM_PRECISION, user, 1200)
        if data is None:
            return {"score": None, "error": error, "verdicts": []}
        verdicts = data.get("verdicts")
        if not isinstance(verdicts, list):
            return {"score": None, "error": "missing verdicts list", "verdicts": []}
        flags = [False] * len(contexts)
        for position, item in enumerate(verdicts):
            if isinstance(item, bool):
                index = position + 1
                flag = item
            elif isinstance(item, dict):
                try:
                    index = int(item.get("index", position + 1))
                except (TypeError, ValueError):
                    index = position + 1
                flag = _fold_bool(item.get("relevant"))
            else:
                index = position + 1
                flag = False
            if 1 <= index <= len(flags):
                flags[index - 1] = flag
        total_relevant = sum(flags)
        if total_relevant == 0:
            score = 0.0
        else:
            seen = 0
            precision_sum = 0.0
            for rank, flag in enumerate(flags, start=1):
                if flag:
                    seen += 1
                    precision_sum += seen / rank
            score = precision_sum / total_relevant
        return {
            "score": score,
            "error": None,
            "verdicts": [
                {"index": index, "relevant": flag}
                for index, flag in enumerate(flags, start=1)
            ],
        }

    def answer_relevancy_questions(self, answer: str) -> dict[str, Any]:
        user = "回答：\n" + answer
        data, error = self._json_call(_SYSTEM_RELEVANCY, user, 600)
        if data is None:
            return {"questions": [], "error": error}
        questions = data.get("questions")
        if not isinstance(questions, list):
            return {"questions": [], "error": "missing questions list"}
        cleaned = [str(item).strip() for item in questions if str(item).strip()]
        return {"questions": cleaned, "error": None}


def _load_standards_meta() -> dict[str, dict[str, Any]]:
    if not STANDARDS_META.exists():
        return {}
    entries = json.loads(STANDARDS_META.read_text(encoding="utf-8"))
    return {
        str(entry.get("standard_no")): entry
        for entry in entries
        if entry.get("standard_no")
    }


def _format_contexts(
    row: dict[str, Any],
    standards_meta: dict[str, dict[str, Any]],
) -> list[str]:
    top5 = row.get("top5") or []
    contents = row.get("contexts") or []
    formatted: list[str] = []
    for index, content in enumerate(contents):
        metadata = top5[index] if index < len(top5) and isinstance(top5[index], dict) else {}
        standard_no = metadata.get("standard_no") or ""
        clause = metadata.get("clause") or ""
        table_no = metadata.get("table_no") or ""
        page = metadata.get("page_start")
        locator = table_no or (f"第{clause}条" if clause else "正文")
        meta = standards_meta.get(str(standard_no or ""), {})
        version_suffix = ""
        if meta or metadata.get("status"):
            status = str(meta.get("status") or metadata.get("status") or "未知")
            implement_date = str(
                meta.get("implement_date")
                or metadata.get("implement_date")
                or metadata.get("publish_date")
                or "未知"
            )
            replaces = str(meta.get("replaces") or metadata.get("replaces") or "无")
            version_suffix = (
                f"｜版本状态：{status}｜{implement_date} 实施｜代替 {replaces}"
            )
        formatted.append(
            f"{standard_no} {locator}（第{page}页）{version_suffix}\n{str(content or '').strip()}"
        )
    return formatted


def _cosine(values: np.ndarray, base: np.ndarray) -> float:
    denominator = float(np.linalg.norm(base) * np.linalg.norm(values))
    if denominator == 0:
        return 0.0
    return float(np.dot(base, values) / denominator)


def evaluate_one(
    row: dict[str, Any],
    reference: str,
    judge: Judge,
    standards_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    question = str(row.get("query") or "")
    answer = str(row.get("answer") or "")
    contexts = _format_contexts(row, standards_meta)
    refused = bool(row.get("refused")) or is_refusal(answer)

    result: dict[str, Any] = {
        "question_id": str(row.get("question_id")),
        "question": question,
        "refused": refused,
        "faithfulness": None,
        "faithfulness_claims": 0,
        "faithfulness_supported": 0,
        "faithfulness_claim_details": [],
        "context_precision": None,
        "context_precision_contexts": len(contexts),
        "context_precision_relevant": 0,
        "context_precision_verdicts": [],
        "context_recall": None,
        "context_recall_claims": 0,
        "context_recall_attributed": 0,
        "context_recall_claim_details": [],
        "generated_questions": [],
        "answer_relevancy": None,
        "judge_errors": [],
    }

    if refused:
        result["faithfulness"] = 1.0
        result["answer_relevancy"] = 0.0
        result["refusal_convention"] = (
            "answerable case answered with the fixed refusal sentence: "
            "faithfulness=1.0 (no unsupported claim), answer_relevancy=0.0"
        )
    else:
        faithful = judge.faithfulness(answer, contexts)
        if faithful["score"] is not None:
            result["faithfulness"] = round(float(faithful["score"]), 4)
        else:
            result["judge_errors"].append(f"faithfulness: {faithful.get('error')}")
        claims = faithful.get("claims") or []
        result["faithfulness_claims"] = len(claims)
        result["faithfulness_supported"] = sum(
            1 for item in claims if item.get("supported")
        )
        result["faithfulness_claim_details"] = claims

        relevancy = judge.answer_relevancy_questions(answer)
        if relevancy.get("error"):
            result["judge_errors"].append(f"answer_relevancy: {relevancy['error']}")
        result["generated_questions"] = relevancy.get("questions") or []

    precision = judge.context_precision(question, contexts)
    if precision["score"] is not None:
        result["context_precision"] = round(float(precision["score"]), 4)
    else:
        result["judge_errors"].append(f"context_precision: {precision.get('error')}")
    verdicts = precision.get("verdicts") or []
    result["context_precision_relevant"] = sum(
        1 for item in verdicts if item.get("relevant")
    )
    result["context_precision_verdicts"] = verdicts

    recall = judge.context_recall(reference, contexts)
    if recall["score"] is not None:
        result["context_recall"] = round(float(recall["score"]), 4)
    else:
        result["judge_errors"].append(f"context_recall: {recall.get('error')}")
    recall_claims = recall.get("claims") or []
    result["context_recall_claims"] = len(recall_claims)
    result["context_recall_attributed"] = sum(
        1 for item in recall_claims if item.get("attributed")
    )
    result["context_recall_claim_details"] = recall_claims
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run self-implemented RAGAS-style judge")
    parser.add_argument("--answers", type=Path, default=ANSWERS)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", default="")
    args = parser.parse_args()

    settings = load_settings(require_keys=False)
    if not settings.openai_api_key:
        payload = {
            "status": "SKIPPED_NO_KEY",
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("SKIPPED_NO_KEY")
        return 0

    rows = [
        json.loads(line)
        for line in args.answers.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [row for row in rows if row.get("answerable", True)]
    cases = {
        str(case["id"]): case
        for case in (
            json.loads(line)
            for line in args.cases.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    if args.ids:
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        rows = [row for row in rows if str(row["question_id"]) in wanted]
    if args.limit:
        rows = rows[: args.limit]

    usage = UsageTracker()
    client = OpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url or None,
        timeout=90,
        max_retries=2,
    )
    judge = Judge(settings.eval_model, client, usage)
    standards_meta = _load_standards_meta()

    tasks: list[tuple[dict[str, Any], str]] = []
    for row in rows:
        case = cases.get(str(row["question_id"]), {})
        reference = str(case.get("expected_answer") or "")
        tasks.append((row, reference))

    results: list[dict[str, Any]] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(evaluate_one, row, reference, judge, standards_meta): row["question_id"]
            for row, reference in tasks
        }
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001
                results.append(
                    {
                        "question_id": futures[future],
                        "judge_errors": [f"{type(exc).__name__}: {exc}"],
                    }
                )
            print(f"done {len(results)}/{len(tasks)}", flush=True)

    # answer_relevancy needs embeddings; compute in one batch on the main thread.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(BGE_MODEL_DIR), device="cpu")
    result_by_id = {result["question_id"]: result for result in results}
    to_embed: list[tuple[str, str, list[str]]] = []
    for row, _reference in tasks:
        result = result_by_id.get(str(row["question_id"]))
        if not result or result.get("refused"):
            continue
        questions = result.get("generated_questions") or []
        if questions:
            to_embed.append((str(row["question_id"]), str(row.get("query") or ""), questions))
    if to_embed:
        texts: list[str] = []
        for _qid, question, generated in to_embed:
            texts.append(question)
            texts.extend(generated)
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        cursor = 0
        for qid, _question, generated in to_embed:
            base = vectors[cursor]
            cursor += 1
            similarities = []
            for _ in generated:
                similarities.append(_cosine(vectors[cursor], base))
                cursor += 1
            mean_similarity = sum(similarities) / len(similarities) if similarities else 0.0
            result = result_by_id[qid]
            result["answer_relevancy_similarities"] = [round(value, 4) for value in similarities]
            result["answer_relevancy_raw"] = round(mean_similarity, 4)
            result["answer_relevancy"] = round(max(0.0, min(1.0, mean_similarity)), 4)

    results.sort(key=lambda item: str(item["question_id"]))
    aggregate = {
        metric: _mean([result.get(metric) for result in results])
        for metric in (
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        )
    }
    aggregate_rounded = {
        key: (round(value, 4) if value is not None else None)
        for key, value in aggregate.items()
    }
    judge_errors = [
        {"question_id": result.get("question_id"), "errors": result.get("judge_errors")}
        for result in results
        if result.get("judge_errors")
    ]
    payload = {
        "status": "OK",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "metric_implementation": (
            "SELF-IMPLEMENTED LLM judge following RAGAS metric definitions; "
            "NOT the ragas library (自实现，非 ragas 库)"
        ),
        "ragas_library_used": False,
        "ragas_install_attempt": {
            "status": "failed_timeout",
            "note": (
                "pip resolution for ragas in an isolated venv (.venv-ragas) stalled beyond "
                "the Phase 4 T3 30-minute allowance; T3 permits a self-implemented judge "
                "when ragas conflicts cannot be resolved in 30 minutes."
            ),
        },
        "eval_model": settings.eval_model,
        "openai_base_url": settings.openai_base_url,
        "embedding_model": "BAAI/bge-small-zh-v1.5",
        "embedding_source": "local models/bge-small-zh-v1.5 (answer_relevancy only)",
        "answer_relevancy_questions": 3,
        "cases_evaluated": len(results),
        "aggregate": aggregate_rounded,
        "targets": {"faithfulness": 0.90, "context_precision": 0.85},
        "target_met": {
            "faithfulness": (aggregate_rounded["faithfulness"] or 0.0) >= 0.90,
            "context_precision": (aggregate_rounded["context_precision"] or 0.0) >= 0.85,
        },
        "usage": usage.snapshot(),
        "usage_note": (
            "Calls and tokens are summed from DeepSeek usage fields for all judge calls "
            "(including retries). prompt_cache_hit_tokens/prompt_cache_miss_tokens follow "
            "the DeepSeek usage schema."
        ),
        "refusal_convention": (
            f"{sum(1 for result in results if result.get('refused'))} answerable cases where "
            "the system returned the fixed refusal sentence: faithfulness=1.0 (no unsupported "
            "claim), answer_relevancy=0.0 (no answer); context metrics are still computed from "
            "retrieved contexts and the reference."
        ),
        "judge_errors": judge_errors,
        "per_question": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "aggregate": aggregate_rounded,
                "target_met": payload["target_met"],
                "usage": payload["usage"],
                "cases": len(results),
                "judge_errors": len(judge_errors),
                "elapsed_s": round(time.time() - started, 1),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
