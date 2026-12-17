"""Phase 4 T2: negative-case refusal rate and hallucinated citations.

Reads ``docs/phase4_answers.jsonl`` (T1 output) and writes
``docs/phase4_refusal.json``.  Refusal is decided by code from the fixed
refusal sentence; the model's own claim is not trusted.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.components.generator import is_refusal  # noqa: E402
from src.rag.standard_ids import normalize as normalize_standard  # noqa: E402

ANSWERS = ROOT / "docs" / "phase4_answers.jsonl"
OUTPUT = ROOT / "docs" / "phase4_refusal.json"
STANDARD_IDS = ROOT / "data" / "standard_ids.json"
TARGET_REFUSAL_RATE = 0.92

# eval_v2's own notes map each negative to one of the three requested buckets.
CATEGORY_BY_ID = {
    # 无此标准: not collected, superseded/withdrawn, or fabricated numbers.
    **{f"E-V2-{number:03d}": "无此标准" for number in range(98, 101)},
    **{f"E-V2-{number:03d}": "无此标准" for number in range(106, 117)},
    # 无此条款: the standard family exists in the corpus, but not this clause/part.
    **{f"E-V2-{number:03d}": "无此条款" for number in range(101, 106)},
    # 超出语料范围: international standards / non-standard documents.
    **{f"E-V2-{number:03d}": "超出语料范围" for number in range(117, 123)},
}

# Same identifier shape used by the citation checker and query understanding.
STD_RE = re.compile(
    r"(?:GB/T|GB|TB/T|TB)\s*/?\s*\d+(?:\.\d+)?(?:\s*[—–−\-－]\s*\d{4})?",
    re.IGNORECASE,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4 refusal report")
    parser.add_argument("--answers", type=Path, default=ANSWERS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--standard-ids", type=Path, default=STANDARD_IDS)
    args = parser.parse_args()

    valid_ids = {
        normalize_standard(value)
        for value in json.loads(args.standard_ids.read_text(encoding="utf-8"))
        if str(value).strip()
    }
    rows = [
        json.loads(line)
        for line in args.answers.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    negatives = [row for row in rows if not row.get("answerable", True)]

    grouped = {
        "无此标准": {"total": 0, "refused": 0},
        "无此条款": {"total": 0, "refused": 0},
        "超出语料范围": {"total": 0, "refused": 0},
    }
    per_question: list[dict[str, Any]] = []
    hallucinated: list[dict[str, Any]] = []

    for row in negatives:
        question_id = str(row["question_id"])
        category = CATEGORY_BY_ID.get(question_id, "未分类")
        refused = is_refusal(str(row.get("answer") or ""))
        answer = str(row.get("answer") or "")
        cited = sorted(
            {
                match.group(0).strip()
                for match in STD_RE.finditer(answer)
                if normalize_standard(match.group(0)) in valid_ids
            }
        )
        answered = not refused
        hallucinated_citation = bool(answered and cited)
        bucket = grouped.setdefault(category, {"total": 0, "refused": 0})
        bucket["total"] += 1
        if refused:
            bucket["refused"] += 1
        entry = {
            "question_id": question_id,
            "question": row.get("query"),
            "category": category,
            "refused": refused,
            "answered": answered,
            "cited_real_standard_numbers": cited if answered else [],
            "hallucinated_citation": hallucinated_citation,
            "answer_excerpt": answer[:240],
        }
        per_question.append(entry)
        if hallucinated_citation:
            hallucinated.append(
                {
                    "question_id": question_id,
                    "question": row.get("query"),
                    "category": category,
                    "cited_real_standard_numbers": cited,
                    "answer_excerpt": answer[:300],
                }
            )

    total = len(negatives)
    refused_total = sum(1 for row in per_question if row["refused"])
    rate = refused_total / total if total else 0.0
    payload = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source_answers": str(args.answers),
        "negatives_total": total,
        "categories": grouped,
        "refused": refused_total,
        "refusal_rate": round(rate, 4),
        "target_refusal_rate": TARGET_REFUSAL_RATE,
        "target_met": rate >= TARGET_REFUSAL_RATE,
        "hallucinated_citations": hallucinated,
        "hallucinated_citation_count": len(hallucinated),
        "hallucination_gate_met": len(hallucinated) == 0,
        "refusal_sentence": "抱歉，现行语料中无法确认该问题，请查阅原标准。",
        "classification_note": (
            "无此标准：标准号不存在/未收录/已废止（14）；无此条款：标准存在但语料无该条款或分部（5）；"
            "超出语料范围：国际标准或非本阶段收录文件（6）。分类依据 eval_v2 的 notes。"
        ),
        "per_question": per_question,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "negatives_total": total,
                "refused": refused_total,
                "refusal_rate": round(rate, 4),
                "target_met": rate >= TARGET_REFUSAL_RATE,
                "hallucinated_citations": len(hallucinated),
                "categories": grouped,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
