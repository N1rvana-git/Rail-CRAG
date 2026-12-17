"""Phase 5 T2: audit standard names in generated answers against standards_meta.

The audit covers answerable questions whose expected answer is the official
standard name (the ``standard_lookup`` name questions and any other case whose
expected answer equals a ``standards_meta`` title).  A name mismatch means the
answer was accepted without containing the expected title.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ANSWERS = ROOT / "docs" / "phase5_answers.jsonl"
DEFAULT_CASES = ROOT / "tests" / "data" / "eval_v2.jsonl"
DEFAULT_META = ROOT / "data" / "standards_meta.json"
DEFAULT_OUTPUT = ROOT / "docs" / "phase5_name_audit.json"


def _fold(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    return "".join(value.split())


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit standard names in answers")
    parser.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    answers = {
        str(row.get("question_id")): row
        for row in (
            json.loads(line)
            for line in args.answers.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    cases = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta = {
        str(entry.get("standard_no")): entry
        for entry in json.loads(args.meta.read_text(encoding="utf-8"))
        if entry.get("standard_no")
    }

    rows: list[dict[str, Any]] = []
    for case in cases:
        if not case.get("answerable", True):
            continue
        expected_answer = str(case.get("expected_answer") or "")
        standard_no = str(case.get("expected_standard") or "")
        title = str((meta.get(standard_no) or {}).get("title") or "")
        if not expected_answer or not title:
            continue
        if _fold(expected_answer) != _fold(title):
            continue
        row = answers.get(str(case["id"]))
        answer_text = str((row or {}).get("answer") or "")
        present = _fold(title) in _fold(answer_text)
        rows.append(
            {
                "question_id": case["id"],
                "category": case.get("category"),
                "expected_standard": standard_no,
                "expected_name": title,
                "answered": bool(row and not row.get("refused")),
                "refused": bool((row or {}).get("refused")),
                "name_present": present,
                "match": bool(row and not row.get("refused") and present),
            }
        )

    mismatches = [row for row in rows if not row["match"]]
    payload = {
        "answers_file": str(args.answers),
        "name_questions": len(rows),
        "answered": sum(1 for row in rows if row["answered"]),
        "name_mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "rows": rows,
        "e_v2_007": next(
            (row for row in rows if row["question_id"] == "E-V2-007"), None
        ),
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "name_questions": payload["name_questions"],
                "answered": payload["answered"],
                "name_mismatch_count": payload["name_mismatch_count"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
