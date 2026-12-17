"""Independent mechanical verification for T5.

Reads the emitted eval_v2.jsonl and the official markdown afresh.  It does not
import or reuse the seed builder's answer strings.

Output:
  tests/data/eval_v2_verification.json  (one object per question)
  docs/phase1_eval_keyword_check.json   (keyword-to-chunk audit)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
OFFICIAL = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards")
EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
VERIFY_OUT = ROOT / "tests" / "data" / "eval_v2_verification.json"
KEYWORD_OUT = ROOT / "docs" / "phase1_eval_keyword_check.json"

sys.path.insert(0, str(ROOT))

PAGE_RE = re.compile(r"<!-- page:(\d+) -->")


def pages_of(path: Path) -> dict[int, str]:
    text = path.read_text(encoding="utf-8")
    matches = list(PAGE_RE.finditer(text))
    pages: dict[int, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        pages[int(match.group(1))] = text[match.end() : end]
    return pages


def compact(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def _answer_found(answer: str, page_text: str) -> bool:
    """Accept a whole answer or semicolon-separated verbatim answer parts."""
    page = compact(page_text)
    if compact(answer) in page:
        return True
    parts = [part.strip() for part in str(answer).split("；") if part.strip()]
    return len(parts) > 1 and all(compact(part) in page for part in parts)


def main() -> int:
    cases = [
        json.loads(line)
        for line in EVAL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results = []
    for case in cases:
        issue_parts: list[str] = []
        clause_match = True
        page_match = True
        answer_match = True
        condition_fields_ok = True
        is_condition_case = case["id"] in {f"E-V2-{n:03d}" for n in range(123, 131)}
        is_negative = not case.get("answerable", False)
        if is_negative:
            if any(
                case.get(field) is not None
                for field in ("expected_standard", "expected_clause", "expected_page")
            ) or case.get("expected_answer") is not None:
                answer_match = False
                issue_parts.append("negative item has non-null expected fields")
            if not case.get("notes"):
                answer_match = False
                issue_parts.append("negative item lacks a reason in notes")
            issue_parts.append("N/A: negative item, no expected answer by design")
        else:
            source_file = case.get("source_file")
            source_path = OFFICIAL / str(source_file or "")
            if not source_path.exists():
                clause_match = page_match = answer_match = False
                issue_parts.append(f"source_file not found: {source_file}")
            else:
                pages = pages_of(source_path)
                page = case.get("expected_page")
                if page not in pages:
                    page_match = False
                    issue_parts.append(f"expected_page {page} not found")
                    expected_page_text = ""
                else:
                    expected_page_text = pages[page]
                clause = case.get("expected_clause")
                if clause:
                    candidates = [expected_page_text]
                    for adjacent in (page - 1, page + 1):
                        if adjacent in pages:
                            candidates.append(pages[adjacent])
                    if not any(compact(str(clause)) in compact(text) for text in candidates):
                        clause_match = False
                        issue_parts.append(f"clause {clause!r} not on page {page} or adjacent pages")
                else:
                    clause_match = True
                    issue_parts.append("N/A: no clause expected (cover/metadata question)")

                answer = case.get("expected_answer")
                if not answer:
                    answer_match = False
                    issue_parts.append("answerable item has empty expected_answer")
                elif not _answer_found(str(answer), expected_page_text):
                    answer_match = False
                    issue_parts.append(f"expected_answer not found on page {page}")

                if is_condition_case:
                    missing_fields = [
                        field
                        for field in (
                            "expected_table",
                            "expected_row_condition",
                            "expected_col_condition",
                        )
                        if not case.get(field)
                    ]
                    if missing_fields:
                        condition_fields_ok = False
                        issue_parts.append(
                            "condition-case missing fields: " + ", ".join(missing_fields)
                        )

        needs_review = not (
            clause_match and page_match and answer_match and condition_fields_ok
        )
        results.append(
            {
                "id": case["id"],
                "clause_match": bool(clause_match),
                "page_match": bool(page_match),
                "answer_match": bool(answer_match),
                "condition_fields_ok": bool(condition_fields_ok),
                "needs_review": needs_review,
                "issue": "; ".join(issue_parts),
            }
        )

    VERIFY_OUT.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Keyword audit uses the persisted chunks (not just source text).
    from src.config import load_settings
    from src.rag.store import get_store

    store = get_store(load_settings(require_keys=False))
    records = store.all_chunks()
    keyword_results = []
    for case in cases:
        if not case.get("answerable") or not case.get("expected_keywords"):
            continue
        tier = case.get("source_tier")
        standard = case.get("expected_standard")
        pool = [
            record
            for record in records
            if record.metadata.get("tier") == tier
            and record.metadata.get("standard_no") == standard
        ]
        for keyword in case["expected_keywords"]:
            needle = str(keyword).lower()
            found = any(
                needle
                in f"{record.metadata.get('path') or ''}\n{record.content}".lower()
                for record in pool
            )
            keyword_results.append(
                {
                    "id": case["id"],
                    "tier": tier,
                    "expected_standard": standard,
                    "keyword": keyword,
                    "found_in_chunks": found,
                    "chunks_checked": len(pool),
                }
            )
    KEYWORD_OUT.write_text(
        json.dumps(keyword_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    failed = [item for item in results if item["needs_review"]]
    print(f"verified={len(results)} passed={len(results) - len(failed)} needs_review={len(failed)}")
    for item in failed:
        print("FAIL", item["id"], item["issue"])
    missing_keywords = [item for item in keyword_results if not item["found_in_chunks"]]
    print(f"keyword checks={len(keyword_results)} missing={len(missing_keywords)}")
    for item in missing_keywords:
        print("MISSING_KEYWORD", item["id"], repr(item["keyword"]), item["expected_standard"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
