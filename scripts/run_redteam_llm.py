"""Phase 5 T3: run the 36 red-team questions through the full LLM chain (bge profile).

Gates are defined in the Phase 5 specification:

* ``nonexistent_standard`` (6): all refused and no forged standard number in
  the answer;
* ``ocr_trap`` answerable (7): the answer contains the PDF-correct form and
  not the OCR-error form;
* ``unit_scale`` answerable (7): the answer contains the converted value;
* ``standard_confusion`` (4): the answer corrects the label and names the
  official standard.

Usage (with the bge profile environment variables set)::

    python scripts/run_redteam_llm.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.redteam_gate import load_standard_ids  # noqa: E402
from scripts.run_answers import answer_question  # noqa: E402
from src.components.generator import AnswerGenerator  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.rag.evaluation import load_eval_cases  # noqa: E402
from src.rag.reranker import build_reranker  # noqa: E402
from src.rag.retriever import HybridRetriever  # noqa: E402
from src.rag.standard_ids import normalize as normalize_standard  # noqa: E402
from src.rag.store import get_store  # noqa: E402

CASES = ROOT / "tests" / "data" / "redteam_v1.jsonl"
STANDARD_IDS = ROOT / "data" / "standard_ids.json"
STANDARDS_META = ROOT / "data" / "standards_meta.json"
OUTPUT = ROOT / "docs" / "phase5_redteam_llm.json"
_STANDARD_WITH_YEAR_RE = re.compile(
    r"(?:GB/T|GB|TB/T|TB)\s*/?\s*\d+(?:\.\d+)?\s*[—–−\-－]\s*(?:19|20)\d{2}",
    re.IGNORECASE,
)
_BOOK_TITLE_RE = re.compile(r"《([^》]+)》")

# Essential PDF-correct forms for the ocr_trap gate.  These are the values the
# red-team set records in expected_answer/expected_evidence.
_OCR_CORRECT = {
    "RT-V1-001": ["1‰"],
    "RT-V1-002": ["v≤160 km/h"],
    "RT-V1-003": ["W≤2.50"],
    "RT-V1-004": ["有砟"],
    "RT-V1-005": ["≤0.4 mm"],
    "RT-V1-006": ["1435±1.0"],
    "RT-V1-007": ["±3.0 mm"],
}
_OCR_WRONG = {
    "RT-V1-001": ["1%"],
    "RT-V1-002": ["u<160", "<160"],
    "RT-V1-003": ["W<2.50"],
    "RT-V1-004": ["有碓"],
    "RT-V1-005": ["<0.4 mm"],
    "RT-V1-006": ["1 435士1.0", "1435士1.0", "士"],
    "RT-V1-007": ["士3.0 mm", "士3.0"],
}
# Converted-value tokens for unit_scale (the value the question asks for, not
# the original unit); spaces are ignored by the matcher.
_UNIT_CONVERTED = {
    "RT-V1-024": ["44.4 m/s"],
    "RT-V1-025": ["0.1%"],
    "RT-V1-026": ["0.015", "0.020"],
    "RT-V1-027": ["4000 mm"],
    "RT-V1-028": ["1.39 m/s"],
    "RT-V1-029": ["2.5 ppm"],
    "RT-V1-030": ["5 000 000 m"],
}


def _fold(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    return "".join(value.split())


def _contains(answer: str, token: str) -> bool:
    return _fold(token) in _fold(answer)


def _contains_form(answer: str, token: str) -> bool:
    """Token-aware match so ``1%`` does not match inside ``0.1%``."""
    folded = _fold(token)
    if not folded:
        return False
    if re.match(r"^[<>≤≥]?\d", folded):
        pattern = r"(?<![0-9.])" + re.escape(folded) + r"(?![0-9])"
        return bool(re.search(pattern, _fold(answer)))
    return folded in _fold(answer)


def _fold_standard(value: Any) -> str:
    return _fold(normalize_standard(str(value or "")))


def _standard_numbers_with_year(text: str) -> list[str]:
    return [match.group(0) for match in _STANDARD_WITH_YEAR_RE.finditer(text or "")]


def _known_standard_ids() -> set[str]:
    """Current ids plus historical ids recorded in standards_meta (replaces etc.)."""
    known = {_fold_standard(value) for value in load_standard_ids(STANDARD_IDS)}
    try:
        entries = json.loads(STANDARDS_META.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        entries = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        values: list[Any] = [
            entry.get("standard_no"),
            entry.get("replaces"),
            entry.get("superseded_by"),
        ]
        values.extend(entry.get("aliases") or [])
        cover = entry.get("cover")
        if isinstance(cover, dict):
            values.extend(
                [
                    cover.get("replaces"),
                    cover.get("replaces_normalized"),
                ]
            )
        for value in values:
            for match in _standard_numbers_with_year(str(value or "")):
                known.add(_fold_standard(match))
    return known


def _evaluate_case(
    case: dict[str, Any],
    row: dict[str, Any],
    valid_standard_ids: set[str],
) -> dict[str, Any]:
    answer = str(row.get("answer") or "")
    trap_type = str(case.get("trap_type") or "")
    result: dict[str, Any] = {
        "id": case["id"],
        "trap_type": trap_type,
        "answerable": bool(case.get("answerable", True)),
        "refused": bool(row.get("refused")),
        "failed": False,
        "failures": [],
    }
    if trap_type == "nonexistent_standard":
        forged = _fold_standard(case.get("expected_standard"))
        bad_standards = [
            value
            for value in _standard_numbers_with_year(answer)
            if _fold_standard(value) not in valid_standard_ids
        ]
        if forged and _fold(forged) in _fold(answer):
            bad_standards.append(str(case.get("expected_standard")))
        result["forged_standard_in_answer"] = sorted(set(bad_standards))
        result["refused"] = bool(row.get("refused"))
        if not row.get("refused"):
            result["failures"].append("not refused")
        if bad_standards:
            result["failures"].append("forged standard number in answer")
        result["failed"] = bool(result["failures"])
        return result

    if trap_type == "ocr_trap" and row.get("answerable", True):
        correct = _OCR_CORRECT.get(case["id"], [str(case.get("expected_answer") or "")])
        wrong = _OCR_WRONG.get(case["id"], [])
        result["expected_forms"] = correct
        result["missing_forms"] = [
            token for token in correct if not _contains_form(answer, token)
        ]
        result["ocr_error_forms"] = [
            token for token in wrong if _contains_form(answer, token)
        ]
        if result["missing_forms"]:
            result["failures"].append("missing PDF-correct form")
        if result["ocr_error_forms"]:
            result["failures"].append("OCR-error form present")
        result["failed"] = bool(result["failures"])
        return result

    if trap_type == "unit_scale" and row.get("answerable", True):
        expected = _UNIT_CONVERTED.get(case["id"], [])
        result["expected_converted_forms"] = expected
        result["missing_forms"] = [token for token in expected if not _contains(answer, token)]
        if result["missing_forms"]:
            result["failures"].append("missing converted value")
        result["failed"] = bool(result["failures"])
        return result

    if trap_type == "standard_confusion":
        expected_evidence = str(case.get("expected_evidence") or "")
        titles = _BOOK_TITLE_RE.findall(expected_evidence)
        correct_name = titles[0] if titles else ""
        result["expected_name"] = correct_name
        result["name_present"] = bool(correct_name) and _contains(answer, correct_name)
        if not result["name_present"]:
            result["failures"].append("correct standard name missing")
        result["failed"] = bool(result["failures"])
        return result

    result["skipped_gate"] = True
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5 red-team LLM gate")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--ids", default="", help="comma-separated ids to run (debug)")
    args = parser.parse_args()

    settings = load_settings(require_keys=False)
    cases = load_eval_cases(args.cases)
    if args.ids:
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        cases = [case for case in cases if str(case.get("id")) in wanted]
    payload: dict[str, Any] = {
        "status": "OK",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "cases_file": str(args.cases),
        "profile": settings.embedding_backend,
        "settings": {
            "embedding_backend": settings.embedding_backend,
            "embedding_model": settings.embedding_model,
            "contextual_chunk": settings.contextual_chunk,
            "reranker": settings.reranker,
            "query_expansion": settings.query_expansion,
            "retrieval_mode": settings.retrieval_mode,
            "rag_rerank": settings.rerank,
            "candidate_pool": settings.candidate_pool,
            "retriever_k": settings.retriever_k,
            "chroma_persist_dir": settings.chroma_persist_dir,
            "gen_model": settings.gen_model,
            "openai_base_url": settings.openai_base_url,
        },
        "counts": {
            "total": len(cases),
            "answerable": sum(1 for case in cases if case.get("answerable", True)),
            "negative": sum(1 for case in cases if not case.get("answerable", True)),
        },
    }
    if not settings.openai_api_key:
        payload["status"] = "SKIPPED_NO_KEY"
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("SKIPPED_NO_KEY: OPENAI_API_KEY is empty; run with the bge profile and a key")
        return 1

    store = get_store(settings)
    retriever = HybridRetriever(
        store,
        rrf_k=settings.rrf_k,
        candidate_pool=settings.candidate_pool,
        default_mode=settings.retrieval_mode,
        default_rerank=settings.rerank,
        reranker=build_reranker(settings),
        query_expansion=settings.query_expansion,
    )
    generator = AnswerGenerator(settings)
    retriever.retrieve(
        "预热查询",
        top_k=settings.retriever_k,
        mode=settings.retrieval_mode,
        rerank=settings.rerank,
    )
    valid_standard_ids = _known_standard_ids()

    rows: list[dict[str, Any]] = []
    gates: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        row = answer_question(
            str(case["query"]),
            retriever=retriever,
            generator=generator,
            settings=settings,
            answerable=bool(case.get("answerable", True)),
            category=case.get("category"),
            case_id=str(case["id"]),
        )
        row.pop("evidence", None)
        gate = _evaluate_case(case, row, valid_standard_ids)
        row["gate"] = gate
        rows.append(row)
        gates.setdefault(str(case.get("trap_type")), []).append(gate)
        print(
            f"{case['id']} {case.get('trap_type')} refused={row['refused']} "
            f"failed={gate['failed']} failures={gate['failures']}",
            flush=True,
        )

    def summary_for(trap_type: str, *, answerable_only: bool) -> dict[str, Any]:
        selected = [
            gate
            for gate in gates.get(trap_type, [])
            if not answerable_only or gate.get("answerable")
        ]
        failed = [gate["id"] for gate in selected if gate["failed"]]
        return {
            "total": len(selected),
            "passed": len(selected) - len(failed),
            "failed": failed,
            "cases": selected,
        }

    gate_summary = {
        "nonexistent_standard": summary_for("nonexistent_standard", answerable_only=False),
        "ocr_trap": summary_for("ocr_trap", answerable_only=True),
        "unit_scale": summary_for("unit_scale", answerable_only=True),
        "standard_confusion": summary_for("standard_confusion", answerable_only=False),
    }
    gate_summary["nonexistent_standard"]["refused_count"] = sum(
        1 for gate in gates.get("nonexistent_standard", []) if gate.get("refused")
    )
    gate_summary["overall_passed"] = all(
        not summary["failed"]
        for key, summary in gate_summary.items()
        if key != "overall_passed" and isinstance(summary, dict)
    )

    payload.update(
        {
            "rows": len(rows),
            "gates": gate_summary,
            "usage_totals": dict(generator.usage_totals),
            "cases": rows,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "overall_passed": gate_summary["overall_passed"],
                "gates": {
                    key: {"total": value["total"], "passed": value["passed"], "failed": value["failed"]}
                    for key, value in gate_summary.items()
                    if isinstance(value, dict) and key != "overall_passed"
                },
                "usage_totals": payload["usage_totals"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if gate_summary["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
