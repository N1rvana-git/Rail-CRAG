import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument(
    "--answers",
    type=Path,
    default=ROOT / "docs" / "phase4_answers_pre_version_grounding.jsonl",
)
parser.add_argument(
    "--output",
    type=Path,
    default=ROOT / "docs" / "phase4_t1_version_audit.json",
)
args = parser.parse_args()
answers = [json.loads(x) for x in args.answers.read_text(encoding="utf-8").splitlines() if x.strip()]
cases = {c["id"]: c for c in (json.loads(x) for x in (ROOT / "tests" / "data" / "eval_v2.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
meta = {e["standard_no"]: e for e in json.loads((ROOT / "data" / "standards_meta.json").read_text(encoding="utf-8")) if e.get("standard_no")}


def norm(text: str) -> str:
    value = str(text or "")
    for dash in "—–−－":
        value = value.replace(dash, "-")
    return "".join(value.split())


rows = []
for row in answers:
    if not row.get("answerable"):
        continue
    case = cases.get(row["question_id"], {})
    std = case.get("expected_standard")
    expected = meta.get(std, {}) if std else {}
    text = row.get("answer") or ""
    m = re.search(r"【版本状态】(.*?)(?=\n【|$)", text, re.S)
    stated = (m.group(1).strip() if m else "")
    exp = ""
    if expected:
        exp = f"{expected.get('status') or '未知'}｜{expected.get('implement_date') or '未知'} 实施｜代替 {expected.get('replaces') or '无'}"
    rows.append({
        "question_id": row["question_id"],
        "expected_standard": std,
        "stated_version": stated,
        "expected_version": exp,
        "match": bool(exp) and norm(stated) == norm(exp),
        "top5_has_cover": any(x.get("chunk_type") == "cover" for x in row.get("top5") or []),
    })
summary = {
    "answerable_rows": len(rows),
    "rows_with_expected_meta": sum(1 for r in rows if r["expected_version"]),
    "version_mismatch_count": sum(1 for r in rows if r["expected_version"] and not r["match"]),
    "version_mismatch_rate": round(sum(1 for r in rows if r["expected_version"] and not r["match"]) / max(1, sum(1 for r in rows if r["expected_version"])), 4),
    "rows_top5_has_cover": sum(1 for r in rows if r["top5_has_cover"]),
    "mismatches_sample": [r for r in rows if r["expected_version"] and not r["match"]][:10],
}
args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: summary[k] for k in ["answerable_rows", "rows_with_expected_meta", "version_mismatch_count", "version_mismatch_rate", "rows_top5_has_cover"]}, ensure_ascii=False))
