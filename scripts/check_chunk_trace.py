"""Verify stored chunk page provenance and record a random 50-chunk sample."""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
OFFICIAL = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards\markdown")
sys.path.insert(0, str(ROOT))

from src.config import load_settings
from src.rag.store import get_store

PAGE_RE = re.compile(r"<!-- page:(\d+) -->")


def compact(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def pages(path: Path) -> dict[int, str]:
    text = path.read_text(encoding="utf-8")
    matches = list(PAGE_RE.finditer(text))
    result: dict[int, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        result[int(match.group(1))] = text[match.end() : end]
    return result


store = get_store(load_settings(require_keys=False))
records = store.all_chunks(include_aux=True)
checks = []
failures = []
for record in records:
    tier = str(record.metadata.get("tier") or "")
    if tier == "D":
        if record.metadata.get("usable_as_evidence") is not False:
            failures.append({"id": record.chunk_id, "reason": "D chunk not marked unusable"})
        continue
    source_file = str(record.metadata.get("source_file") or "")
    candidates = [OFFICIAL / source_file, OFFICIAL / Path(source_file).name]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        failures.append({"id": record.chunk_id, "reason": f"source not found: {source_file}"})
        continue
    page_map = pages(path)
    page = record.metadata.get("page_start")
    if page not in page_map:
        failures.append({"id": record.chunk_id, "reason": f"page {page} missing"})
        continue
    if compact(record.content) not in compact(page_map[page]):
        failures.append(
            {"id": record.chunk_id, "reason": f"content not traceable to {source_file} p{page}"}
        )
    checks.append(record.chunk_id)

random.seed(20261216)
a_records = [
    record for record in records if record.metadata.get("tier") == "A"
]
sample = random.sample(a_records, min(50, len(a_records)))
sample_rows = []
for record in sample:
    source_file = str(record.metadata.get("source_file") or "")
    path = OFFICIAL / source_file
    traceable = False
    if path.exists():
        page_map = pages(path)
        page = record.metadata.get("page_start")
        traceable = page in page_map and compact(record.content) in compact(page_map[page])
    sample_rows.append(
        {
            "chunk_id": record.chunk_id,
            "standard_no": record.metadata.get("standard_no"),
            "clause": record.metadata.get("clause"),
            "page_start": record.metadata.get("page_start"),
            "page_end": record.metadata.get("page_end"),
            "source_file": source_file,
            "traceable": traceable,
        }
    )

payload = {
    "corpus_version": "2026.12.16-1",
    "total_chunks_checked": len(records),
    "official_chunks_checked": len(checks),
    "trace_failures": failures,
    "random_50_seed": 20261216,
    "random_50_checked": len(sample_rows),
    "random_50_traceable": sum(1 for row in sample_rows if row["traceable"]),
    "random_50": sample_rows,
}
(ROOT / "docs" / "phase1_chunk_trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(
    f"checked={len(checks)} failures={len(failures)} "
    f"random50={payload['random_50_traceable']}/{payload['random_50_checked']}"
)
for failure in failures[:10]:
    print("FAIL", failure)
