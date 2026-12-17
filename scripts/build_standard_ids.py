"""Build ``data/standard_ids.json``: every standard identifier that may appear
as valid evidence in the tiered corpus (A/B/C) plus the verified metadata list.

The red-team gate uses this file to prove that a nonexistent standard number
(and any other out-of-corpus identifier) never appears in retrieval results.

Usage (offline)::

    $env:EMBEDDING_BACKEND = "hashing"
    $env:CHROMA_PERSIST_DIR = "./data/chroma"
    python scripts/build_standard_ids.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.rag.store import get_store  # noqa: E402

DEFAULT_OUTPUT = ROOT / "data" / "standard_ids.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build data/standard_ids.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--meta",
        type=Path,
        default=ROOT / "data" / "standards_meta.json",
    )
    args = parser.parse_args()

    ids: set[str] = set()
    if args.meta.exists():
        entries = json.loads(args.meta.read_text(encoding="utf-8"))
        for entry in entries:
            value = str(entry.get("standard_no") or "").strip()
            if value:
                ids.add(value)

    settings = load_settings(require_keys=False)
    store = get_store(settings)
    for record in store.all_chunks():
        value = str(record.metadata.get("standard_no") or "").strip()
        if value:
            ids.add(value)

    payload = sorted(ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "count": len(payload),
                "generated_at": datetime.now(timezone.utc)
                .replace(microsecond=0)
                .isoformat(),
                "source": "standards_meta.json + tiered A/B/C chunk metadata",
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
