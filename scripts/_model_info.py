from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.hash_dir import hash_directory


def param_count(safetensors_path: Path) -> int:
    with safetensors_path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length).decode("utf-8"))
    total = 0
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        shape = meta.get("shape") or []
        count = 1
        for dim in shape:
            count *= int(dim)
        total += count
    return total


for model in [
    "models/bge-small-zh-v1.5",
    "models/bge-reranker-base",
    "models/MinerU2.5",
]:
    root = ROOT / model
    result = hash_directory(root)
    st = root / "model.safetensors"
    params = param_count(st) if st.exists() else None
    print(
        json.dumps(
            {
                "model": model,
                "sha256": result["sha256"],
                "file_count": result["file_count"],
                "total_bytes": result["total_bytes"],
                "params": params,
            },
            ensure_ascii=False,
        )
    )
