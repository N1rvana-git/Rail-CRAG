"""Compute a deterministic directory-level SHA256 for a model directory.

Algorithm (written into ``data/models_manifest.json`` as well):

1. Enumerate every regular file below the directory recursively.
2. Sort the files by their POSIX relative path (Unicode code-point order).
3. Compute each file's SHA256 by streaming its raw bytes.
4. Build one UTF-8 line per file as ``"<file_sha256>  <relative_path>\\n"``.
5. The directory SHA256 is the SHA256 of all those lines concatenated in the
   sorted order.  Empty directories are ignored and symlinks are not followed.
6. The same algorithm is used for every model, so a manifest entry can be
   re-verified with::

       python scripts/hash_dir.py models/bge-small-zh-v1.5

Usage::

    python scripts/hash_dir.py <directory> [--json <output.json>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

ALGORITHM = (
    "SHA256 over UTF-8 lines '<file_sha256>  <posix_relative_path>\\n' "
    "sorted by relative path; files hashed by streaming raw bytes; "
    "empty directories ignored; symlinks not followed"
)


def _iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for base, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in filenames:
            path = Path(base) / name
            if path.is_symlink() or not path.is_file():
                continue
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_directory(directory: str | Path) -> dict[str, Any]:
    """Return the directory digest and the per-file detail used to compute it."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    files = _iter_files(root)
    digest = hashlib.sha256()
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        file_sha = _sha256_file(path)
        size = path.stat().st_size
        total_bytes += size
        line = f"{file_sha}  {relative}\n".encode("utf-8")
        digest.update(line)
        entries.append(
            {"path": relative, "size": size, "sha256": file_sha}
        )
    return {
        "directory": root.as_posix(),
        "algorithm": ALGORITHM,
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "sha256": digest.hexdigest(),
        "files": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Hash a directory deterministically")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", type=Path, default=None, help="also write the result")
    args = parser.parse_args()
    result = hash_directory(args.directory)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
