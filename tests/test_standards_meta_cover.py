"""Phase 5 T0-R3: standards_meta cover fields must match pages 1-2 text.

For every tier-A entry in ``data/standards_meta.json`` the ``status``,
``implement_date`` and ``replaces`` values must appear verbatim in the first
two pages of the corresponding official Markdown transcription.  The document
header (front matter before the first ``<!-- page:N -->`` anchor) is part of
page 1 for this check, because that is where the transcription records the
status.  Dash variants and whitespace are ignored so that an OCR transcription
using an em dash still counts as a match.
"""
from __future__ import annotations

import json
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "standards_meta.json"
MANIFEST = ROOT / "data" / "corpus_manifest.json"
_DASHES = re.compile(r"[—–−\-－]")
_PAGE = re.compile(r"<!--\s*page:(\d+)\s*-->")


def _normalize(text: str) -> str:
    value = _DASHES.sub("", str(text or ""))
    return "".join(value.split()).lower()


def _first_pages(markdown: str, page_count: int = 2) -> str:
    """Return the document header plus the first ``page_count`` pages."""
    parts: list[str] = []
    current: int | None = None
    for line in markdown.splitlines():
        match = _PAGE.match(line.strip())
        if match:
            current = int(match.group(1))
            if current <= page_count:
                parts.append(line)
            continue
        if current is None or current <= page_count:
            parts.append(line)
    return "\n".join(parts)


def _find_corpus_file(standard_no: str, manifest: dict[str, dict]) -> Path | None:
    entry = manifest.get(standard_no) or {}
    path = entry.get("path")
    if path and Path(path).exists():
        return Path(path)
    corpus_dir = os.getenv("CORPUS_DIR")
    if corpus_dir:
        for candidate in Path(corpus_dir).rglob("*.md"):
            if candidate.stem.replace("-", "").replace(" ", "") in standard_no.replace(
                "-", ""
            ).replace(" ", "").replace("/", ""):
                return candidate
    return None


class StandardsMetaCoverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        meta = json.loads(META.read_text(encoding="utf-8"))
        manifest_entries = json.loads(MANIFEST.read_text(encoding="utf-8")).get(
            "files", []
        )
        manifest = {
            str(item.get("standard_no")): item for item in manifest_entries
            if item.get("standard_no") and item.get("path")
        }
        cls.entries = [
            entry
            for entry in meta
            if entry.get("standard_no")
            and str(entry.get("corpus_tier") or "").upper() == "A"
        ]
        cls.files: dict[str, Path] = {}
        cls.missing: list[str] = []
        for entry in cls.entries:
            standard_no = str(entry["standard_no"])
            path = _find_corpus_file(standard_no, manifest)
            if path is None:
                cls.missing.append(standard_no)
            else:
                cls.files[standard_no] = path

    def test_eight_a_tier_standards_exist_in_meta(self) -> None:
        self.assertEqual(len(self.entries), 8, "standards_meta should contain 8 A-tier standards")

    def test_cover_fields_are_present_in_first_two_pages(self) -> None:
        if self.missing:
            self.skipTest(
                "official corpus markdown not available for: " + ", ".join(self.missing)
            )
        for entry in self.entries:
            standard_no = str(entry["standard_no"])
            path = self.files[standard_no]
            text = _normalize(_first_pages(path.read_text(encoding="utf-8")))
            with self.subTest(standard_no=standard_no, field="status"):
                self.assertIn(_normalize(str(entry.get("status") or "")), text)
            with self.subTest(standard_no=standard_no, field="implement_date"):
                self.assertIn(_normalize(str(entry.get("implement_date") or "")), text)
            replaces = entry.get("replaces")
            if replaces:
                with self.subTest(standard_no=standard_no, field="replaces"):
                    self.assertIn(_normalize(str(replaces)), text)


if __name__ == "__main__":
    unittest.main()
