"""Tests for the Phase-2 cover metadata and cover chunks (T4)."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from src.config import load_settings
from src.ingestion.pipeline import StandardCorpusIngestor
from src.rag.evaluation import evaluate, load_eval_cases
from src.rag.retriever import HybridRetriever
from src.rag.store import TieredCorpusStore
from tests.support import make_settings

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "standards_meta.json"
COVER = ROOT / "data" / "standards_cover.json"
EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
CORPUS = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards\markdown")
A_STANDARDS = {
    "GB 146.1-2020",
    "GB 146.2-2020",
    "GB/T 5599-2019",
    "GB/T 2585-2021",
    "GB/T 16904.1-2006",
    "GB/T 16904.2-2025",
    "GB/T 37330-2019",
    "GB/T 37439-2019",
}


class CoverFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        entries = json.loads(META.read_text(encoding="utf-8"))
        cls.covers = {
            entry["standard_no"]: entry.get("cover")
            for entry in entries
            if entry.get("standard_no") in A_STANDARDS
        }

    def test_all_eight_covers_are_present(self) -> None:
        self.assertEqual(set(self.covers), A_STANDARDS)

    def test_required_cover_fields(self) -> None:
        required = {
            "title_zh",
            "title_en",
            "ics",
            "publish_date",
            "implement_date",
            "replaces",
            "issuers",
            "verified",
        }
        for standard_no, cover in self.covers.items():
            with self.subTest(standard=standard_no):
                self.assertTrue(required.issubset(cover or {}))
                self.assertTrue(cover["verified"])
                self.assertTrue(cover["title_zh"])
                self.assertTrue(cover["title_en"])
                self.assertTrue(cover["issuers"])
                self.assertIsInstance(cover["ics"], list)
                self.assertGreaterEqual(len(cover["ics"]), 1)

    def test_dates_are_iso(self) -> None:
        iso = re.compile(r"^\d{4}-\d{2}-\d{2}$")
        for standard_no, cover in self.covers.items():
            with self.subTest(standard=standard_no):
                self.assertRegex(cover["publish_date"], iso)
                self.assertRegex(cover["implement_date"], iso)

    def test_gb_t_2585_has_two_ics_values(self) -> None:
        self.assertEqual(self.covers["GB/T 2585-2021"]["ics"], ["77.140.60", "45.080"])

    def test_gb_t_16904_1_uses_legacy_issuers(self) -> None:
        self.assertEqual(
            self.covers["GB/T 16904.1-2006"]["issuers"],
            ["中华人民共和国国家质量监督检验检疫总局", "中国国家标准化管理委员会"],
        )

    def test_cover_files_are_recorded(self) -> None:
        payload = json.loads(COVER.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["covers"]), 8)
        self.assertEqual({item["standard_no"] for item in payload["covers"]}, A_STANDARDS)


class CoverChunkTests(unittest.TestCase):
    @unittest.skipUnless(CORPUS.exists(), "official corpus is not available")
    def test_cover_chunks_are_generated_with_seven_fields(self) -> None:
        settings = make_settings(chroma_persist_dir=tempfile.mkdtemp())
        store = TieredCorpusStore(settings)
        ingestor = StandardCorpusIngestor(
            store,
            corpus_version="test-cover",
            standards_meta_path=str(META),
        )
        cover_chunks = []
        for path in sorted(CORPUS.glob("*.md")):
            chunks, _ = ingestor.parse_file(
                str(path), tier="A", corpus_version="test-cover"
            )
            cover_chunks.extend(
                chunk for chunk in chunks if chunk.metadata.get("chunk_type") == "cover"
            )
        self.assertEqual(len(cover_chunks), 8)
        for chunk in cover_chunks:
            with self.subTest(standard=chunk.metadata.get("standard_no")):
                self.assertEqual(chunk.metadata.get("page_start"), 1)
                fields = chunk.content.split("｜")
                self.assertEqual(len(fields), 7)
                self.assertEqual(fields[0], chunk.metadata["standard_no"])
                self.assertTrue(fields[2])
                self.assertTrue(fields[3].startswith("ICS"))
                self.assertRegex(fields[4], r"^\d{4}-\d{2}-\d{2}$")
                self.assertRegex(fields[5], r"^\d{4}-\d{2}-\d{2}$")


class StandardLookupAcceptanceTests(unittest.TestCase):
    @unittest.skipUnless(CORPUS.exists(), "official corpus is not available")
    def test_standard_lookup_hit_rate_at_5_at_least_95_percent(self) -> None:
        settings = make_settings(chroma_persist_dir=tempfile.mkdtemp())
        store = TieredCorpusStore(settings)
        ingestor = StandardCorpusIngestor(
            store,
            corpus_version="test-standard-lookup",
            standards_meta_path=str(META),
        )
        ingestor.ingest_files(
            [str(path) for path in sorted(CORPUS.glob("*.md"))],
            tier="A",
            corpus_version="test-standard-lookup",
        )
        retriever = HybridRetriever(
            store,
            rrf_k=settings.rrf_k,
            candidate_pool=settings.candidate_pool,
            default_mode=settings.retrieval_mode,
            default_rerank=settings.rerank,
        )
        cases = [
            case
            for case in load_eval_cases(EVAL)
            if case.get("category") == "standard_lookup" and case.get("answerable")
        ]
        self.assertEqual(len(cases), 12)
        report = evaluate(
            retriever,
            cases,
            name="standard_lookup",
            top_k=5,
            mode="hybrid",
            rerank=settings.rerank,
            strict=True,
        )
        self.assertGreaterEqual(report.hit_rate, 0.95, report.failures)


if __name__ == "__main__":
    unittest.main()
