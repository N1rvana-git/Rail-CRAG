"""Tests for the Phase-2 clause tree and chunk structure metadata."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.config import load_settings
from src.ingestion.pipeline import StandardCorpusIngestor
from src.rag.retriever import HybridRetriever
from src.rag.store import ChunkRecord, TieredCorpusStore
from src.rag.structure import (
    clause_components,
    parent_context_from_metadata,
    parent_context_for_path,
)
from tests.support import FakeStore, make_settings

ROOT = Path(__file__).resolve().parents[1]
TREES = ROOT / "data" / "clause_tree"
CORPUS = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards\markdown")
SAMPLE = ROOT / "docs" / "phase2_clause_sample30.json"

EXPECTED_STANDARDS = {
    "GB 146.1-2020",
    "GB 146.2-2020",
    "GB/T 5599-2019",
    "GB/T 2585-2021",
    "GB/T 16904.1-2006",
    "GB/T 16904.2-2025",
    "GB/T 37330-2019",
    "GB/T 37439-2019",
}
EXPECTED_CHAPTERS = {
    "GB 146.1-2020": 7,
    "GB 146.2-2020": 6,
    "GB/T 5599-2019": 11,
    "GB/T 2585-2021": 10,
    "GB/T 16904.1-2006": 5,
    "GB/T 16904.2-2025": 8,
    "GB/T 37330-2019": 7,
    "GB/T 37439-2019": 7,
}
REQUIRED_NODE = {
    "clause_no",
    "node_type",
    "title",
    "page_start",
    "page_end",
    "parent",
    "children",
    "depth",
    "depth_uncertain",
    "text_span",
    "own_text_span",
    "first_sentence",
}


class ClauseTreeAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.trees = {}
        for path in sorted(TREES.glob("GB*.json")):
            tree = json.loads(path.read_text(encoding="utf-8"))
            cls.trees[tree["standard_no"]] = tree

    def test_eight_trees_exist(self) -> None:
        self.assertEqual(set(self.trees), EXPECTED_STANDARDS)
        self.assertEqual(len(list(TREES.glob("GB*.json"))), 8)

    def test_chapters_match_official_skeleton(self) -> None:
        for standard_no, tree in self.trees.items():
            with self.subTest(standard=standard_no):
                chapters = [
                    node for node in tree["nodes"] if node["node_type"] == "chapter"
                ]
                self.assertEqual(len(chapters), EXPECTED_CHAPTERS[standard_no])

    def test_every_node_has_required_fields_and_parent_child_links(self) -> None:
        for standard_no, tree in self.trees.items():
            by_clause = {node["clause_no"]: node for node in tree["nodes"]}
            for node in tree["nodes"]:
                with self.subTest(standard=standard_no, clause=node["clause_no"]):
                    self.assertTrue(REQUIRED_NODE.issubset(node))
                    self.assertLessEqual(node["page_start"], node["page_end"])
                    self.assertEqual(len(node["text_span"]), 2)
                    self.assertEqual(len(node["own_text_span"]), 2)
                    self.assertLessEqual(
                        node["own_text_span"][0], node["own_text_span"][1]
                    )
                    if node["parent"]:
                        parent = by_clause.get(node["parent"])
                        self.assertIsNotNone(parent)
                        self.assertIn(node["clause_no"], parent["children"])
                    for child in node["children"]:
                        self.assertIn(child, by_clause)

    def test_every_clause_has_immediate_parent(self) -> None:
        for standard_no, tree in self.trees.items():
            for node in tree["nodes"]:
                if node["node_type"] != "clause":
                    continue
                parts = node["clause_no"].split(".")
                if len(parts) < 2:
                    continue
                expected = ".".join(parts[:-1])
                with self.subTest(standard=standard_no, clause=node["clause_no"]):
                    self.assertEqual(node["parent"], expected)

    def test_four_level_clauses_are_present(self) -> None:
        deep = [
            node
            for tree in self.trees.values()
            for node in tree["nodes"]
            if node["node_type"] == "clause" and len(node["clause_no"].split(".")) >= 4
        ]
        self.assertGreaterEqual(len(deep), 30)
        self.assertTrue(any(node["clause_no"] == "10.1.1.3" for node in deep))

    def test_thirty_clause_sample_is_error_free(self) -> None:
        payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
        self.assertEqual(payload["sample_size"], 30)
        self.assertEqual(payload["errors"], 0)
        self.assertEqual(len(payload["items"]), 30)
        for item in payload["items"]:
            with self.subTest(clause=item["clause_no"], standard=item["standard_no"]):
                self.assertTrue(item["check_parent_prefix"])
                self.assertTrue(item["check_parent_children"])
                self.assertTrue(item["check_page_contained"])

    def test_parent_context_helper_uses_verbatim_parent_sentence(self) -> None:
        tree = self.trees["GB/T 5599-2019"]
        context = parent_context_for_path(tree, ["10", "10.1", "10.1.1", "10.1.1.3"])
        self.assertTrue(context)
        self.assertLessEqual(len(context), 200)
        metadata = {"parent_title": "脱轨系数评定", "parent_first_sentence": "脱轨系数评定限值见表4。"}
        self.assertEqual(
            parent_context_from_metadata(metadata),
            "脱轨系数评定限值见表4。",
        )

    def test_clause_components(self) -> None:
        self.assertEqual(
            clause_components("10.1.1.3"), ["10", "10.1", "10.1.1", "10.1.1.3"]
        )


class StructureChunkTests(unittest.TestCase):
    def test_retriever_returns_parent_context(self) -> None:
        chunk = ChunkRecord(
            chunk_id="c1",
            content="脱轨系数评定限值见表4。",
            metadata={
                "source": "rail.md",
                "path": "规范 > 10 评定 > 10.1.1 脱轨系数",
                "parent_title": "10.1.1 脱轨系数评定",
                "parent_first_sentence": "脱轨系数评定限值见表4。",
            },
        )
        retriever = HybridRetriever(
            FakeStore([chunk], vector_order=["c1"]),
            default_mode="bm25",
            default_rerank=False,
        )
        results = retriever.retrieve("脱轨系数评定限值", top_k=1)
        self.assertTrue(results)
        self.assertEqual(
            results[0]["parent_context"],
            "10.1.1 脱轨系数评定｜脱轨系数评定限值见表4。",
        )

    @unittest.skipUnless(CORPUS.exists(), "official corpus is not available")
    def test_a_chunk_clause_path_coverage_at_least_70_percent(self) -> None:
        settings = make_settings(chroma_persist_dir=tempfile.mkdtemp())
        store = TieredCorpusStore(settings)
        ingestor = StandardCorpusIngestor(
            store,
            corpus_version="test-phase2",
            standards_meta_path=str(ROOT / "data" / "standards_meta.json"),
        )
        chunks = []
        for path in sorted(CORPUS.glob("*.md")):
            parsed, _failures = ingestor.parse_file(
                str(path), tier="A", corpus_version="test-phase2"
            )
            chunks.extend(parsed)
        self.assertTrue(chunks)
        nonempty = [
            chunk
            for chunk in chunks
            if chunk.metadata.get("clause_path") not in ("", "[]", None)
        ]
        self.assertGreaterEqual(len(nonempty) / len(chunks), 0.70)
        self.assertGreaterEqual(
            sum(1 for chunk in chunks if chunk.metadata.get("chunk_type") == "table"), 10
        )
        self.assertEqual(
            sum(1 for chunk in chunks if chunk.metadata.get("chunk_type") == "cover"), 8
        )
        four_level = [
            chunk
            for chunk in chunks
            if chunk.metadata.get("clause") == "10.1.1.3"
        ]
        self.assertTrue(four_level)
        self.assertTrue(all(chunk.metadata.get("parent_clause") == "10.1.1" for chunk in four_level))


class CoverAssetTests(unittest.TestCase):
    def test_all_eight_covers_have_required_fields(self) -> None:
        entries = json.loads((ROOT / "data" / "standards_meta.json").read_text(encoding="utf-8"))
        covers = {
            entry["standard_no"]: entry.get("cover")
            for entry in entries
            if entry.get("standard_no") in EXPECTED_STANDARDS
        }
        self.assertEqual(set(covers), EXPECTED_STANDARDS)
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
        for standard_no, cover in covers.items():
            with self.subTest(standard=standard_no):
                self.assertTrue(required.issubset(cover or {}))
                self.assertTrue(cover["verified"])
                self.assertTrue(cover["title_en"])
                self.assertTrue(cover["issuers"])

    def test_cover_metadata_is_persisted_separately(self) -> None:
        payload = json.loads((ROOT / "data" / "standards_cover.json").read_text(encoding="utf-8"))
        self.assertEqual(len(payload["covers"]), 8)


if __name__ == "__main__":
    unittest.main()
