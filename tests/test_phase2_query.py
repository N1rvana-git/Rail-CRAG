"""Tests for glossary, aliases provenance and standard-number disambiguation."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.config import load_settings
from src.rag.evaluation import evaluate, load_eval_cases
from src.rag.query_understanding import (
    detect_standard_references,
    standard_affinity,
)
from src.rag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "data" / "glossary.json"
ALIASES = ROOT / "data" / "aliases.json"
EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"


class GlossaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.glossary = json.loads(GLOSSARY.read_text(encoding="utf-8"))

    def test_glossary_has_entries_from_multiple_standards(self) -> None:
        entries = self.glossary["entries"]
        self.assertGreaterEqual(len(entries), 20)
        self.assertGreaterEqual(len({entry["standard_no"] for entry in entries}), 5)

    def test_every_term_has_source_clause_page_and_definition(self) -> None:
        for entry in self.glossary["entries"]:
            with self.subTest(term=entry["term"]):
                self.assertTrue(entry["term"])
                self.assertTrue(entry["definition"])
                self.assertIn(entry["standard_no"], entry["source"])
                self.assertIn(entry["clause"], entry["source"])
                self.assertIn(f"第{entry['page']}页", entry["source"])

    def test_expected_terms_exist(self) -> None:
        terms = {entry["term"] for entry in self.glossary["entries"]}
        self.assertTrue(
            {"机车车辆限界", "建筑限界", "轮轴横向力", "电容枕"}.issubset(terms)
        )


class AliasProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.aliases = json.loads(ALIASES.read_text(encoding="utf-8"))

    def test_param_synonyms_are_only_glossary_or_manual_with_basis(self) -> None:
        synonyms = self.aliases["param_synonyms"]
        self.assertTrue(synonyms)
        for entry in synonyms:
            with self.subTest(canonical=entry["canonical"]):
                self.assertIn(entry["source"], {"glossary", "manual"})
                self.assertTrue(entry.get("basis"))
                self.assertTrue(entry.get("variants"))

    def test_glossary_entries_point_to_glossary_file(self) -> None:
        for entry in self.aliases["param_synonyms"]:
            if entry["source"] != "glossary":
                continue
            with self.subTest(canonical=entry["canonical"]):
                self.assertIn("standard_no", entry)
                self.assertIn("clause", entry)
                self.assertIn("page", entry)


class DisambiguationTests(unittest.TestCase):
    def test_gb_146_2_is_recognized_as_part_specific(self) -> None:
        refs = detect_standard_references("GB 146.2-2020 的 ICS 分类号是多少？")
        self.assertEqual([ref.canonical for ref in refs], ["GB 146.2-2020"])
        self.assertTrue(refs[0].part_specific)

    def test_railway_signal_title_maps_to_tb_10007(self) -> None:
        refs = detect_standard_references(
            "2024年第12批《铁路信号设计规范》局部修订新增第6.1.8条"
        )
        self.assertIn("TB 10007-2017", [ref.canonical for ref in refs])

    def test_same_family_other_part_is_downweighted(self) -> None:
        refs = detect_standard_references("GB 146.2-2020 的 ICS 分类号")
        factor, reason = standard_affinity(refs, "GB 146.1-2020")
        self.assertLess(factor, 1.0)
        self.assertEqual(reason, "same_family_other_part")
        exact, exact_reason = standard_affinity(refs, "GB 146.2-2020")
        self.assertGreater(exact, 1.0)
        self.assertEqual(exact_reason, "exact")

    def test_title_detected_other_prefix_is_downweighted(self) -> None:
        refs = detect_standard_references("《铁路信号设计规范》")
        factor, reason = standard_affinity(refs, "TB 10006-2016")
        self.assertLess(factor, 1.0)
        self.assertEqual(reason, "title_other_same_prefix")

    def test_regression_cases_hit_if_index_is_present(self) -> None:
        settings = load_settings(require_keys=False)
        if not Path(settings.chroma_persist_dir).exists():
            self.skipTest("index is not built")
        from src.rag.store import get_store

        store = get_store(settings)
        if store.count() == 0:
            self.skipTest("index is empty")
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
            if case["id"] in {"E-V2-010", "E-V2-094"}
        ]
        report = evaluate(
            retriever,
            cases,
            name="disambiguation-regression",
            top_k=5,
            mode="hybrid",
            rerank=settings.rerank,
            strict=True,
        )
        self.assertEqual(report.hit_rate, 1.0, report.failures)


if __name__ == "__main__":
    unittest.main()
