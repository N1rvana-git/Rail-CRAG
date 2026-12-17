"""Tests for Phase-3 controlled query expansion."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from src.rag.query_understanding import (
    _has_standard_or_clause_basis,
    expand_query_terms,
)
from src.rag.retriever import HybridRetriever
from src.rag.store import ChunkRecord
from tests.support import FakeStore

ALIASES = Path(__file__).resolve().parents[1] / "data" / "aliases.json"


class Phase3AliasTests(unittest.TestCase):
    def test_standard_gauge_paraphrase_expands(self) -> None:
        self.assertIn(
            "标准轨距",
            expand_query_terms("铁路上两条钢轨内侧的标准间距是多少？"),
        )

    def test_guide_angle_paraphrase_expands(self) -> None:
        self.assertIn(
            "导向角",
            expand_query_terms("护轨两头的过渡斜面通常要求在多少度范围内？"),
        )

    def test_cut_length_paraphrase_expands(self) -> None:
        self.assertIn(
            "定尺长度",
            expand_query_terms(
                "每米三十八或四十三公斤的那种铁轨，出厂时一根通常截成哪两档长度？"
            ),
        )

    def test_rolling_compression_ratio_paraphrase_expands(self) -> None:
        self.assertIn(
            "轧制压缩比",
            expand_query_terms("把钢坯轧成铁轨时，变形程度至少要做到多少？"),
        )


class ExpansionGuardTests(unittest.TestCase):
    def test_numeric_standard_id_disables_expansion(self) -> None:
        self.assertEqual(
            expand_query_terms("GB 146.1-2020 两条钢轨内侧的标准间距是多少？"),
            [],
        )

    def test_standard_number_without_year_disables_expansion(self) -> None:
        self.assertEqual(
            expand_query_terms("TB 10621 最小曲线半径是多少？"),
            [],
        )

    def test_glossary_sourced_entry_is_not_used_for_expansion(self) -> None:
        self.assertEqual(expand_query_terms("maximum operating speed"), [])

    def test_canonical_already_in_query_is_not_duplicated(self) -> None:
        self.assertEqual(
            expand_query_terms("标准轨距和两条钢轨内侧"), []
        )

    def test_short_ascii_alias_does_not_fire_inside_km_h(self) -> None:
        terms = expand_query_terms(
            "运营速度200 km/h以下时，60 kg/m钢轨的轨头宽度允许偏差是多少？"
        )
        self.assertNotIn("钢轨高度", terms)

    def test_standalone_ascii_alias_still_matches(self) -> None:
        self.assertIn("钢轨高度", expand_query_terms("H的取值是多少？"))

    def test_manual_alias_requires_a_standard_or_clause_basis(self) -> None:
        self.assertTrue(_has_standard_or_clause_basis("依据 GB/T 2585-2021 6.3.1（第8页）"))
        self.assertTrue(_has_standard_or_clause_basis("第3章"))
        self.assertFalse(_has_standard_or_clause_basis(""))
        self.assertFalse(_has_standard_or_clause_basis("人工维护，无出处"))

    def test_four_new_aliases_have_manual_source_and_basis(self) -> None:
        payload = json.loads(ALIASES.read_text(encoding="utf-8"))
        synonyms = payload["param_synonyms"]
        for canonical in ("标准轨距", "导向角", "定尺长度", "轧制压缩比"):
            with self.subTest(canonical=canonical):
                entries = [
                    entry
                    for entry in synonyms
                    if entry.get("canonical") == canonical
                    and entry.get("source") == "manual"
                ]
                self.assertTrue(entries)
                self.assertTrue(any(entry.get("basis") for entry in entries))
                self.assertTrue(
                    any(
                        entry.get("standard_no") and entry.get("clause")
                        for entry in entries
                    )
                )


class ExpansionWiringTests(unittest.TestCase):
    def _corpus(self):
        return [
            ChunkRecord(
                "a",
                "标准轨距铁路 1 435 mm",
                {"standard_no": "GB 146.1-2020", "chunk_type": "text"},
            )
        ]

    def test_expanded_text_is_used_by_bm25_and_vector_legs(self) -> None:
        store = FakeStore(self._corpus(), vector_order=["a"])
        store.vector_search = mock.MagicMock(wraps=store.vector_search)
        retriever = HybridRetriever(
            store,
            candidate_pool=5,
            default_rerank=False,
            query_expansion=True,
        )
        with mock.patch("src.rag.retriever.bm25_rank", return_value=[]) as bm25:
            retriever.retrieve("两条钢轨内侧的标准间距是多少？", top_k=1, mode="hybrid")
        bm25_query = bm25.call_args.args[0]
        vector_query = store.vector_search.call_args.args[0]
        for query in (bm25_query, vector_query):
            self.assertIn("两条钢轨内侧", query)
            self.assertIn("标准轨距", query)

    def test_switch_off_preserves_the_original_query(self) -> None:
        store = FakeStore(self._corpus(), vector_order=["a"])
        store.vector_search = mock.MagicMock(wraps=store.vector_search)
        retriever = HybridRetriever(
            store,
            candidate_pool=5,
            default_rerank=False,
            query_expansion=False,
        )
        with mock.patch("src.rag.retriever.bm25_rank", return_value=[]) as bm25:
            retriever.retrieve("两条钢轨内侧的标准间距是多少？", top_k=1, mode="hybrid")
        self.assertEqual(
            bm25.call_args.args[0], "两条钢轨内侧的标准间距是多少？"
        )
        self.assertEqual(
            store.vector_search.call_args.args[0],
            "两条钢轨内侧的标准间距是多少？",
        )


if __name__ == "__main__":
    unittest.main()
