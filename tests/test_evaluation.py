"""Tests for retrieval metrics."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from src.rag.evaluation import _is_hit, compare_modes, evaluate, load_eval_cases


class _FakeRetriever:
    """Returns a fixed ranking per query."""

    def __init__(self) -> None:
        self._rankings = {
            "hit-first": ["a", "b"],
            "hit-second": ["x", "a", "y"],
            "miss": ["x", "y"],
        }

    def retrieve(self, query: str, *, top_k: int = 5, mode: str = "hybrid", rerank: object = None):
        """Return the configured ranking as result dictionaries."""
        return [
            {"id": chunk_id, "content": "命中关键词" if chunk_id == "a" else "无关", "path": ""}
            for chunk_id in self._rankings[query][:top_k]
        ]


class EvaluateTests(unittest.TestCase):
    """Metric definitions must match the documented formulas."""

    def test_metrics_for_mixed_rankings(self) -> None:
        cases = [
            {"id": "1", "query": "hit-first", "expected_keywords": ["命中"]},
            {"id": "2", "query": "hit-second", "expected_keywords": ["命中"]},
            {"id": "3", "query": "miss", "expected_keywords": ["命中"]},
        ]
        report = evaluate(_FakeRetriever(), cases, name="test", top_k=5)
        self.assertAlmostEqual(report.hit_rate, 2 / 3)
        self.assertAlmostEqual(report.mrr, (1.0 + 0.5) / 3)
        expected_ndcg = (1.0 + 1.0 / math.log2(3)) / 3
        self.assertAlmostEqual(report.ndcg, expected_ndcg)
        self.assertEqual(report.failures, ["3"])

    def test_empty_case_list_does_not_divide_by_zero(self) -> None:
        report = evaluate(_FakeRetriever(), [], name="empty")
        self.assertEqual(report.queries, 0)
        self.assertEqual(report.hit_rate, 0.0)

    def test_report_serialisation_rounds_values(self) -> None:
        cases = [{"id": "1", "query": "hit-first", "expected_keywords": ["命中"]}]
        payload = evaluate(_FakeRetriever(), cases).as_dict()
        self.assertEqual(payload["hit_rate"], 1.0)
        self.assertEqual(payload["mrr"], 1.0)
        self.assertEqual(json.loads(json.dumps(payload))["top_k"], 5)


class CompareModesTests(unittest.TestCase):
    """The ablation always reports the four configurations."""

    def test_four_reports(self) -> None:
        cases = [{"id": "1", "query": "hit-first", "expected_keywords": ["命中"]}]
        reports = compare_modes(_FakeRetriever(), cases, top_k=3)
        self.assertEqual(
            [report.name for report in reports],
            ["BM25", "Vector", "Hybrid (RRF)", "Hybrid + Rerank"],
        )


class LoadCasesTests(unittest.TestCase):
    """Bundled cases are valid; malformed cases fail loudly."""

    def test_bundled_cases_are_valid(self) -> None:
        cases = load_eval_cases()
        self.assertGreaterEqual(len(cases), 20)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))

    def test_missing_fields_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps([{"id": "x", "query": "q"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_eval_cases(path)


class StrictHitRuleTests(unittest.TestCase):
    """Phase-2 ``_is_hit`` must not count cross-standard or OCR-spacing hits."""

    def _item(self, *, standard="GB/T 2585-2021", content="", path="", clause=""):
        metadata = {"standard_no": standard, "clause": clause}
        return {"content": content, "path": path, "metadata": metadata}

    def test_whitespace_and_fullwidth_are_normalised(self) -> None:
        item = self._item(content="运营速度200 km/h以下±0.5 mm")
        self.assertTrue(
            _is_hit(
                item,
                ["±0.5mm"],
                expected_standard="GB/T 2585-2021",
                expected_clause="6.1.2",
                category="limit_value",
            )
        )
        self.assertTrue(
            _is_hit(
                {"content": "ICS 45.080", "path": "", "metadata": {"standard_no": "GB/T 37330-2019"}},
                ["ics４５．０８０"],
                expected_standard="GB/T37330-2019",
                category="standard_lookup",
            )
        )

    def test_cross_standard_hit_is_rejected(self) -> None:
        item = self._item(standard="GB 146.1-2020", content="GB 146.2 的 ICS 93.100")
        self.assertFalse(
            _is_hit(
                item,
                ["ICS 93.100"],
                expected_standard="GB 146.2-2020",
                category="standard_lookup",
            )
        )

    def test_standard_lookup_may_match_path(self) -> None:
        item = self._item(
            standard="GB/T 5599-2019",
            content="正文无关",
            path="GB/T 5599-2019 机车车辆动力学性能评定及试验鉴定规范",
        )
        self.assertTrue(
            _is_hit(
                item,
                ["机车车辆动力学性能评定及试验鉴定规范"],
                expected_standard="GB/T 5599-2019",
                category="standard_lookup",
            )
        )

    def test_other_categories_do_not_match_path_only(self) -> None:
        item = self._item(
            standard="GB/T 5599-2019",
            content="正文无关",
            path="表5 平稳性指标 2.75",
        )
        self.assertFalse(
            _is_hit(
                item,
                ["2.75"],
                expected_standard="GB/T 5599-2019",
                category="limit_value",
            )
        )

    def test_expected_clause_prefix_counts_as_hit(self) -> None:
        item = self._item(
            standard="GB/T 5599-2019", content="无关键词", clause="10.3.1.2"
        )
        self.assertTrue(
            _is_hit(
                item,
                ["不存在的关键词"],
                expected_standard="GB/T 5599-2019",
                expected_clause="10.3.1",
                category="limit_value",
            )
        )

    def test_clause_boundary_does_not_match_different_clause(self) -> None:
        item = self._item(
            standard="GB/T 5599-2019", content="无关键词", clause="6.10.2"
        )
        self.assertFalse(
            _is_hit(
                item,
                ["不存在的关键词"],
                expected_standard="GB/T 5599-2019",
                expected_clause="6.1",
                category="limit_value",
            )
        )

    def test_clause_boundary_matches_child_clause(self) -> None:
        item = self._item(
            standard="GB/T 5599-2019", content="无关键词", clause="6.1.2"
        )
        self.assertTrue(
            _is_hit(
                item,
                ["不存在的关键词"],
                expected_standard="GB/T 5599-2019",
                expected_clause="6.1",
                category="limit_value",
            )
        )

    def test_legacy_rule_is_still_available_for_comparison(self) -> None:
        item = self._item(standard="GB 146.1-2020", content="ICS 93.100")
        self.assertFalse(
            _is_hit(
                item,
                ["ICS 93.100"],
                expected_standard="GB 146.2-2020",
                category="standard_lookup",
            )
        )
        self.assertTrue(
            _is_hit(
                item,
                ["ICS 93.100"],
                expected_standard="GB 146.2-2020",
                category="standard_lookup",
                strict=False,
            )
        )


if __name__ == "__main__":
    unittest.main()
