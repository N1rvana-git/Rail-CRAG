"""Asset and metric tests for the rebuilt Phase-1 evaluation set."""
from __future__ import annotations

import json
import math
import unittest
from collections import Counter
from pathlib import Path

from src.rag.evaluation import evaluate_suite, load_eval_cases

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
VERIFY = ROOT / "tests" / "data" / "eval_v2_verification.json"
KEYWORDS = ROOT / "docs" / "phase1_eval_keyword_check.json"

EXPECTED_COUNTS = {
    "standard_lookup": 12,
    "clause_lookup": 20,
    "limit_value": 33,
    "scope": 10,
    "paraphrase": 15,
    "version_status": 10,
    "amendment": 5,
    "negative": 25,
}
FIELDS = {
    "id",
    "category",
    "difficulty",
    "question",
    "expected_standard",
    "expected_clause",
    "expected_page",
    "expected_table",
    "expected_answer",
    "expected_keywords",
    "answerable",
    "source_tier",
    "source_file",
    "notes",
}


class EvalV2AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = load_eval_cases(EVAL)

    def test_total_and_category_distribution(self) -> None:
        self.assertEqual(len(self.cases), 130)
        self.assertEqual(dict(Counter(case["category"] for case in self.cases)), EXPECTED_COUNTS)
        self.assertEqual(len([case for case in self.cases if not case["answerable"]]), 25)

    def test_every_case_has_all_fields(self) -> None:
        for case in self.cases:
            with self.subTest(case=case["id"]):
                self.assertTrue(FIELDS.issubset(case))
                self.assertIn(case["difficulty"], {"easy", "medium", "hard"})
                self.assertIsInstance(case["expected_keywords"], list)

    def test_answerable_cases_have_ground_truth(self) -> None:
        for case in self.cases:
            if not case["answerable"]:
                continue
            with self.subTest(case=case["id"]):
                self.assertTrue(case["expected_standard"])
                self.assertIsInstance(case["expected_page"], int)
                self.assertTrue(case["expected_answer"])
                self.assertTrue(case["expected_keywords"])
                self.assertIn(case["source_tier"], {"A", "B"})
                self.assertTrue(case["source_file"].startswith("markdown/"))

    def test_negative_cases_have_null_fields_and_reason(self) -> None:
        negatives = [case for case in self.cases if not case["answerable"]]
        self.assertEqual(len(negatives), 25)
        for case in negatives:
            with self.subTest(case=case["id"]):
                self.assertEqual(case["category"], "negative")
                self.assertIsNone(case["expected_standard"])
                self.assertIsNone(case["expected_clause"])
                self.assertIsNone(case["expected_page"])
                self.assertIsNone(case["expected_answer"])
                self.assertEqual(case["expected_keywords"], [])
                self.assertTrue(case["notes"])

    def test_paraphrase_hides_standard_id_and_expected_keywords(self) -> None:
        paraphrases = [case for case in self.cases if case["category"] == "paraphrase"]
        self.assertEqual(len(paraphrases), 15)
        for case in paraphrases:
            question = case["question"].lower()
            with self.subTest(case=case["id"]):
                self.assertNotIn(case["expected_standard"].lower(), question)
                for keyword in case["expected_keywords"]:
                    self.assertNotIn(keyword.lower(), question)

    def test_verification_file_covers_all_cases(self) -> None:
        results = json.loads(VERIFY.read_text(encoding="utf-8"))
        self.assertEqual(len(results), len(self.cases))
        self.assertEqual([item["id"] for item in results], [case["id"] for case in self.cases])
        passed = sum(
            1
            for item in results
            if item["clause_match"] and item["page_match"] and item["answer_match"]
        )
        self.assertGreaterEqual(passed / len(results), 0.95)
        for item in results:
            if item["needs_review"]:
                self.assertTrue(item["issue"])

    def test_every_keyword_occurs_in_its_standard_chunks(self) -> None:
        audit = json.loads(KEYWORDS.read_text(encoding="utf-8"))
        self.assertTrue(audit)
        self.assertTrue(all(item["found_in_chunks"] for item in audit))

    def test_condition_choice_questions_have_table_conditions(self) -> None:
        new_cases = [case for case in self.cases if case["id"] >= "E-V2-123"]
        self.assertEqual(len(new_cases), 8)
        for case in new_cases:
            with self.subTest(case=case["id"]):
                self.assertEqual(case["category"], "limit_value")
                self.assertTrue(case["expected_table"])
                self.assertTrue(case["expected_row_condition"])
                self.assertTrue(case["expected_col_condition"])


class _StubRetriever:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def retrieve(self, query: str, *, top_k: int = 5, mode: str = "hybrid", rerank: object = None):
        self.calls.append(query)
        if query == "p1":
            contents = ["无关", "命中关键词", "无关", "无关", "无关"]
        elif query == "p2":
            contents = ["无关", "无关", "无关", "无关", "无关"]
        else:
            contents = ["拒绝候选"]
        return [
            {
                "id": f"{query}-{index}",
                "content": content,
                "path": "",
                "metadata": {"tier": "A"} if query == "n1" else {"tier": "C"},
            }
            for index, content in enumerate(contents[:top_k], start=1)
        ]


class SuiteMetricsTests(unittest.TestCase):
    def test_multi_cutoff_metrics_and_negative_exposure(self) -> None:
        cases = [
            {
                "id": "a",
                "category": "x",
                "query": "p1",
                "expected_keywords": ["命中关键词"],
                "answerable": True,
            },
            {
                "id": "b",
                "category": "x",
                "query": "p2",
                "expected_keywords": ["命中关键词"],
                "answerable": True,
            },
            {
                "id": "n",
                "category": "negative",
                "query": "n1",
                "expected_keywords": [],
                "answerable": False,
            },
        ]
        report = evaluate_suite(
            _StubRetriever(),
            cases,
            name="stub",
            mode="hybrid",
            rerank=False,
            cutoffs=(1, 3, 5),
        )
        self.assertEqual(report["queries"], 2)
        self.assertEqual(report["hit_rates"], {"1": 0.0, "3": 0.5, "5": 0.5})
        self.assertAlmostEqual(report["mrr"], 0.25)
        self.assertAlmostEqual(report["ndcg_at_max"], 0.5 / math.log2(3), places=4)
        self.assertEqual(report["by_category"]["x"]["queries"], 2)
        self.assertEqual(report["negative"]["queries"], 1)
        self.assertEqual(report["negative"]["a_tier_hit_rate"], 1.0)
        self.assertEqual(report["negative"]["top1_a_tier_rate"], 1.0)
        self.assertEqual(report["negative"]["evidence_hit_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
