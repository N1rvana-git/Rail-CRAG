"""Phase 5 regression tests for the clause/table route and unit conversions."""
from __future__ import annotations

import unittest

from src.components.citation_check import (
    check,
    extract_claims,
    has_clause_or_table_evidence,
)
from src.rag.query_understanding import (
    detect_clause_references,
    detect_table_references,
    normalize_table_no,
)


class Phase5RegressionTest(unittest.TestCase):
    def test_catalog_entry_is_usable_for_name_checks(self) -> None:
        self.assertTrue(
            has_clause_or_table_evidence(
                [
                    {
                        "content": "GB/T 32357-2015 废弃电器电子产品回收处理污染控制导则",
                        "metadata": {"doc_kind": "catalog"},
                    }
                ]
            )
        )

    def test_unit_conversion_claims_are_supported(self) -> None:
        cases = [
            ("160 km/h（约 44.4 m/s）", "160 km/h"),
            ("1‰（即 0.1%）", "线路坡度不应大于 1‰"),
            ("15 mm～20 mm（0.015 m～0.020 m）", "15 mm～20 mm"),
            ("4000 mm（4 m）", "距离不应小于 4 m"),
            ("约 1.39 m/s", "小于 5 km/h"),
            ("2.5 ppm", "2.5×10-4%"),
            ("5×10³ km（5 000 000 m）", "5X103km"),
            ("0.1 mm（100 μm）", "显示分辨力不应大于 0.1 mm"),
        ]
        for answer, evidence in cases:
            with self.subTest(answer=answer):
                result = check(extract_claims(f"【结论】{answer}"), [evidence])
                self.assertTrue(result.passed, result.reasons)

    def test_conversion_does_not_hide_other_units(self) -> None:
        result = check(
            extract_claims("【结论】允许值为≤0.65 m。"),
            ["≤0.65；160 km/h"],
        )
        self.assertFalse(result.passed)

    def test_clause_and_table_reference_detection(self) -> None:
        self.assertEqual(detect_clause_references("GB/T 16904.2-2025 第5.4.2条"), ["5.4.2"])
        self.assertEqual(detect_table_references("GB/T 2585-2021 表1中"), ["表1"])
        self.assertEqual(normalize_table_no("表 1（续）"), "表1")


if __name__ == "__main__":
    unittest.main()
