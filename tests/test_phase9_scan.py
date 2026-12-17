"""Phase 9 scanner: verified-genuine whitelist and standard-number guard."""
from __future__ import annotations

import unittest

from scripts.scan_ocr_suspects import (
    _is_wontfix_formula,
    _line_hits,
    _load_whitelist,
    _whitelist_match,
)


class Phase9ScannerTest(unittest.TestCase):
    def test_whitelist_entries_have_required_fields(self) -> None:
        entries = _load_whitelist()
        self.assertEqual(len(entries), 19)
        for entry in entries:
            for field in ("file", "page", "token", "verified_by"):
                self.assertTrue(str(entry.get(field) or "").strip(), entry)

    def test_standard_number_is_not_a_missing_multiplication_sign(self) -> None:
        self.assertEqual(
            _line_hits("三、《铁路旅客车站设计规范》TB 10100-2018", False), []
        )
        self.assertIn(
            "乘号丢失",
            [hit[0] for hit in _line_hits("8010-4%", False)],
        )

    def test_whitelist_marks_only_the_verified_token(self) -> None:
        line = "7.2.3.4 每段采样长度:若~opr<140 km/h"
        start = line.index("<140")
        self.assertEqual(
            _whitelist_match(
                line, start, start + 4, "GB-T5599-2019.md", 7, _load_whitelist()
            ),
            "<140",
        )
        line = "7.2.4.1 小半径曲线半径R 范围:250 m <R<400 m。"
        start = line.rindex("<")
        self.assertEqual(
            _whitelist_match(
                line, start, start + 1, "GB-T5599-2019.md", 8, _load_whitelist()
            ),
            "",
        )
        line = "|  | 1级 |  | NMv<1.5 | 非常舒适 |"
        start = line.index("NMv<") + 3
        self.assertEqual(
            _whitelist_match(
                line, start, start + 1, "GB-T5599-2019.md", 12, _load_whitelist()
            ),
            "NMv<1.5",
        )
        line = "2.0%<a<3.0%线性插值"
        start = line.index("<3.0")
        self.assertEqual(
            _whitelist_match(
                line, start, start + 1, "GB-T37330-2019.md", 6, _load_whitelist()
            ),
            "2.0%<a<3.0%",
        )

    def test_formula_wontfix_is_scoped(self) -> None:
        self.assertTrue(
            _is_wontfix_formula("GB-T5599-2019.md", 22, "O/o代替数字0")
        )
        self.assertTrue(
            _is_wontfix_formula("GB-T5599-2019.md", 23, "O/o代替数字0")
        )
        self.assertFalse(
            _is_wontfix_formula("GB-T5599-2019.md", 12, "O/o代替数字0")
        )
        self.assertFalse(
            _is_wontfix_formula("GB-T5599-2019.md", 22, "比较符<或>紧跟数字")
        )

    def test_phase10_whitelist_covers_true_bounds_and_nra_tokens(self) -> None:
        whitelist = _load_whitelist()
        cases = [
            (
                "| 0.5≤f<5.9 |  | 0.325f 2 |",
                "<5.9",
                "GB-T5599-2019.md",
                21,
                "<5.9",
            ),
            (
                "| 5.4≤f<26.0 |  | 650/f 2 |",
                "<26.0",
                "GB-T5599-2019.md",
                21,
                "<26.0",
            ),
            (
                "2500＜V≤10000 （单罐>1000） 100 40",
                ">1000",
                "NRA-工程建设标准局部修订条文-2025年第8批.md",
                8,
                ">1000",
            ),
            (
                "砾石类 ≥0.93 — <31 ≥130 —",
                "<31",
                "NRA-工程建设标准局部修订条文-2025年第8批.md",
                20,
                "<31",
            ),
        ]
        for line, token, file_name, page, expected in cases:
            with self.subTest(token=token, file=file_name, page=page):
                start = line.index(token)
                self.assertEqual(
                    _whitelist_match(
                        line,
                        start,
                        start + len(token),
                        file_name,
                        page,
                        whitelist,
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
