"""Phase 5 T1c: page-scoped OCR corrections at ingestion time."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.ingestion.ocr_corrections import (
    apply_corrections,
    load_corrections,
)
from src.ingestion.pipeline import StandardCorpusIngestor
from src.rag.store import TieredCorpusStore
from tests.support import TempDirMixin, make_settings

SYNTHETIC = """# GB/T 16904.2-2025 示例标准

- 标准编号：GB/T 16904.2-2025
- 标准名称：示例标准
- 状态：现行
- 官方来源：https://example.test/std

<!-- page:9 -->
## 第 9 页
5.4.2 轨距不应超过（1 435士1.0）mm。
5.4.3 超高不应超过士3.0 mm,超高变化量不应大于1.0 mm。
5.4.5 线路的坡度不应大于 1%

<!-- page:27 -->
## 第 27 页
- 5.4.2（第 9 页）：5.4.2 轨距不应超过（1 435士1.0）mm。
- 5.4.5（第 9 页）：5.4.5 线路的坡度不应大于 1%
"""


class OcrCorrectionRulesTest(unittest.TestCase):
    def test_every_rule_has_verification_fields(self) -> None:
        rules = load_corrections()
        self.assertEqual(len(rules), 38)
        ids: set[str] = set()
        for rule in rules:
            self.assertTrue(str(rule.get("verified_by") or "").strip(), rule)
            self.assertTrue(str(rule.get("verified_at") or "").strip(), rule)
            self.assertTrue(str(rule.get("pdf_path") or "").strip(), rule)
            self.assertNotIn(rule.get("pattern"), ("", None), rule)
            self.assertNotIn(rule.get("id"), ids)
            ids.add(str(rule.get("id")))

    def test_page_scope_is_exact(self) -> None:
        corrected, applied = apply_corrections(
            "GB-T16904.2-2025.md",
            9,
            "5.4.5 线路的坡度不应大于 1%",
        )
        self.assertEqual(corrected, "5.4.5 线路的坡度不应大于 1‰")
        self.assertIn("OCR-001", applied)

        untouched, applied_other = apply_corrections(
            "GB-T16904.2-2025.md",
            27,
            "5.4.5 线路的坡度不应大于 1%",
        )
        self.assertEqual(untouched, "5.4.5 线路的坡度不应大于 1%")
        self.assertEqual(applied_other, [])

    def test_all_pages_rule(self) -> None:
        corrected, applied = apply_corrections(
            "GB-T37330-2019.md",
            4,
            "有碓轨道预应力混凝土枕",
        )
        self.assertEqual(corrected, "有砟轨道预应力混凝土枕")
        self.assertIn("OCR-008", applied)

    def test_other_files_are_not_touched(self) -> None:
        corrected, applied = apply_corrections(
            "GB-T2585-2021.md",
            7,
            "W<2.50",
        )
        self.assertEqual(corrected, "W<2.50")
        self.assertEqual(applied, [])

    def test_regex_rule_only_repairs_target_page(self) -> None:
        corrected, applied = apply_corrections(
            "GB-T2585-2021.md",
            6,
            "端面斜度<1.0 mm<0.8 mm",
        )
        self.assertEqual(corrected, "端面斜度≤1.0 mm≤0.8 mm")
        self.assertIn("OCR-010", applied)

        untouched, other_applied = apply_corrections(
            "GB-T2585-2021.md",
            7,
            "端面斜度<1.0 mm",
        )
        self.assertEqual(untouched, "端面斜度<1.0 mm")
        self.assertEqual(other_applied, [])

    def test_thousands_space_rule_in_second_batch(self) -> None:
        corrected, applied = apply_corrections(
            "GB146.2-2020.md",
            3,
            "规定了 1 435 mm 标准轨距",
        )
        self.assertEqual(corrected, "规定了 1435 mm 标准轨距")
        self.assertIn("OCR-011", applied)

    def test_batch3_verified_regex_rules(self) -> None:
        rules = {rule["id"]: rule for rule in load_corrections()}
        cases = {
            "OCR-012": ("GB146.2-2020.md", 3, "u>160 km/h", "v>160 km/h"),
            "OCR-013": ("GB-T5599-2019.md", 7, "士5 km/h", "±5 km/h"),
            "OCR-014": ("GB-T5599-2019.md", 7, "有碓轨道", "有砟轨道"),
            "OCR-015": ("GB-T2585-2021.md", 10, "30X10-4%", "30×10⁻⁴%"),
            "OCR-016": ("GB-T2585-2021.md", 10, "20X10-6%", "20×10⁻⁶%"),
            "OCR-017": ("GB-T37439-2019.md", 34, "挡碓墙厚度", "挡砟墙厚度"),
        }
        for rule_id, (file_name, page, before, after) in cases.items():
            with self.subTest(rule_id=rule_id):
                rule = rules[rule_id]
                self.assertTrue(rule.get("regex"))
                self.assertEqual(
                    rule["verified_by"], "Phase-6 复核人（对照 PDF 页面）"
                )
                corrected, applied = apply_corrections(file_name, page, before)
                self.assertEqual(corrected, after)
                self.assertIn(rule_id, applied)

    def test_batch3_rules_are_page_scoped(self) -> None:
        cases = [
            ("GB146.2-2020.md", 4, "u>160 km/h"),
            ("GB-T5599-2019.md", 8, "士5 km/h 有碓轨道"),
            ("GB-T2585-2021.md", 11, "30X10-4%"),
            ("GB-T37439-2019.md", 35, "挡碓墙厚度"),
        ]
        for file_name, page, text in cases:
            with self.subTest(file=file_name, page=page):
                corrected, applied = apply_corrections(file_name, page, text)
                self.assertEqual(corrected, text)
                self.assertEqual(applied, [])

    def test_batch4_verified_regex_rules(self) -> None:
        rules = {rule["id"]: rule for rule in load_corrections()}
        cases = {
            "OCR-018": (
                "GB-T5599-2019.md",
                11,
                "客车、动车组<1.0<0.8",
                "客车、动车组≤1.0≤0.8",
            ),
            "OCR-019": ("GB-T5599-2019.md", 12, "W<2.75", "W≤2.75"),
            "OCR-020": (
                "GB-T2585-2021.md",
                13,
                "≥200 km/h<2.0<2.0",
                "≥200 km/h≤2.0≤2.0",
            ),
            "OCR-021": ("GB-T2585-2021.md", 10, "2.5×10-4%", "2.5×10⁻⁴%"),
            "OCR-022": ("GB-T2585-2021.md", 10, "8010-4%", "80×10⁻⁴%"),
            "OCR-023": (
                "GB-T2585-2021.md",
                10,
                "应对钢坏或钢轨",
                "应对钢坯或钢轨",
            ),
        }
        for rule_id, (file_name, page, before, after) in cases.items():
            with self.subTest(rule_id=rule_id):
                rule = rules[rule_id]
                self.assertTrue(rule.get("regex"))
                self.assertEqual(
                    rule["verified_by"], "Phase-7 复核人（对照 PDF 页面）"
                )
                corrected, applied = apply_corrections(file_name, page, before)
                self.assertEqual(corrected, after)
                self.assertIn(rule_id, applied)

    def test_batch4_preserves_true_comparators(self) -> None:
        # 表 8 的 N<1.5、N<2.5 是真正的 <，OCR-019 只处理紧跟 W 的 <。
        corrected, applied = apply_corrections(
            "GB-T5599-2019.md",
            12,
            "|  |  | NMv<1.5 | 非常舒适 |\n|  | 1.5<Nmv<2.5 |  | 舒适 |\n表 8 的 N<2.5 不变",
        )
        self.assertIn("NMv<1.5", corrected)
        self.assertIn("1.5<Nmv<2.5", corrected)
        self.assertIn("表 8 的 N<2.5 不变", corrected)
        self.assertEqual(applied, [])

        # OCR-020 先保护 <200，再替换表 9 其余紧跟数字的 <。
        row = "<200 km/h<2.5<2.5<1.52.0"
        corrected, applied = apply_corrections("GB-T2585-2021.md", 13, row)
        self.assertTrue(corrected.startswith("<200 km/h"))
        self.assertEqual(corrected, "<200 km/h≤2.5≤2.5≤1.52.0")
        self.assertIn("OCR-020", applied)

        untouched, other_applied = apply_corrections(
            "GB-T2585-2021.md", 13, "<200 km/h"
        )
        self.assertEqual(untouched, "<200 km/h")
        self.assertEqual(other_applied, [])

    def test_batch4_ocr020_protect_pattern(self) -> None:
        rule = next(rule for rule in load_corrections() if rule["id"] == "OCR-020")
        self.assertEqual(rule.get("protect_patterns"), ["<200"])

    def test_batch5_verified_regex_rules(self) -> None:
        rules = {rule["id"]: rule for rule in load_corrections()}
        cases = {
            "OCR-024": (
                "GB-T5599-2019.md",
                11,
                "车种曲线半径 250 m<R<400 m;",
                "车种曲线半径 250 m≤R≤400 m;",
            ),
            "OCR-025": (
                "GB-T5599-2019.md",
                11,
                "机车6'0>0.8",
                "机车≤0.9≤0.8",
            ),
            "OCR-026": (
                "GB-T5599-2019.md",
                12,
                "机车:αtz<3.5 m/s²,aty<2.5 m/s²。",
                "机车:αtz≤3.5 m/s²,aty≤2.5 m/s²。",
            ),
            "OCR-027": (
                "GB-T5599-2019.md",
                15,
                "b)幅值非线性:<1%;",
                "b)幅值非线性:≤1%;",
            ),
            "OCR-028": (
                "GB-T5599-2019.md",
                21,
                "| 0.5<f<5.9 |  | 0.325f 2 |",
                "| 0.5≤f<5.9 |  | 0.325f 2 |",
            ),
            "OCR-029": (
                "GB-T5599-2019.md",
                21,
                "| 5.9≤<f<20.0 |  | 400/f 2 |",
                "| 5.9≤f<20.0 |  | 400/f 2 |",
            ),
            "OCR-030": (
                "GB-T2585-2021.md",
                13,
                "<200 km/h<2.5<2.5<1.52.0 <1.52.0 <1.5<2.0<1.5",
                "<200 km/h≤2.5≤2.5≤1.5 ≤2.0  ≤1.5 ≤2.0  ≤1.5≤2.0≤1.5",
            ),
            "OCR-031": ("GB-T2585-2021.md", 35, "19.4 <1:4", "19.4 ≤1:4"),
            "OCR-032": (
                "GB-T2585-2021.md",
                17,
                "不大于 2.5×10-4%时",
                "不大于 2.5×10⁻⁴%时",
            ),
            "OCR-033": (
                "GB-T37330-2019.md",
                6,
                "a<2.0%0.09>",
                "a≤2.0%0.09>",
            ),
            "OCR-034": (
                "GB-T37330-2019.md",
                7,
                "长度：<80，（深度或高度）:≤5",
                "长度：≤80，（深度或高度）:≤5",
            ),
        }
        for rule_id, (file_name, page, before, after) in cases.items():
            with self.subTest(rule_id=rule_id):
                rule = rules[rule_id]
                self.assertTrue(rule.get("regex"))
                self.assertEqual(
                    rule["verified_by"],
                    "Phase-9 复核人（对照 PDF 页面）"
                    if rule_id in {"OCR-030", "OCR-031"}
                    else "Phase-8 复核人（对照 PDF 页面）",
                )
                corrected, applied = apply_corrections(file_name, page, before)
                self.assertEqual(corrected, after)
                self.assertIn(rule_id, applied)

    def test_batch5_preserves_true_comparators(self) -> None:
        cases = [
            ("GB-T5599-2019.md", 11, "其他线路（曲线半径R>400 m)"),
            ("GB-T5599-2019.md", 12, "| 1级 |  | NMv<1.5 | 非常舒适 |"),
            ("GB-T5599-2019.md", 21, "| 0.5≤f<5.9 |  | 0.325f 2 |"),
            ("GB-T2585-2021.md", 13, "<200 km/h"),
            ("GB-T37330-2019.md", 6, "2.0%<a<3.0%线性插值"),
        ]
        for file_name, page, text in cases:
            with self.subTest(file=file_name, page=page, text=text):
                corrected, applied = apply_corrections(file_name, page, text)
                self.assertEqual(corrected, text)
                self.assertEqual(applied, [])

    def test_batch6_verified_regex_rules(self) -> None:
        rules = {rule["id"]: rule for rule in load_corrections()}
        cases = {
            "OCR-035": (
                "GB-T5599-2019.md",
                8,
                "7.2.4.1 小半径曲线半径R 范围:250 m <R<400 m。",
                "7.2.4.1 小半径曲线半径R 范围:250 m≤R≤400 m。",
            ),
            "OCR-036": (
                "GB-T2585-2021.md",
                66,
                "当Vi<0.25 V时试验结果有效",
                "当Vi≤0.25 V时试验结果有效",
            ),
            "OCR-037": (
                "GB-T37439-2019.md",
                5,
                "材料总量的0.06%,SO3含量不应超过胶凝材料总量的4.0%。",
                "材料总量的0.06%,SO₃含量不应超过胶凝材料总量的4.0%。",
            ),
            "OCR-038": (
                "GB-T37439-2019.md",
                8,
                "JGJ/T 1O 的规定;",
                "JGJ/T 10 的规定;",
            ),
        }
        for rule_id, (file_name, page, before, after) in cases.items():
            with self.subTest(rule_id=rule_id):
                rule = rules[rule_id]
                self.assertTrue(rule.get("regex"))
                expected_verifier = (
                    "Phase-9 复核人（按标准编号上下文确认，未逐页核对 PDF）"
                    if rule_id == "OCR-038"
                    else "Phase-9 复核人（对照 PDF 页面）"
                )
                self.assertEqual(rule["verified_by"], expected_verifier)
                corrected, applied = apply_corrections(file_name, page, before)
                self.assertEqual(corrected, after)
                self.assertIn(rule_id, applied)

    def test_phase10_corrected_regexes_cover_whitespace_variants(self) -> None:
        corrected, applied = apply_corrections(
            "GB-T2585-2021.md", 35, "19.4 <1 : 4"
        )
        self.assertEqual(corrected, "19.4 ≤1:4")
        self.assertIn("OCR-031", applied)

        corrected, applied = apply_corrections(
            "GB-T2585-2021.md",
            13,
            "≤1.52.0 ≤1.52.0 ≤1.5",
        )
        self.assertEqual(
            corrected,
            "≤1.5 ≤2.0  ≤1.5 ≤2.0  ≤1.5",
        )
        self.assertIn("OCR-030", applied)

    def test_batch6_preserves_unrelated_tokens(self) -> None:
        cases = [
            ("GB-T5599-2019.md", 8, "R<500 m"),
            ("GB-T5599-2019.md", 8, "R>400 m"),
            ("GB-T2585-2021.md", 66, "当Vi<0.30 V时"),
            ("GB-T37439-2019.md", 5, "SO2含量"),
            ("GB-T37439-2019.md", 7, "JGJ/T 1O的规定"),
        ]
        for file_name, page, text in cases:
            with self.subTest(file=file_name, page=page, text=text):
                corrected, _applied = apply_corrections(file_name, page, text)
                self.assertEqual(corrected, text)


class OcrCorrectionIngestionTest(TempDirMixin, unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.temp_dir())
        self.source = self.directory / "GB-T16904.2-2025.md"
        self.source.write_text(SYNTHETIC, encoding="utf-8")
        self.settings = make_settings(chroma_persist_dir=self.temp_dir())
        self.store = TieredCorpusStore(self.settings)
        self.ingestor = StandardCorpusIngestor(self.store)

    def _chunks_by_page(self, page: int) -> list:
        chunks, _failures = self.ingestor.parse_file(str(self.source), tier="A")
        return [chunk for chunk in chunks if chunk.metadata.get("page_start") == page]

    def test_only_the_target_page_is_corrected(self) -> None:
        page9 = "\n".join(chunk.content for chunk in self._chunks_by_page(9))
        page27 = "\n".join(chunk.content for chunk in self._chunks_by_page(27))
        self.assertIn("（1435±1.0）", page9)
        self.assertIn("1‰", page9)
        self.assertIn("±3.0 mm", page9)
        # Page-scoped OCR-002/003 do not reach page 27, but the A/B global
        # guards (thousands space and 士→±) still apply there.
        self.assertIn("（1435±1.0）", page27)
        self.assertIn("1%", page27)
        self.assertNotIn("1‰", page27)

    def test_metadata_records_applied_rule_ids(self) -> None:
        chunks, _failures = self.ingestor.parse_file(str(self.source), tier="A")
        corrected = [
            chunk for chunk in chunks if chunk.metadata.get("ocr_corrections_applied")
        ]
        self.assertTrue(corrected)
        for chunk in corrected:
            self.assertIn("content_original", chunk.metadata)
            applied = json.loads(chunk.metadata["ocr_corrections_applied"])
            self.assertTrue(applied)

    def test_original_and_corrected_both_readable(self) -> None:
        chunks, _failures = self.ingestor.parse_file(str(self.source), tier="A")
        self.store.add_chunks(chunks, source_name=self.source.name)
        records = self.store.all_chunks(include_original=True)
        hit = next(
            record for record in records
            if "1‰" in record.content and record.metadata.get("page_start") == 9
        )
        self.assertIn("1%", hit.content_original)
        self.assertIn("1‰", hit.content)
        self.assertIn("OCR-001", json.loads(hit.metadata["ocr_corrections_applied"]))
        # Without include_original the field is intentionally blank.
        plain = self.store.all_chunks(include_original=False)
        same = next(record for record in plain if record.chunk_id == hit.chunk_id)
        self.assertEqual(same.content_original, "")

    def test_metadata_records_global_normalization_ids(self) -> None:
        chunks, _failures = self.ingestor.parse_file(str(self.source), tier="A")
        normalized = [
            chunk for chunk in chunks if chunk.metadata.get("normalizations_applied")
        ]
        self.assertTrue(normalized)
        for chunk in normalized:
            self.assertIn("content_original", chunk.metadata)
            applied = json.loads(chunk.metadata["normalizations_applied"])
            self.assertIn("NORM-001", applied)
            self.assertTrue(
                set(applied)
                <= {
                    "NORM-001",
                    "GUARD-001",
                    "GUARD-002",
                    "GUARD-003",
                    "GUARD-004",
                    "GUARD-005",
                }
            )


if __name__ == "__main__":
    unittest.main()
