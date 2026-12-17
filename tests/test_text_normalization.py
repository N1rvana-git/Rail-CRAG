"""Phase 6: global thousands-space normalization and prompt guard."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.components.generator import SYSTEM_PROMPT
from src.ingestion.pipeline import StandardCorpusIngestor
from src.ingestion.text_normalization import (
    apply_guarded_global_rules,
    apply_normalizations,
    load_guarded_global_rules,
    load_normalizations,
)
from src.rag.store import TieredCorpusStore
from tests.support import TempDirMixin, make_settings


class TextNormalizationTest(unittest.TestCase):
    def test_normalizes_thousands_groups(self) -> None:
        self.assertEqual(apply_normalizations("1 435")[0], "1435")
        self.assertEqual(apply_normalizations("2 500")[0], "2500")
        self.assertEqual(apply_normalizations("1435 mm 与 2500 mm")[0], "1435 mm 与 2500 mm")

    def test_does_not_touch_table_reference(self) -> None:
        self.assertEqual(apply_normalizations("表 1 435")[0], "表 1 435")
        self.assertEqual(
            apply_normalizations("见表 12 345，其中 1 435 mm")[0],
            "见表 12 345，其中 1435 mm",
        )

    def test_boundary_before_dot_and_after_digit_or_dot(self) -> None:
        self.assertEqual(apply_normalizations("4.1 435")[0], "4.1 435")
        self.assertEqual(apply_normalizations("1 4350")[0], "1 4350")
        self.assertEqual(apply_normalizations("1 435.5")[0], "1 435.5")

    def test_non_thousands_identifiers_are_unchanged(self) -> None:
        for value in ("GB 146.1-2020", "4.1.1.1", "2021 年"):
            with self.subTest(value=value):
                self.assertEqual(apply_normalizations(value)[0], value)

    def test_rule_declares_the_expected_pattern(self) -> None:
        rules = load_normalizations()
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0]["id"], "NORM-001")
        self.assertEqual(
            rules[0]["pattern"],
            r"(?<![\d..])(\d{1,3}) (\d{3})(?![\d.])",
        )


class GuardedGlobalRulesTest(unittest.TestCase):
    def test_rule_metadata(self) -> None:
        rules = {rule["id"]: rule for rule in load_guarded_global_rules()}
        self.assertEqual(
            set(rules),
            {
                "GUARD-001",
                "GUARD-002",
                "GUARD-003",
                "GUARD-004",
                "GUARD-005",
            },
        )
        self.assertEqual(rules["GUARD-001"]["pattern"], "碓")
        self.assertEqual(rules["GUARD-001"]["replacement"], "砟")
        self.assertEqual(rules["GUARD-002"]["pattern"], r"士(?=\s*\d)")
        self.assertEqual(rules["GUARD-002"]["replacement"], "±")
        self.assertEqual(rules["GUARD-003"]["superscript_group"], 2)
        self.assertEqual(rules["GUARD-004"]["pattern"], r"[一—](?=\d+\s*℃)")
        self.assertEqual(rules["GUARD-004"]["replacement"], "−")
        self.assertEqual(rules["GUARD-005"]["pattern"], r"(注|装|嵌|凹|进|伸|导)人")
        self.assertEqual(rules["GUARD-005"]["replacement"], r"\1入")

    def test_dui_rule_three_positives_and_two_negatives(self) -> None:
        for before, after in (
            ("有碓轨道", "有砟轨道"),
            ("无碓轨道", "无砟轨道"),
            ("挡碓墙", "挡砟墙"),
        ):
            with self.subTest(before=before):
                self.assertEqual(apply_guarded_global_rules(before)[0], after)
        for value in ("有砟轨道", "挡砟墙"):
            with self.subTest(value=value):
                self.assertEqual(apply_guarded_global_rules(value)[0], value)

    def test_shi_rule_three_positives_and_two_negatives(self) -> None:
        for before, after in (
            ("士5 km/h", "±5 km/h"),
            ("士 5 km/h", "± 5 km/h"),
            ("士0.1 mm", "±0.1 mm"),
        ):
            with self.subTest(before=before):
                self.assertEqual(apply_guarded_global_rules(before)[0], after)
        for value in ("士兵", "士大夫"):
            with self.subTest(value=value):
                self.assertEqual(apply_guarded_global_rules(value)[0], value)

    def test_scientific_rule_three_positives_and_ordinary_identifiers(self) -> None:
        for before, after in (
            ("X10-4", "×10⁻⁴"),
            ("X105", "×10⁵"),
            ("X104", "×10⁴"),
            ("x10-6", "×10⁻⁶"),
        ):
            with self.subTest(before=before):
                self.assertEqual(apply_guarded_global_rules(before)[0], after)
        # X100 is an ordinary identifier: the guard requires a nonzero first
        # exponent digit, so it must stay unchanged.  X10 and X10-04 are also
        # left alone (no exponent / leading zero).
        for value in ("X100", "X10", "X10-04"):
            with self.subTest(value=value):
                self.assertEqual(apply_guarded_global_rules(value)[0], value)

    def test_rules_combine_and_return_ids(self) -> None:
        corrected, applied = apply_guarded_global_rules(
            "有碓轨道 士5 5X103km X100"
        )
        self.assertEqual(corrected, "有砟轨道 ±5 5×10³km X100")
        self.assertEqual(applied, ["GUARD-001", "GUARD-002", "GUARD-003"])

    def test_minus_rule_three_positives_and_two_negatives(self) -> None:
        for before, after in (
            ("一10℃", "−10℃"),
            ("一20 ℃", "−20 ℃"),
            ("最低气温—5℃", "最低气温−5℃"),
        ):
            with self.subTest(before=before):
                self.assertEqual(apply_guarded_global_rules(before)[0], after)
        for value in ("一、总则", "—说明"):
            with self.subTest(value=value):
                self.assertEqual(apply_guarded_global_rules(value)[0], value)

    def test_ru_rule_three_positives_and_two_negatives(self) -> None:
        for before, after in (
            ("注人试验容器", "注入试验容器"),
            ("装人浆体", "装入浆体"),
            ("进人曲线", "进入曲线"),
            ("轨底凹人", "轨底凹入"),
        ):
            with self.subTest(before=before):
                self.assertEqual(apply_guarded_global_rules(before)[0], after)
        for value in ("人员", "工人", "施工人员"):
            with self.subTest(value=value):
                self.assertEqual(apply_guarded_global_rules(value)[0], value)

    def test_plain_normalization_does_not_include_guards(self) -> None:
        self.assertEqual(
            apply_normalizations("有碓轨道 士5 X10-4")[0],
            "有碓轨道 士5 X10-4",
        )


_A_MARKDOWN = """# GB/T 9999-2020 示例铁路标准

- 标准编号：GB/T 9999-2020
- 标准名称：示例铁路标准
- 状态：现行
- 官方来源：https://example.test/std

<!-- page:1 -->
## 第 1 页

封面文字

<!-- page:2 -->
## 第 2 页

1 范围

本文件适用于有碓轨道 士5 km/h 5X103km 及 X100 编号。
"""

_B_MARKDOWN = """# 关于发布示例标准局部修订的公告

- 文件类型：局部修订条文
- 官方来源：https://example.test/amendment

<!-- page:1 -->
## 第 1 页

一、《示例规范》TB 10001-2016

<!-- page:2 -->
## 第 2 页

《示例规范》局部修订条文

一、修改第3.1.2条。

正文修改为：有碓轨道 士5 5X103km 及 X100 编号。
"""

_D_MARKDOWN = """# 旧综述

## 1 概况

有碓轨道 士5 5X103km 及 X100 编号。
"""


class GuardedGlobalRulesIngestionTest(TempDirMixin, unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.temp_dir())
        self.ingestor = StandardCorpusIngestor(
            TieredCorpusStore(
                make_settings(chroma_persist_dir=self.temp_dir())
            )
        )

    def _write(self, name: str, text: str) -> Path:
        path = self.directory / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_a_tier_records_guard_rule_ids_and_original(self) -> None:
        path = self._write("GB-T9999-2020.md", _A_MARKDOWN)
        chunks, failures = self.ingestor.parse_file(str(path), tier="A")
        self.assertEqual(failures, [])
        text = "\n".join(chunk.content for chunk in chunks)
        self.assertIn("有砟轨道 ±5 km/h 5×10³km 及 X100 编号", text)
        guarded = [
            chunk
            for chunk in chunks
            if "GUARD-001" in (chunk.metadata.get("normalizations_applied") or "")
        ]
        self.assertTrue(guarded)
        for chunk in guarded:
            self.assertIn("有碓轨道", chunk.metadata["content_original"])
            applied = json.loads(chunk.metadata["normalizations_applied"])
            self.assertIn("GUARD-001", applied)
            self.assertIn("GUARD-002", applied)
            self.assertIn("GUARD-003", applied)

    def test_b_tier_is_guarded(self) -> None:
        path = self._write("amendment.md", _B_MARKDOWN)
        chunks, failures = self.ingestor.parse_file(str(path), tier="B")
        self.assertEqual(failures, [])
        text = "\n".join(chunk.content for chunk in chunks)
        self.assertIn("有砟轨道 ±5 5×10³km 及 X100 编号", text)

    def test_d_tier_is_not_guarded(self) -> None:
        path = self._write("legacy.md", _D_MARKDOWN)
        chunks, failures = self.ingestor.parse_file(str(path), tier="D")
        self.assertEqual(failures, [])
        text = "\n".join(chunk.content for chunk in chunks)
        self.assertIn("有碓轨道 士5 5X103km 及 X100 编号", text)
        self.assertFalse(
            any(
                "GUARD-" in (chunk.metadata.get("normalizations_applied") or "")
                for chunk in chunks
            )
        )


class Phase6PromptRuleTest(unittest.TestCase):
    def test_colloquial_metaphor_rule_is_generic(self) -> None:
        self.assertIn(
            "口语化、比喻式的问法按最接近的标准术语理解"
            "（例如“一节车厢横着量”即机车车辆最大宽度）；"
            "仅当证据确实不含对应限值时才拒答。",
            SYSTEM_PROMPT,
        )
        self.assertNotIn("E-V2-", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
