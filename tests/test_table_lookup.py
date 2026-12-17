"""Tests for the Phase-2 semantic table layer."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.rag.table_lookup import load_tables, lookup, table_to_text

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data" / "table_registry.json"
TABLES_DIR = ROOT / "data" / "tables"


def _entry(result: dict) -> dict:
    return result[0] if result else {}


class TableRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = json.loads(REGISTRY.read_text(encoding="utf-8"))["tables"]

    def test_at_least_ten_unique_tables_and_seventeen_parts(self) -> None:
        unique = {(entry["standard_no"], entry["canonical_table_no"]) for entry in self.registry}
        self.assertGreaterEqual(len(unique), 10)
        self.assertEqual(len(self.registry), 17)

    def test_every_registry_file_exists_and_is_semantic(self) -> None:
        required = {
            "standard_no",
            "table_no",
            "title",
            "page",
            "source_file",
            "caption",
            "column_dimensions",
            "row_dimensions",
            "cells",
            "footnotes",
            "row_conditions",
            "ocr_source",
        }
        for entry in self.registry:
            with self.subTest(table=entry["table_no"], standard=entry["standard_no"]):
                path = ROOT / entry["file"]
                self.assertTrue(path.exists(), path)
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.assertTrue(required.issubset(payload))
                self.assertTrue(payload["cells"])

    def test_verified_cell_ratio_at_least_95_percent(self) -> None:
        for entry in self.registry:
            with self.subTest(table=entry["table_no"], standard=entry["standard_no"]):
                self.assertGreaterEqual(entry["verified_ratio"], 0.95)

    def test_every_cell_has_required_fields_and_pdf_source(self) -> None:
        required = {
            "row",
            "row_idx",
            "col",
            "col_idx",
            "value",
            "unit",
            "comparator",
            "raw",
            "footnote_refs",
            "verified",
            "verified_against",
        }
        for entry in self.registry:
            payload = json.loads((ROOT / entry["file"]).read_text(encoding="utf-8"))
            for cell in payload["cells"]:
                with self.subTest(table=entry["table_no"], row=cell.get("row"), col=cell.get("col")):
                    self.assertTrue(required.issubset(cell))
                    self.assertIn("PDF p", cell["verified_against"])


class ConditionQuestionTests(unittest.TestCase):
    def test_e_v2_123_rail_head_and_height_for_75kg(self) -> None:
        head = _entry(lookup("GB/T 2585-2021", "表1", "轨头宽度", "75 kg/m"))
        height = _entry(lookup("GB/T 2585-2021", "表1", "钢轨高度", "75 kg/m"))
        self.assertEqual((head["value"], head["unit"]), ("±0.5", "mm"))
        self.assertEqual((height["value"], height["unit"]), ("±0.6", "mm"))

    def test_e_v2_124_38kg_vs_60kg_rail_height(self) -> None:
        narrow = _entry(lookup("GB/T 2585-2021", "表1", "钢轨高度", "38 kg/m、43 kg/m"))
        heavy = _entry(lookup("GB/T 2585-2021", "表1", "钢轨高度", "50 kg/m、60 kg/m"))
        self.assertEqual((narrow["value"], narrow["unit"]), ("±0.8", "mm"))
        self.assertEqual((heavy["value"], heavy["unit"]), ("±0.6", "mm"))

    def test_e_v2_125_grade_two_ride_index(self) -> None:
        cell = _entry(lookup("GB/T 5599-2019", "表5", "2级", "平稳性指标"))
        self.assertEqual(cell["value"], "2.75")
        self.assertEqual(cell["comparator"], "≤")
        self.assertEqual(cell["lower_bound"], "2.50")

    def test_e_v2_126_freight_wagon_derailment_coefficient(self) -> None:
        cell = _entry(lookup("GB/T 5599-2019", "表4", "货车", "曲线半径250 m≤R≤400 m"))
        self.assertEqual(cell["value"], "1.2")
        self.assertEqual(cell["comparator"], "≤")

    def test_e_v2_127_bridge_length_over_16m(self) -> None:
        cell = _entry(lookup("GB/T 37439-2019", "表4", "桥梁全长", "L>16 m"))
        self.assertEqual(cell["value"], "±20")
        self.assertEqual(cell["unit"], "mm")

    def test_e_v2_128_bridge_sleeper_over_200kmh(self) -> None:
        cell = _entry(
            lookup("GB/T 37330-2019", "表2", "两护轨承轨槽外侧底脚间距离", "速度大于200 km/h")
        )
        self.assertEqual((cell["value"], cell["unit"]), ("±2.0", "mm"))
        self.assertEqual(cell["table_no"], "表2(续)")

    def test_e_v2_129_limit_instrument_allowable_error(self) -> None:
        cell = _entry(
            lookup(
                "GB/T 16904.2-2025",
                "表2",
                "距轨面高350 mm以上部分垂向尺寸",
                "最大允许误差",
            )
        )
        self.assertEqual(cell["value"], "0～4.0")
        self.assertEqual(cell["unit"], "mm")

    def test_e_v2_130_crew_state(self) -> None:
        cell = _entry(lookup("GB/T 16904.1-2006", "表1", "乘务员", "全整备"))
        self.assertEqual(cell["value"], "定员")


class LookupBehaviourTests(unittest.TestCase):
    def test_standard_number_variants_are_normalised(self) -> None:
        cells = lookup("gb/t2585-2021", "表1", "轨头宽度", "75 kg/m")
        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]["value"], "±0.5")

    def test_canonical_table_no_searches_continuation(self) -> None:
        cells = lookup("GB/T 2585-2021", "表1", "螺栓孔—位置")
        self.assertEqual({cell["table_no"] for cell in cells}, {"表1(续)"})

    def test_explicit_continuation_only_returns_continuation(self) -> None:
        cells = lookup("GB/T 2585-2021", "表1(续)", "扭转—全长")
        self.assertTrue(cells)
        self.assertTrue(all(cell["table_no"] == "表1(续)" for cell in cells))

    def test_unknown_table_returns_empty(self) -> None:
        self.assertEqual(lookup("GB/T 2585-2021", "表999"), [])

    def test_unknown_row_returns_empty(self) -> None:
        self.assertEqual(lookup("GB/T 2585-2021", "表1", "不存在的行"), [])

    def test_table_text_is_restorable_from_cells(self) -> None:
        for entry in json.loads(REGISTRY.read_text(encoding="utf-8"))["tables"]:
            payload = json.loads((ROOT / entry["file"]).read_text(encoding="utf-8"))
            text = table_to_text(payload)
            cell_lines = [line for line in text.splitlines() if " | " in line]
            self.assertEqual(len(cell_lines), len(payload["cells"]), entry["table_no"])
            for cell in payload["cells"]:
                self.assertIn(str(cell["raw"]), text)

    def test_load_tables_returns_all_parts(self) -> None:
        self.assertEqual(len(load_tables("GB/T 37439-2019", "表4")), 2)


if __name__ == "__main__":
    unittest.main()
