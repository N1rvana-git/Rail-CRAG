"""Build the Phase-2 semantic table JSON files (T3).

Every cell was checked against the rendered original PDF page.  The OCR
markdown is the transcription source; where its symbol differs from the PDF
the cell is recorded with the PDF value and `verified_against` points to the
page.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
OUT = ROOT / "data" / "tables"

SRC = {
    "GB/T 2585-2021": "markdown/GB-T2585-2021.md",
    "GB/T 5599-2019": "markdown/GB-T5599-2019.md",
    "GB/T 16904.2-2025": "markdown/GB-T16904.2-2025.md",
    "GB/T 37330-2019": "markdown/GB-T37330-2019.md",
    "GB/T 37439-2019": "markdown/GB-T37439-2019.md",
    "GB/T 16904.1-2006": "markdown/GB-T16904.1-2006.md",
}
STEM = {
    "GB/T 2585-2021": "GB-T2585-2021",
    "GB/T 5599-2019": "GB-T5599-2019",
    "GB/T 16904.2-2025": "GB-T16904.2-2025",
    "GB/T 37330-2019": "GB-T37330-2019",
    "GB/T 37439-2019": "GB-T37439-2019",
    "GB/T 16904.1-2006": "GB-T16904.1-2006",
}


def C(value, unit="", comparator="=", raw=None, footnote_refs=None, **extra):
    if raw is None:
        raw = f"{value} {unit}".strip() if comparator == "=" else f"{comparator}{value} {unit}".strip()
    cell = {
        "value": str(value),
        "unit": unit,
        "comparator": comparator,
        "raw": raw,
        "footnote_refs": list(footnote_refs or []),
        "verified": True,
    }
    cell.update(extra)
    return cell


def build(
    *,
    standard_no: str,
    table_no: str,
    title: str,
    page: int,
    caption: str,
    columns: list[dict],
    rows: list[dict],
    clause_no: str,
    clause_path: list[str],
    row_dimensions: list[dict] | None = None,
    column_dimensions: list[dict] | None = None,
    footnotes: list[dict] | None = None,
    row_conditions: list[str] | None = None,
    continued_by: str | None = None,
    continues: str | None = None,
    ocr_notes: str = "",
    group: str = "",
) -> dict:
    cells = []
    for row_index, row in enumerate(rows, start=1):
        if not row.get("cells"):
            continue
        for column in columns:
            key = column["key"]
            if key not in row["cells"]:
                continue
            value = row["cells"][key]
            if not isinstance(value, dict):
                value = C(value, unit=column.get("unit", ""), comparator=column.get("comparator", "="))
            cell = {
                "row": row["label"],
                "row_idx": row_index,
                "col": value.get("col", column["label"]),
                "col_idx": columns.index(column) + 1,
                **value,
                "verified_against": f"PDF p{page} 人工目视",
            }
            if row.get("group"):
                cell["row_group"] = row["group"]
            if column.get("condition"):
                cell["col_condition"] = column["condition"]
            cells.append(cell)
    if row_dimensions is None:
        row_dimensions = [
            {"label": "项目", "values": [row["label"] for row in rows if row.get("cells")]}
        ]
    if column_dimensions is None:
        column_dimensions = [
            {"label": "列", "values": [column["label"] for column in columns]}
        ]
    return {
        "standard_no": standard_no,
        "table_no": table_no,
        "title": title,
        "page": page,
        "source_file": SRC[standard_no],
        "caption": caption,
        "clause_no": clause_no,
        "clause_path": clause_path,
        "column_dimensions": column_dimensions,
        "row_dimensions": row_dimensions,
        "cells": cells,
        "footnotes": list(footnotes or []),
        "row_conditions": list(row_conditions or []),
        "ocr_source": "markdown",
        "continues": continues,
        "continued_by": continued_by,
        "ocr_notes": ocr_notes,
        "group": group,
    }


# ---------------------------------------------------------------------------
# GB/T 2585-2021 表1 (p6 primary + p7 continuation)
# ---------------------------------------------------------------------------
col_2585_1 = [
    {"key": "g38", "label": "38 kg/m、43 kg/m 轨型", "unit": "mm"},
    {"key": "g50", "label": "50 kg/m、60 kg/m、75 kg/m 轨型", "unit": "mm"},
    {"key": "sample", "label": "样板图", "unit": ""},
]
foot_2585_1_p6 = [
    {"text": "50 kg/m 钢轨不要求。", "applies_to": ["轨冠饱满度"]},
    {"text": "钢轨腰厚在最小厚度点测量。", "applies_to": ["轨腰厚度"]},
]
rows_2585_1_p6 = [
    {"label": "轨头宽度（WH）", "group": "钢轨断面", "cells": {"g38": C("±0.5", "mm"), "g50": C("±0.5", "mm"), "sample": C("图 B.3")}},
    {"label": "轨冠饱满度ᵃ（C）", "group": "钢轨断面", "cells": {"g38": C("—"), "g50": C("+0.6/-0.5", "mm"), "sample": C("图 B.13")}},
    {"label": "轨腰厚度ᵇ（WT）", "group": "钢轨断面", "cells": {"g38": C("+1.0/-0.5", "mm"), "g50": C("+1.0/-0.5", "mm"), "sample": C("图 B.6")}},
    {"label": "接头夹板安装面高度（HF）", "group": "钢轨断面", "cells": {"g38": C("±0.6", "mm"), "g50": C("+0.6/-0.5", "mm"), "sample": C("图 B.5")}},
    {"label": "钢轨高度（H）", "group": "钢轨断面", "cells": {"g38": C("±0.8", "mm"), "g50": C("±0.6", "mm"), "sample": C("图 B.8")}},
    {"label": "轨底宽度（WF）", "group": "钢轨断面", "cells": {"g38": C("+1.0/-2.0", "mm"), "g50": C("+1.0/-1.5", "mm"), "sample": C("图 B.9")}},
    {"label": "轨底边缘厚度（TF）ᵇ", "group": "钢轨断面", "cells": {"g38": C("—"), "g50": C("+0.75/-0.5", "mm"), "sample": C("图 B.7")}},
    {"label": "断面不对称", "group": "外形", "cells": {"g38": C("±1.5", "mm"), "g50": C("±1.2", "mm"), "sample": C("图 B.4 a)、图 B.4 b)")}},
    {"label": "轨底凹入", "group": "外形", "cells": {"g38": C("0.4", "mm", "≤"), "g50": C("0.4", "mm", "≤"), "sample": C("—")}},
    {"label": "端面斜度—垂直方向", "group": "外形", "cells": {"g38": C("1.0", "mm", "≤"), "g50": C("0.8", "mm", "≤"), "sample": C("—")}},
    {"label": "端面斜度—水平方向", "group": "外形", "cells": {"g38": C("1.0", "mm", "≤"), "g50": C("0.8", "mm", "≤"), "sample": C("—")}},
    {"label": "端部弯曲（距轨端0 m～1.5 m内）—垂直方向（向上）", "group": "外形", "cells": {"g38": C("0.6", "mm/1.5 m", "≤"), "g50": C("0.6", "mm/1.5 m", "≤"), "sample": C("图 B.11")}},
    {"label": "端部弯曲（距轨端0 m～1.5 m内）—垂直方向（向下）", "group": "外形", "cells": {"g38": C("0.2", "mm", "≤", raw="e≤0.2 mm"), "g50": C("0.2", "mm", "≤", raw="e≤0.2 mm"), "sample": C("图 B.11")}},
    {"label": "端部弯曲（距轨端0 m～1.5 m内）—水平方向", "group": "外形", "cells": {"g38": C("0.7", "mm/1.5 m", "≤"), "g50": C("0.7", "mm/1.5 m", "≤"), "sample": C("图 B.11")}},
    {"label": "端部弯曲（距轨端1 m～2.5 m内）—垂直方向", "group": "外形", "cells": {"g38": C("0.5", "mm/1.5 m", "≤"), "g50": C("0.5", "mm/1.5 m", "≤"), "sample": C("图 B.11")}},
    {"label": "端部弯曲（距轨端1 m～2.5 m内）—水平方向", "group": "外形", "cells": {"g38": C("0.7", "mm/1.5 m", "≤"), "g50": C("0.7", "mm/1.5 m", "≤"), "sample": C("图 B.11")}},
    {"label": "轨身（除两轨端各1.5 m外）—垂直方向", "group": "外形", "cells": {"g38": C("—"), "g50": C("0.5 mm/3 m、0.4 mm/1 m", "", "≤", raw="≤0.5 mm/3 m、≤0.4 mm/1 m"), "sample": C("图 B.12")}},
    {"label": "轨身（除两轨端各1.5 m外）—水平方向", "group": "外形", "cells": {"g38": C("—"), "g50": C("0.6", "mm/1.5 m", "≤"), "sample": C("图 B.12")}},
    {"label": "钢轨全长—上弯曲和下弯曲", "group": "外形", "cells": {"g38": C("—"), "g50": C("10", "mm", "≤"), "sample": C("—")}},
    {"label": "钢轨全长—侧弯曲", "group": "外形", "cells": {"g38": C("—"), "g50": C("1 500", "m", "<", raw="弯曲半径（R）小于1 500 m"), "sample": C("—")}},
]
rows_2585_1_p7 = [
    {"label": "扭转—全长", "group": "外形", "cells": {"g38": C("2.5", "mm", "≤", raw="当钢轨轨头向上立在检测台上能看见明显的扭曲时，用塞尺测量钢轨端部轨底面与检测台面的间隙应不大于2.5 mm"), "g50": C("2.5", "mm", "≤", raw="当钢轨轨头向上立在检测台上能看见明显的扭曲时，用塞尺测量钢轨端部轨底面与检测台面的间隙应不大于2.5 mm"), "sample": C("图 B.12")}},
    {"label": "扭转—轨端ᵈ", "group": "外形", "cells": {"g38": C("0.6", "mm/1 m", "<"), "g50": C("0.6", "mm/1 m", "<"), "sample": C("图 B.12")}},
    {"label": "接头夹板安装斜度（以平行于接头夹板理论斜面的14 mm一段的倾斜为基准）（IF）", "group": "外形", "cells": {"g38": C("+1.0/-0.5", "mm"), "g50": C("±0.5", "mm"), "sample": C("图 B.5")}},
    {"label": "螺栓孔—直径", "group": "外形", "cells": {"g38": C("±0.8", "mm"), "g50": C("±0.8", "mm"), "sample": C("图 B.10")}},
    {"label": "螺栓孔—位置", "group": "外形", "cells": {"g38": C("±0.8", "mm"), "g50": C("±0.8", "mm"), "sample": C("图 B.10")}},
    {"label": "螺栓孔—直径和位置综合偏差", "group": "外形", "cells": {"g38": C("2.0", "mm"), "g50": C("2.0", "mm"), "sample": C("图 B.10")}},
]
foot_2585_1_p7 = foot_2585_1_p6 + [
    {"text": "以轨端断面为测量基准，用特制量规(扭曲尺，长1m)对轨底下表面的触点进行测量，触点中心与轨底边缘的距离为10 mm，触点接触表面面积为150 mm²～250 mm²，见图 B.12。", "applies_to": ["扭转—轨端"]},
    {"text": "有孔钢轨不要求检测轨端扭转。", "applies_to": ["扭转—全长"]},
]
tables = []
tables.append(build(
    standard_no="GB/T 2585-2021", table_no="表1", title="运营速度200 km/h以下钢轨尺寸和外形的允许偏差",
    page=6, caption="表 1 运营速度 200 km/h 以下钢轨尺寸和外形的允许偏差",
    columns=col_2585_1, rows=rows_2585_1_p6, clause_no="6.1.2", clause_path=["6", "6.1", "6.1.2"],
    footnotes=foot_2585_1_p6, row_conditions=["运营速度 200 km/h 以下的线路用钢轨；按 38 kg/m、43 kg/m 与 50 kg/m、60 kg/m、75 kg/m 两组轨型分列。"],
    continued_by="表1(续)", ocr_notes="旧 OCR 把多处 ≤ 识别为 <；单元格按 PDF p6 目视核对。",
))
tables.append(build(
    standard_no="GB/T 2585-2021", table_no="表1(续)", title="运营速度200 km/h以下钢轨尺寸和外形的允许偏差（续）",
    page=7, caption="表 1（续）", columns=col_2585_1, rows=rows_2585_1_p7,
    clause_no="6.1.2", clause_path=["6", "6.1", "6.1.2"], footnotes=foot_2585_1_p7,
    row_conditions=["表1的续表"], continues="表1", ocr_notes="续表按 PDF p7 目视核对。",
))

# ---------------------------------------------------------------------------
# GB/T 2585-2021 表2 (p7 primary + p8 continuation)
# ---------------------------------------------------------------------------
col_2585_2 = [
    {"key": "g60", "label": "60 kg/m 轨型", "unit": "mm"},
    {"key": "sample", "label": "样板图", "unit": ""},
]
rows_2585_2_p7 = [
    {"label": "轨头宽度（WH）", "group": "钢轨断面", "cells": {"g60": C("±0.5", "mm"), "sample": C("图 B.3")}},
    {"label": "轨冠饱满度（C）", "group": "钢轨断面", "cells": {"g60": C("+0.6/-0.3", "mm"), "sample": C("图 B.13")}},
    {"label": "轨腰厚度ᵃ（WT）", "group": "钢轨断面", "cells": {"g60": C("+1.0/-0.5", "mm"), "sample": C("图 B.6")}},
    {"label": "接头夹板安装面高度（HF）", "group": "钢轨断面", "cells": {"g60": C("+0.6/-0.5", "mm"), "sample": C("图 B.5")}},
    {"label": "钢轨高度（H）", "group": "钢轨断面", "cells": {"g60": C("±0.6", "mm"), "sample": C("图 B.8")}},
    {"label": "轨底宽度（WF）", "group": "钢轨断面", "cells": {"g60": C("±1.0", "mm"), "sample": C("图 B.9")}},
    {"label": "轨底边缘厚度（TF）", "group": "钢轨断面", "cells": {"g60": C("+0.75/-0.5", "mm"), "sample": C("图 B.7")}},
    {"label": "断面不对称", "group": "外形", "cells": {"g60": C("±1.2", "mm"), "sample": C("图 B.4 a)、图 B.4 b)")}},
    {"label": "轨底凹入", "group": "外形", "cells": {"g60": C("0.3", "mm", "≤"), "sample": C("—")}},
    {"label": "端面斜度—垂直方向", "group": "外形", "cells": {"g60": C("0.6", "mm", "≤"), "sample": C("—")}},
    {"label": "端面斜度—水平方向", "group": "外形", "cells": {"g60": C("0.6", "mm", "≤"), "sample": C("—")}},
]
rows_2585_2_p8 = [
    {"label": "端部弯曲（距轨端0 m～1.5 m内）—垂直方向（向上）", "group": "外形", "cells": {"g60": C("0 m～1 m：≤0.3 mm/1 m；0 m～1.5 m：≤0.35 mm/1.5 m", "", raw="0 m～1 m：≤0.3 mm/1 m；0 m～1.5 m：≤0.35 mm/1.5 m"), "sample": C("图 B.11")}},
    {"label": "端部弯曲（距轨端0 m～1.5 m内）—垂直方向（向下）", "group": "外形", "cells": {"g60": C("0.2", "m", "≤", raw="e≤0.2 m"), "sample": C("图 B.11")}},
    {"label": "端部弯曲（距轨端0 m～1.5 m内）—水平方向", "group": "外形", "cells": {"g60": C("0 m～1 m：≤0.4 mm/1 m；0 m～1.5 m：≤0.5 mm/1.5 m", "", raw="0 m～1 m：≤0.4 mm/1 m；0 m～1.5 m：≤0.5 mm/1.5 m"), "sample": C("图 B.11")}},
    {"label": "端部弯曲（距轨端1 m～2.5 m内）—垂直方向", "group": "外形", "cells": {"g60": C("0.3", "mm/1.5 m", "≤"), "sample": C("图 B.11")}},
    {"label": "端部弯曲（距轨端1 m～2.5 m内）—水平方向", "group": "外形", "cells": {"g60": C("0.5", "mm/1.5 m", "≤"), "sample": C("图 B.11")}},
    {"label": "轨身（除两轨端各1.5 m外）—垂直方向", "group": "外形", "cells": {"g60": C("≤0.3 mm/3 m、≤0.2 mm/1 m", "", raw="≤0.3 mm/3 m、≤0.2 mm/1 m"), "sample": C("图 B.12")}},
    {"label": "轨身（除两轨端各1.5 m外）—水平方向", "group": "外形", "cells": {"g60": C("0.45", "mm/1.5 m", "≤"), "sample": C("图 B.12")}},
    {"label": "钢轨全长—上弯曲和下弯曲", "group": "外形", "cells": {"g60": C("10", "mm", "≤"), "sample": C("—")}},
    {"label": "钢轨全长—侧弯曲", "group": "外形", "cells": {"g60": C("1 500", "m", ">", raw="弯曲半径（R）大于1 500 m"), "sample": C("—")}},
    {"label": "扭转—全长", "group": "外形", "cells": {"g60": C("2.5", "mm", "≤", raw="当钢轨轨头向上立在检测台上能看见明显的扭曲时，用塞尺测量钢轨端部轨底面与检测台面的间隙应不大于2.5 mm"), "sample": C("图 B.12")}},
    {"label": "扭转—轨端ᵇ", "group": "外形", "cells": {"g60": C("0.45", "mm/1 m", "≤"), "sample": C("图 B.12")}},
    {"label": "螺栓孔—直径", "group": "外形", "cells": {"g60": C("±0.7", "mm"), "sample": C("图 B.10")}},
    {"label": "螺栓孔—位置", "group": "外形", "cells": {"g60": C("±0.7", "mm"), "sample": C("图 B.10")}},
    {"label": "螺栓孔—直径和位置综合偏差", "group": "外形", "cells": {"g60": C("2.0", "mm"), "sample": C("图 B.10")}},
]
foot_2585_2 = [
    {"text": "钢轨腰厚在最小厚度点测量。", "applies_to": ["轨腰厚度"]},
    {"text": "以轨端断面为测量基准，用特制量规(扭曲尺，长1m)对轨底下表面的触点进行测量，触点中心与轨底边缘的距离为10 mm，触点接触表面面积为150 mm²～250 mm²，见图 B.12。", "applies_to": ["扭转—轨端"]},
]
tables.append(build(
    standard_no="GB/T 2585-2021", table_no="表2", title="运营速度200 km/h及以上钢轨尺寸和外形的允许偏差",
    page=7, caption="表 2 运营速度 200 km/h 及以上钢轨尺寸和外形的允许偏差",
    columns=col_2585_2, rows=rows_2585_2_p7, clause_no="6.1.2", clause_path=["6", "6.1", "6.1.2"],
    footnotes=foot_2585_2[:1], row_conditions=["运营速度 200 km/h 及以上的线路用钢轨；仅 60 kg/m 轨型。"],
    continued_by="表2(续)", ocr_notes="旧 OCR 缺少部分符号；按 PDF p7 目视核对。单位 m 的行按 PDF 原文照录。",
))
tables.append(build(
    standard_no="GB/T 2585-2021", table_no="表2(续)", title="运营速度200 km/h及以上钢轨尺寸和外形的允许偏差（续）",
    page=8, caption="表 2（续）", columns=col_2585_2, rows=rows_2585_2_p8,
    clause_no="6.1.2", clause_path=["6", "6.1", "6.1.2"], footnotes=foot_2585_2,
    row_conditions=["表2的续表"], continues="表2",
    ocr_notes="按 PDF p8 目视核对；该页“垂直方向（向下）”原值为 e≤0.2 m（表1同项为 mm），照录未改。",
))

# ---------------------------------------------------------------------------
# GB/T 2585-2021 表6 (p11)
# ---------------------------------------------------------------------------
col_2585_6 = [
    {"key": "grade", "label": "牌号"},
    {"key": "rm", "label": "抗拉强度（Rm）/N/mm²"},
    {"key": "elongation", "label": "断后伸长率ᵃ（A）/%"},
    {"key": "hardness", "label": "轨头顶面中心线硬度（HBW10/3000）/HBW"},
]
rows_2585_6 = [
    {"label": "U71Mn", "cells": {"grade": C("U71Mn"), "rm": C("≥880"), "elongation": C("≥10"), "hardness": C("260～300", "HBW", "range", lower_bound="260", upper_bound="300")}},
    {"label": "U75V", "cells": {"grade": C("U75V"), "rm": C("≥980"), "elongation": C("≥10"), "hardness": C("280～320", "HBW", "range", lower_bound="280", upper_bound="320")}},
    {"label": "U77MnCr", "cells": {"grade": C("U77MnCr"), "rm": C("≥980"), "elongation": C("≥9"), "hardness": C("290～330", "HBW", "range", lower_bound="290", upper_bound="330")}},
    {"label": "U78CrV", "cells": {"grade": C("U78CrV"), "rm": C("≥1 080"), "elongation": C("≥9"), "hardness": C("310～360", "HBW", "range", lower_bound="310", upper_bound="360")}},
    {"label": "U76CrRE", "cells": {"grade": C("U76CrRE"), "rm": C("≥1 080"), "elongation": C("≥9"), "hardness": C("310～360", "HBW", "range", lower_bound="310", upper_bound="360")}},
]
tables.append(build(
    standard_no="GB/T 2585-2021", table_no="表6", title="热轧钢轨的力学性能", page=11,
    caption="表6 热轧钢轨的力学性能", columns=col_2585_6, rows=rows_2585_6,
    clause_no="7.4.1", clause_path=["7", "7.4", "7.4.1"],
    footnotes=[{"text": "若在热锯样轨上取样检验力学性能时，断后伸长率A的试验结果可比规定值降低1%（绝对值）。", "applies_to": ["断后伸长率"]}],
    row_conditions=["热轧钢轨牌号"], ocr_notes="按 PDF p11 目视核对。",
))

# ---------------------------------------------------------------------------
# GB/T 5599-2019 表4 / 表5 / 表7 / 表8 (p11/p12)
# ---------------------------------------------------------------------------
col_5599_4 = [
    {"key": "vehicle", "label": "车种"},
    {"key": "curve", "label": "曲线半径250 m≤R≤400 m；侧向通过9#、12#道岔"},
    {"key": "other", "label": "其他线路（曲线半径R>400 m）"},
]
rows_5599_4 = [
    {"label": "客车、动车组", "cells": {"vehicle": C("客车、动车组"), "curve": C("1.0", "", "≤"), "other": C("0.8", "", "≤")}},
    {"label": "机车", "cells": {"vehicle": C("机车"), "curve": C("0.9", "", "≤"), "other": C("0.8", "", "≤")}},
    {"label": "货车", "cells": {"vehicle": C("货车"), "curve": C("1.2", "", "≤"), "other": C("1.0", "", "≤")}},
]
tables.append(build(
    standard_no="GB/T 5599-2019", table_no="表4", title="脱轨系数评定限值表", page=11,
    caption="表 4 脱轨系数评定限值表", columns=col_5599_4, rows=rows_5599_4,
    clause_no="10.1.1.2", clause_path=["10", "10.1", "10.1.1", "10.1.1.2"],
    row_conditions=["曲线半径250 m≤R≤400 m，侧向通过9#、12#道岔", "其他线路（曲线半径R>400 m）"],
    ocr_notes="按 PDF p11 目视核对。",
))

def stability_rows(values):
    rows = []
    for grade, upper, lower, lower_cmp, judgement, raw in values:
        cell = C(upper, "", "≤", raw=raw, lower_bound=lower, lower_comparator=lower_cmp)
        rows.append({"label": grade, "cells": {"grade": C(grade), "index": cell, "judgement": C(judgement)}})
    return rows

col_stability = [
    {"key": "grade", "label": "平稳性等级"},
    {"key": "index", "label": "平稳性指标W"},
    {"key": "judgement", "label": "评定"},
]
tables.append(build(
    standard_no="GB/T 5599-2019", table_no="表5", title="客车和动车组平稳性指标等级表", page=12,
    caption="表 5 客车和动车组平稳性指标等级表", columns=col_stability,
    rows=stability_rows([
        ("1级", "2.50", None, None, "优", "W≤2.50"),
        ("2级", "2.75", "2.50", "<", "良好", "2.50<W≤2.75"),
        ("3级", "3.00", "2.75", "<", "合格", "2.75<W≤3.00"),
    ]),
    clause_no="10.3.1.2", clause_path=["10", "10.3", "10.3.1", "10.3.1.2"],
    row_conditions=["客车和动车组"], ocr_notes="旧OCR把≤识别为<；按 PDF p12 目视核对。",
))
tables.append(build(
    standard_no="GB/T 5599-2019", table_no="表7", title="机车平稳性指标等级表", page=12,
    caption="表 7 机车平稳性指标等级表", columns=col_stability,
    rows=stability_rows([
        ("1级", "2.75", None, None, "优", "W≤2.75"),
        ("2级", "3.10", "2.75", "<", "良好", "2.75<W≤3.10"),
        ("3级", "3.45", "3.10", "<", "合格", "3.10<W≤3.45"),
    ]),
    clause_no="10.3.1.2", clause_path=["10", "10.3", "10.3.1", "10.3.1.2"],
    row_conditions=["机车"], ocr_notes="旧OCR把≤识别为<；按 PDF p12 目视核对。",
))
col_5599_8 = [
    {"key": "grade", "label": "舒适度等级"},
    {"key": "index", "label": "舒适度指标"},
    {"key": "judgement", "label": "评定"},
]
rows_5599_8 = [
    {"label": "1级", "cells": {"grade": C("1级"), "index": C("1.5", "", "<", raw="N_MV<1.5"), "judgement": C("非常舒适")}},
    {"label": "2级", "cells": {"grade": C("2级"), "index": C("2.5", "", "<", raw="1.5≤N_MV<2.5", lower_bound="1.5", lower_comparator="≤"), "judgement": C("舒适")}},
    {"label": "3级", "cells": {"grade": C("3级"), "index": C("3.5", "", "<", raw="2.5≤N_MV<3.5", lower_bound="2.5", lower_comparator="≤"), "judgement": C("一般")}},
    {"label": "4级", "cells": {"grade": C("4级"), "index": C("4.5", "", "<", raw="3.5≤N_MV<4.5", lower_bound="3.5", lower_comparator="≤"), "judgement": C("不舒适")}},
    {"label": "5级", "cells": {"grade": C("5级"), "index": C("4.5", "", "≥", raw="N_MV≥4.5"), "judgement": C("非常不舒适")}},
]
tables.append(build(
    standard_no="GB/T 5599-2019", table_no="表8", title="客车和动车组舒适度等级表", page=12,
    caption="表 8 客车和动车组舒适度等级表", columns=col_5599_8, rows=rows_5599_8,
    clause_no="10.3.2.2", clause_path=["10", "10.3", "10.3.2", "10.3.2.2"],
    footnotes=[{"text": "动力集中动车组的动力车除外。", "applies_to": ["表8"]}],
    row_conditions=["客车和动车组（动力集中动车组的动力车除外）"], ocr_notes="按 PDF p12 目视核对。",
))

# ---------------------------------------------------------------------------
# GB/T 16904.2-2025 表2 (p10) and 表3 (p13 primary + p14 continuation)
# ---------------------------------------------------------------------------
col_16904_2_2 = [
    {"key": "part", "label": "部位"},
    {"key": "error", "label": "最大允许误差", "unit": "mm"},
]
rows_16904_2_2 = [
    {"label": "距轨面高350 mm以上部分垂向尺寸", "cells": {"part": C("距轨面高350 mm以上部分垂向尺寸"), "error": C("0～4.0", "mm", "range", raw="0～4.0", lower_bound="0", upper_bound="4.0")}},
    {"label": "距轨面高350 mm以上部分横向尺寸", "cells": {"part": C("距轨面高350 mm以上部分横向尺寸"), "error": C("-0.5～+2.0", "mm", "range", raw="−0.5～+2.0", lower_bound="-0.5", upper_bound="+2.0")}},
    {"label": "距轨面高350 mm以下部分垂向尺寸", "cells": {"part": C("距轨面高350 mm以下部分垂向尺寸"), "error": C("±0.7", "mm")}},
    {"label": "距轨面高350 mm以下部分横向尺寸", "cells": {"part": C("距轨面高350 mm以下部分横向尺寸"), "error": C("±1.3", "mm")}},
]
tables.append(build(
    standard_no="GB/T 16904.2-2025", table_no="表2", title="限界仪示值误差要求", page=10,
    caption="表 2 限界仪示值误差要求", columns=col_16904_2_2, rows=rows_16904_2_2,
    clause_no="5.12", clause_path=["5", "5.12"],
    row_conditions=["限界仪示值误差；单位 mm"], ocr_notes="按 PDF p10 目视核对；OCR 的“—”负号按 PDF 核对。",
))

col_16904_2_3 = [
    {"key": "serial", "label": "序号"},
    {"key": "item", "label": "试验项目"},
    {"key": "gauge", "label": "分类—限界规"},
    {"key": "instrument", "label": "分类—限界仪"},
    {"key": "type", "label": "型式检验"},
    {"key": "factory", "label": "出厂检验"},
    {"key": "tech", "label": "技术要求对应章条号"},
    {"key": "test", "label": "试验方法对应章条号"},
]
rows_16904_2_3_p13 = [
    {"label": "外观检查", "cells": {"serial": C("1"), "item": C("外观检查"), "gauge": C("√"), "instrument": C("√"), "type": C("√"), "factory": C("√"), "tech": C("5.2、5.3"), "test": C("6.1")}},
    {"label": "区段线路检查", "cells": {"serial": C("2"), "item": C("区段线路检查"), "gauge": C("√"), "instrument": C("√"), "type": C("√"), "factory": C("—"), "tech": C("5.4"), "test": C("6.2")}},
    {"label": "护轨几何参数测量", "cells": {"serial": C("3"), "item": C("护轨几何参数测量"), "gauge": C("√"), "instrument": C("√"), "type": C("√"), "factory": C("—"), "tech": C("5.5"), "test": C("6.3")}},
    {"label": "地基及框架检查", "cells": {"serial": C("4"), "item": C("地基及框架检查"), "gauge": C("√"), "instrument": C("√"), "type": C("√"), "factory": C("—"), "tech": C("5.6"), "test": C("6.4")}},
    {"label": "测量或工作范围检查", "cells": {"serial": C("5"), "item": C("测量或工作范围检查"), "gauge": C("√"), "instrument": C("√"), "type": C("√"), "factory": C("√"), "tech": C("5.7"), "test": C("6.5")}},
    {"label": "限界规工作面表面粗糙度检查", "cells": {"serial": C("6"), "item": C("限界规工作面表面粗糙度检查"), "gauge": C("√"), "instrument": C("—"), "type": C("√"), "factory": C("√"), "tech": C("5.8"), "test": C("6.6")}},
    {"label": "限界规叶板直线度测量", "cells": {"serial": C("7"), "item": C("限界规叶板直线度测量"), "gauge": C("√"), "instrument": C("—"), "type": C("√"), "factory": C("√"), "tech": C("5.9"), "test": C("6.7")}},
]
rows_16904_2_3_p14 = [
    {"label": "限界规叶板复位误差测量", "cells": {"serial": C("8"), "item": C("限界规叶板复位误差测量"), "gauge": C("√"), "instrument": C("—"), "type": C("√"), "factory": C("√"), "tech": C("5.10"), "test": C("6.8")}},
    {"label": "工作平面与线路中心的垂直度测量", "cells": {"serial": C("9"), "item": C("工作平面与线路中心的垂直度测量"), "gauge": C("√"), "instrument": C("√"), "type": C("√"), "factory": C("√"), "tech": C("5.11"), "test": C("6.9")}},
    {"label": "垂向尺寸和横向尺寸测量", "cells": {"serial": C("10"), "item": C("垂向尺寸和横向尺寸测量"), "gauge": C("√"), "instrument": C("√"), "type": C("√"), "factory": C("√"), "tech": C("5.12"), "test": C("6.10")}},
    {"label": "电源适应性试验", "cells": {"serial": C("11"), "item": C("电源适应性试验"), "gauge": C("—"), "instrument": C("√"), "type": C("√"), "factory": C("√"), "tech": C("5.13"), "test": C("6.11")}},
    {"label": "环境适应性试验", "cells": {"serial": C("12"), "item": C("环境适应性试验"), "gauge": C("—"), "instrument": C("√"), "type": C("√"), "factory": C("—"), "tech": C("5.14"), "test": C("6.12")}},
]
tables.append(build(
    standard_no="GB/T 16904.2-2025", table_no="表3", title="出厂检验及型式检验项目", page=13,
    caption="表 3 出厂检验及型式检验项目", columns=col_16904_2_3, rows=rows_16904_2_3_p13,
    clause_no="7.1", clause_path=["7", "7.1"],
    row_conditions=["限界规/限界仪分类", "型式检验/出厂检验", "√表示需要试验项目，—表示不需要试验项目"],
    continued_by="表3(续)", ocr_notes="按 PDF p13 目视核对。",
))
tables.append(build(
    standard_no="GB/T 16904.2-2025", table_no="表3(续)", title="出厂检验及型式检验项目（续）", page=14,
    caption="表 3 出厂检验及型式检验项目（续）", columns=col_16904_2_3, rows=rows_16904_2_3_p14,
    clause_no="7.1", clause_path=["7", "7.1"],
    footnotes=[{"text": "“√”表示需要试验项目，“—”表示不需要试验项目。", "applies_to": ["表3"]}],
    row_conditions=["表3的续表"], continues="表3", ocr_notes="按 PDF p14 目视核对。",
))

# ---------------------------------------------------------------------------
# GB/T 37330-2019 表2 (p6 primary + p7 continuation)
# ---------------------------------------------------------------------------
col_37330_2 = [
    {"key": "serial", "label": "序号"},
    {"key": "item", "label": "检验项目"},
    {"key": "v_le", "label": "速度小于或等于200 km/h"},
    {"key": "v_gt", "label": "速度大于200 km/h"},
    {"key": "form", "label": "检验数量—型式检验（根）"},
    {"key": "factory", "label": "检验数量—出厂检验（每批）（根）"},
    {"key": "klass", "label": "检验项别"},
]
def row37330(label, serial, item, le, gt, form, factory, klass, group=""):
    return {"label": label, "group": group, "cells": {
        "serial": C(serial), "item": C(item), "v_le": C(le, "mm") if le is not None else None,
        "v_gt": C(gt, "mm") if gt is not None else None,
        "form": C(form), "factory": C(factory), "klass": C(klass)}}
# Remove keys with None cells in build by using helper that skips None.
# We instead write explicit rows below.
rows_37330_2_p6 = [
    {"label": "长度/mm", "group": "各部尺寸偏差", "cells": {"serial": C("1"), "item": C("长度/mm"), "v_le": C("±10", "mm"), "v_gt": C("±10", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "高度/mm", "group": "各部尺寸偏差", "cells": {"serial": C("2"), "item": C("高度/mm"), "v_le": C("-3～+5", "mm"), "v_gt": C("-3～+5", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "承轨面宽度ᵃ/mm", "group": "各部尺寸偏差", "cells": {"serial": C("3"), "item": C("承轨面宽度ᵃ/mm"), "v_le": C("±2.0", "mm"), "v_gt": C("±2.0", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "两承轨槽外侧底脚间距离/mm", "group": "预留孔或预埋套管（不含桥枕护轨）", "cells": {"serial": C("4"), "item": C("两承轨槽外侧底脚间距离/mm"), "v_le": C("±2.0", "mm"), "v_gt": C("-1.5～+1.0", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "同一承轨槽底脚间距离ᵃ/mm", "group": "预留孔或预埋套管（不含桥枕护轨）", "cells": {"serial": C("4"), "item": C("同一承轨槽底脚间距离ᵃ/mm"), "v_le": C("±1.5", "mm"), "v_gt": C("0～+1.0", "mm"), "form": C("20"), "factory": C("—"), "klass": C("B")}},
    {"label": "距承轨面120 mm深处预留孔（套管）偏离中心线距离/mm", "group": "预留孔或预埋套管（不含桥枕护轨）", "cells": {"serial": C("4"), "item": C("距承轨面120 mm深处预留孔（套管）偏离中心线距离/mm"), "v_le": C("6", "mm"), "v_gt": C("2", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "预留孔上孔直径/mm", "group": "预留孔或预埋套管（不含桥枕护轨）", "cells": {"serial": C("4"), "item": C("预留孔上孔直径/mm"), "v_le": C("±3", "mm"), "v_gt": C("—"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "承轨槽底脚夹角ᵃ", "group": "预留孔或预埋套管（不含桥枕护轨）", "cells": {"serial": C("4"), "item": C("承轨槽底脚夹角ᵃ"), "v_le": C("0°～+1.0°"), "v_gt": C("0°～+1.0°"), "form": C("20"), "factory": C("—"), "klass": C("B")}},
    {"label": "桥枕—承轨槽底脚至预留孔（套管）中心距离/mm", "group": "预留孔或预埋套管（不含桥枕护轨）", "cells": {"serial": C("4"), "item": C("承轨槽底脚至预留孔（套管）中心距离/mm"), "v_le": C("±2", "mm"), "v_gt": C("±2", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "套管下沉/mm", "group": "预留孔或预埋套管（不含桥枕护轨）", "cells": {"serial": C("4"), "item": C("套管下沉/mm"), "v_le": C("2.0", "mm"), "v_gt": C("2.0", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "同一承轨槽两套管间距/mm", "group": "预留孔或预埋套管（不含桥枕护轨）", "cells": {"serial": C("4"), "item": C("同一承轨槽两套管间距/mm"), "v_le": C("±1.0", "mm"), "v_gt": C("±1.0", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "预埋铁座—两轨底外侧预埋铁座间距离/mm", "group": "预埋铁座", "cells": {"serial": C("4"), "item": C("两轨底外侧预埋铁座间距离/mm"), "v_le": C("-1.0～+1.5", "mm"), "v_gt": C("-1.0～+1.5", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("A")}},
    {"label": "预埋铁座—同一轨底内外侧预埋铁座间距离/mm", "group": "预埋铁座", "cells": {"serial": C("4"), "item": C("同一轨底内外侧预埋铁座间距离/mm"), "v_le": C("-0.5～+1.5", "mm"), "v_gt": C("-0.5～+1.5", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("A")}},
    {"label": "预埋铁座—预埋铁座台面至轨枕面高度/mm", "group": "预埋铁座", "cells": {"serial": C("4"), "item": C("预埋铁座台面至轨枕面高度/mm"), "v_le": C("±0.8", "mm"), "v_gt": C("±0.8", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("A")}},
    {"label": "预埋铁座—预埋铁座孔顶距轨枕面高度/mm", "group": "预埋铁座", "cells": {"serial": C("4"), "item": C("预埋铁座孔顶距轨枕面高度/mm"), "v_le": C("±0.8", "mm"), "v_gt": C("±0.8", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("A")}},
    {"label": "上排预应力钢丝保护层/mm", "group": "各部尺寸偏差", "cells": {"serial": C("5"), "item": C("上排预应力钢丝保护层/mm"), "v_le": C("±3", "mm"), "v_gt": C("±3", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
]
rows_37330_2_p7 = [
    {"label": "上下排最外侧预应力钢丝之间距离/mm", "group": "各部尺寸偏差", "cells": {"serial": C("6"), "item": C("上下排最外侧预应力钢丝之间距离/mm"), "v_le": C("±2", "mm"), "v_gt": C("±2", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "承轨面平面（不含桥枕护轨的承轨面）—轨底坡", "group": "各部尺寸偏差", "cells": {"serial": C("7"), "item": C("承轨面平面（不含桥枕护轨的承轨面）—轨底坡"), "v_le": C("1.0", "mm/300 mm", "≤"), "v_gt": C("0.5", "mm/300 mm", "≤"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "保持轨距的两承轨面之间的相对扭曲/mm", "group": "各部尺寸偏差", "cells": {"serial": C("8"), "item": C("保持轨距的两承轨面之间的相对扭曲/mm"), "v_le": C("—"), "v_gt": C("0.7", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "轨底凹形花纹深度/mm", "group": "各部尺寸偏差", "cells": {"serial": C("9"), "item": C("轨底凹形花纹深度/mm"), "v_le": C("-5～+3", "mm"), "v_gt": C("-5～+3", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "桥枕护轨—两护轨承轨槽外侧底脚间距离/mm", "group": "桥枕护轨", "cells": {"serial": C("10"), "item": C("两护轨承轨槽外侧底脚间距离/mm"), "v_le": C("±3.0", "mm"), "v_gt": C("±2.0", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "桥枕护轨—同一护轨承轨槽底脚间距离ᵃ/mm", "group": "桥枕护轨", "cells": {"serial": C("10"), "item": C("同一护轨承轨槽底脚间距离ᵃ/mm"), "v_le": C("±2.0", "mm"), "v_gt": C("±2.0", "mm"), "form": C("20"), "factory": C("—"), "klass": C("B")}},
    {"label": "桥枕护轨—承轨槽底脚至预留孔中心距离/mm", "group": "桥枕护轨", "cells": {"serial": C("10"), "item": C("承轨槽底脚至预留孔中心距离/mm"), "v_le": C("±2.0", "mm"), "v_gt": C("±2.0", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "桥枕护轨—距承轨面120 mm深处预留孔偏离中心线距离/mm", "group": "桥枕护轨", "cells": {"serial": C("10"), "item": C("距承轨面120 mm深处预留孔偏离中心线距离/mm"), "v_le": C("6", "mm"), "v_gt": C("6", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "电容枕—电容槽宽度/mm", "group": "电容枕电容槽和导线槽", "cells": {"serial": C("11"), "item": C("电容槽宽度/mm"), "v_le": C("±5", "mm"), "v_gt": C("±5", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "电容枕—电容槽长度/mm", "group": "电容枕电容槽和导线槽", "cells": {"serial": C("11"), "item": C("电容槽长度/mm"), "v_le": C("±5", "mm"), "v_gt": C("±5", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "电容枕—电容槽深度/mm", "group": "电容枕电容槽和导线槽", "cells": {"serial": C("11"), "item": C("电容槽深度/mm"), "v_le": C("±5", "mm"), "v_gt": C("±5", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "电容枕—电容槽中心偏离/mm", "group": "电容枕电容槽和导线槽", "cells": {"serial": C("11"), "item": C("电容槽中心偏离/mm"), "v_le": C("±5", "mm"), "v_gt": C("±5", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "电容枕—导线槽深度/mm", "group": "电容枕电容槽和导线槽", "cells": {"serial": C("11"), "item": C("导线槽深度/mm"), "v_le": C("±3", "mm"), "v_gt": C("±3", "mm"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "电容枕—导线槽倾斜", "group": "电容枕电容槽和导线槽", "cells": {"serial": C("11"), "item": C("导线槽倾斜"), "v_le": C("8", "mm/全长"), "v_gt": C("8", "mm/全长"), "form": C("20"), "factory": C("10"), "klass": C("C")}},
    {"label": "电容枕—钉孔位置偏差/mm", "group": "电容枕电容槽和导线槽", "cells": {"serial": C("11"), "item": C("钉孔位置偏差/mm"), "v_le": C("±1.0", "mm"), "v_gt": C("±1.0", "mm"), "form": C("20"), "factory": C("10"), "klass": C("B")}},
    {"label": "承轨面表面缺陷（气孔、粘皮、麻面等）/mm", "group": "外观质量", "cells": {"serial": C("12"), "item": C("承轨面表面缺陷（气孔、粘皮、麻面等）/mm"), "v_le": C("长度：≤20，深度：≤5", "mm"), "v_gt": C("长度：≤10，深度：≤5", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("B")}},
    {"label": "其他部位表面缺陷（气孔、粘皮、麻面等）/mm", "group": "外观质量", "cells": {"serial": C("13"), "item": C("其他部位表面缺陷（气孔、粘皮、麻面等）/mm"), "v_le": C("长度：≤100，深度：≤10", "mm"), "v_gt": C("长度：≤50，深度：≤5", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("C")}},
    {"label": "端部掉角/mm", "group": "外观质量", "cells": {"serial": C("14"), "item": C("端部掉角/mm"), "v_le": C("长度：≤100", "mm"), "v_gt": C("长度：≤50", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("C")}},
    {"label": "端部露筋/mm", "group": "外观质量", "cells": {"serial": C("15"), "item": C("端部露筋/mm"), "v_le": C("≤10", "mm"), "v_gt": C("≤10", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("B")}},
    {"label": "承轨面箍筋和螺旋筋外露", "group": "外观质量", "cells": {"serial": C("16"), "item": C("承轨面箍筋和螺旋筋外露"), "v_le": C("不允许"), "v_gt": C("不允许"), "form": C("20"), "factory": C("全检"), "klass": C("B")}},
    {"label": "预埋件允许堵孔数", "group": "外观质量", "cells": {"serial": C("17"), "item": C("预埋件允许堵孔数"), "v_le": C("不允许"), "v_gt": C("不允许"), "form": C("20"), "factory": C("全检"), "klass": C("B")}},
    {"label": "有挡肩枕挡肩中部120 mm宽度内表面油肩、粉肩或磕肩/mm", "group": "外观质量", "cells": {"serial": C("18"), "item": C("有挡肩枕挡肩中部120 mm宽度内表面油肩、粉肩或磕肩/mm"), "v_le": C("长度：≤10，深度：≤2", "mm"), "v_gt": C("长度：≤10，深度：≤2", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("B")}},
    {"label": "电容枕—电容槽和导线槽表面粘皮、麻面/mm", "group": "电容枕", "cells": {"serial": C("19"), "item": C("电容槽和导线槽表面粘皮、麻面/mm"), "v_le": C("长度：≤80，（深度或高度）：≤5", "mm"), "v_gt": C("长度：≤80，（深度或高度）：≤5", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("C")}},
    {"label": "电容枕—导线槽外端混凝土掉角、破损/mm", "group": "电容枕", "cells": {"serial": C("19"), "item": C("导线槽外端混凝土掉角、破损/mm"), "v_le": C("长度：≤50，深度：≤5", "mm"), "v_gt": C("长度：≤50，深度：≤5", "mm"), "form": C("20"), "factory": C("全检"), "klass": C("C")}},
    {"label": "电容枕—电容槽和导线槽预埋连接螺母堵孔", "group": "电容枕", "cells": {"serial": C("19"), "item": C("电容槽和导线槽预埋连接螺母堵孔"), "v_le": C("无"), "v_gt": C("无"), "form": C("20"), "factory": C("全检"), "klass": C("C")}},
    {"label": "标志", "group": "外观质量", "cells": {"serial": C("20"), "item": C("标志"), "v_le": C("—"), "v_gt": C("—"), "form": C("20"), "factory": C("全检"), "klass": C("A")}},
]
tables.append(build(
    standard_no="GB/T 37330-2019", table_no="表2", title="轨枕各部尺寸偏差和外观质量要求", page=6,
    caption="表 2 轨枕各部尺寸偏差和外观质量要求", columns=col_37330_2, rows=rows_37330_2_p6,
    clause_no="4.3.1", clause_path=["4", "4.3", "4.3.1"],
    footnotes=[{"text": "在新钢模进厂和型式检验时检查。", "applies_to": ["承轨面宽度", "承轨槽底脚夹角", "同一承轨槽底脚间距离"]}],
    row_conditions=["速度小于或等于200 km/h", "速度大于200 km/h", "桥枕、电容枕等不同结构"],
    continued_by="表2(续)", ocr_notes="按 PDF p6 目视核对；跨两列合并的数值按两列同值展开。",
))
tables.append(build(
    standard_no="GB/T 37330-2019", table_no="表2(续)", title="轨枕各部尺寸偏差和外观质量要求（续）", page=7,
    caption="表 2（续）", columns=col_37330_2, rows=rows_37330_2_p7,
    clause_no="4.3.1", clause_path=["4", "4.3", "4.3.1"], continues="表2",
    row_conditions=["表2的续表"], ocr_notes="按 PDF p7 目视核对；外观质量与桥枕/电容枕行按表内结构展开。",
))

# ---------------------------------------------------------------------------
# GB/T 37439-2019 表4 (p11 primary + p12 continuation)
# ---------------------------------------------------------------------------
col_37439_4 = [
    {"key": "serial", "label": "项次"},
    {"key": "item", "label": "项目"},
    {"key": "quality", "label": "质量要求", "unit": "mm"},
    {"key": "q_gt", "label": "质量要求—L>16 m", "unit": "mm", "condition": "L>16 m"},
    {"key": "q_le", "label": "质量要求—L≤16 m", "unit": "mm", "condition": "L≤16 m"},
    {"key": "note", "label": "说明"},
]
def R37439(serial, label, group, **cells):
    data = {"serial": C(serial), "item": C(label)}
    data.update(cells)
    return {"label": label, "group": group, "cells": data}

rows_37439_4_p11 = [
    R37439("1", "梁体及封锚混凝土外观", "外观", quality=C("平整密实，整洁，不露筋，无空洞，无石子堆垒，桥面流水畅通。对空洞、蜂窝、漏浆、硬伤掉角等缺陷，需修整并养护到规定强度。蜂窝深度不大于5 mm，长度不大于10 mm，不多于5个/m²"), note=C("目测、仪器测量")),
    R37439("2", "梁体表面裂纹", "外观", quality=C("桥面保护层、挡砟墙、端隔墙、遮板、封锚处等，不应有宽度大于0.2 mm的表面裂纹，其他部位梁体表面不允许有裂纹"), note=C("目测、仪器测量")),
    R37439("3", "桥梁全长", "产品外形尺寸", q_gt=C("±20", "mm", raw="±20 mm(L>16 m)"), q_le=C("±10", "mm", raw="±10 mm(L≤16 m)"), note=C("检查桥面及底板两侧")),
    R37439("3", "桥梁跨度", "产品外形尺寸", q_gt=C("±20", "mm", raw="±20 mm(L>16 m)"), q_le=C("±10", "mm", raw="±10 mm(L≤16 m)"), note=C("检查L/4、跨中、3L/4和梁两端")),
    R37439("3", "桥面及防护墙内侧宽度", "产品外形尺寸", quality=C("±10", "mm"), note=C("检查L/4、跨中、3L/4和梁两端")),
    R37439("3", "腹板厚度", "产品外形尺寸", quality=C("+10/-5", "mm"), note=C("检查L/4、跨中、3L/4和梁两端")),
    R37439("3", "底板宽度", "产品外形尺寸", quality=C("±5", "mm"), note=C("检查L/4、跨中、3L/4和梁两端")),
    R37439("3", "桥面外侧偏离设计位置", "产品外形尺寸", quality=C("10", "mm"), note=C("从支座螺栓中心放线，引向桥面")),
    R37439("3", "梁高", "产品外形尺寸", quality=C("+10/-5", "mm"), note=C("检查两端")),
    R37439("3", "梁体上拱度", "产品外形尺寸", quality=C("箱梁：不大于L/3 000；T梁：不大于L/2 000"), note=C("终张拉后30 d时")),
    R37439("3", "顶、底板厚", "产品外形尺寸", quality=C("+10/0", "mm"), note=C("检查最大误差处")),
    R37439("3", "隔墙中心位置", "产品外形尺寸", quality=C("±5", "mm"), note=C("检查最大误差处")),
    R37439("3", "隔墙厚度", "产品外形尺寸", quality=C("+20/0", "mm"), note=C("检查最大误差处")),
    R37439("3", "防护墙厚度", "产品外形尺寸", quality=C("±5", "mm"), note=C("检查最大误差处")),
    R37439("3", "表面倾斜偏差", "产品外形尺寸", quality=C("3", "mm/m", "≤"), note=C("检查两端，抽查腹板")),
    R37439("3", "梁面平整度", "产品外形尺寸", quality=C("3", "mm/m", "≤"), note=C("检查L/4、跨中、3L/4和梁两端")),
]
rows_37439_4_p12 = [
    R37439("3", "保护层厚度", "产品外形尺寸", quality=C("在90%保证率下不小于设计值"), note=C("梁跨中、梁两端的顶板顶底面、底板顶底面、两腹板内外侧面、梁两端面、挡砟墙侧面和顶面各20点")),
    R37439("3", "底板顶面平整度", "产品外形尺寸", quality=C("10", "mm/m", "≤"), note=C("检查L/4、跨中、3L/4和梁两端")),
    R37439("4", "桥面预留钢筋偏差", "预埋件", quality=C("±10", "mm")),
    R37439("4", "人行道套筒—横向及竖向间距偏差", "预埋件", quality=C("±1", "mm")),
    R37439("4", "人行道套筒—对角螺孔间距偏差", "预埋件", quality=C("±2", "mm")),
    R37439("4", "人行道套筒—钢板平整度", "预埋件", quality=C("1", "mm")),
    R37439("4", "T型钢位置偏差", "预埋件", quality=C("3", "mm")),
    R37439("4", "接触网支柱预埋件偏差", "预埋件", quality=C("±10", "mm")),
    R37439("4", "箱梁—防落梁预埋板位置偏差", "预埋件", quality=C("±10", "mm")),
    R37439("4", "声（风）屏障预埋件偏差", "预埋件", quality=C("±10", "mm")),
    R37439("4", "无砟轨道预埋件", "预埋件", quality=C("±10", "mm")),
    R37439("4", "伸缩缝预埋件偏差", "预埋件", quality=C("±10", "mm")),
    R37439("4", "检查梯拉手预埋件偏差", "预埋件", quality=C("±10", "mm")),
    R37439("4", "泄水管位置偏差", "预埋件", quality=C("±10", "mm")),
    R37439("4", "支座板—每块边缘高差", "预埋件", quality=C("1", "mm", "≤")),
    R37439("4", "支座板—支座中心线偏离设计位置", "预埋件", quality=C("3", "mm", "≤")),
    R37439("4", "支座板—螺栓孔", "预埋件", quality=C("垂直梁底板")),
    R37439("4", "支座板—螺栓孔中心偏差", "预埋件", quality=C("2", "mm", "≤")),
    R37439("4", "支座板—外露底面", "预埋件", quality=C("平整无损、无飞边、无空腹声、防锈处理符合设计要求"), note=C("目测、敲击")),
    R37439("5", "防水层", "其他", quality=C("按本标准中有关规定"), note=C("目测、仪器测量")),
    R37439("6", "施工原始记录、制造技术证明书", "其他", quality=C("完整正确，签章齐全"), note=C("目测")),
    R37439("7", "桥牌", "其他", quality=C("位置正确，安装牢固，生产许可证等标识齐全完整"), note=C("目测")),
]
tables.append(build(
    standard_no="GB/T 37439-2019", table_no="表4", title="预制梁产品外观、尺寸极限偏差及其他质量要求", page=11,
    caption="表 4 预制梁产品外观、尺寸极限偏差及其他质量要求", columns=col_37439_4, rows=rows_37439_4_p11,
    clause_no="3.4.8", clause_path=["3", "3.4", "3.4.8"],
    row_conditions=["L>16 m", "L≤16 m", "箱梁/T梁", "产品外观、外形尺寸、预埋件、防水层等项次"],
    continued_by="表4(续)", ocr_notes="按 PDF p11 目视核对；L 条件拆成两列，便于条件取值。",
))
tables.append(build(
    standard_no="GB/T 37439-2019", table_no="表4(续)", title="预制梁产品外观、尺寸极限偏差及其他质量要求（续）", page=12,
    caption="表 4（续）", columns=col_37439_4, rows=rows_37439_4_p12,
    clause_no="3.4.8", clause_path=["3", "3.4", "3.4.8"], continues="表4",
    row_conditions=["表4的续表"], ocr_notes="按 PDF p12 目视核对。",
))

# ---------------------------------------------------------------------------
# GB/T 16904.1-2006 表1 (p3)
# ---------------------------------------------------------------------------
col_16904_1_1 = [
    {"key": "load", "label": "装载情况"},
    {"key": "empty", "label": "空车"},
    {"key": "full", "label": "全整备"},
]
rows_16904_1_1 = [
    {"label": "燃料（柴油或煤）", "cells": {"load": C("燃料（柴油或煤）"), "empty": C("空"), "full": C("满")}},
    {"label": "砂", "cells": {"load": C("砂"), "empty": C("空"), "full": C("满")}},
    {"label": "水（工质水或冷却水）", "cells": {"load": C("水（工质水或冷却水）"), "empty": C("空"), "full": C("正常位")}},
    {"label": "柴油机用机油", "cells": {"load": C("柴油机用机油"), "empty": C("正常位"), "full": C("正常位")}},
    {"label": "液力传动或变速箱机油", "cells": {"load": C("液力传动或变速箱机油"), "empty": C("正常位"), "full": C("正常位")}},
    {"label": "其他润滑油脂", "cells": {"load": C("其他润滑油脂"), "empty": C("正常位"), "full": C("正常位")}},
    {"label": "随车工具", "cells": {"load": C("随车工具"), "empty": C("全套工具"), "full": C("全套工具")}},
    {"label": "乘务员", "cells": {"load": C("乘务员"), "empty": C("无"), "full": C("定员")}},
]
tables.append(build(
    standard_no="GB/T 16904.1-2006", table_no="表1", title="内燃机车及蒸汽机车空车及全整备状态", page=3,
    caption="表 1 内燃机车及蒸汽机车空车及全整备状态", columns=col_16904_1_1, rows=rows_16904_1_1,
    clause_no="3.2.3", clause_path=["3", "3.2", "3.2.3"],
    row_conditions=["内燃机车及蒸汽机车", "空车状态与全整备状态"],
    ocr_notes="旧 OCR 漏了乘务员的“空车”格“无”，且燃料/砂两行缺失；按 PDF p3 目视补齐。",
))


def file_name(table: dict) -> str:
    stem = STEM[table["standard_no"]]
    number = table["table_no"]
    canonical = number.split("(")[0]
    if canonical.startswith("表"):
        canonical = canonical[1:]
    suffix = "_2" if "续" in number else ""
    return f"{stem}_table{canonical}{suffix}.json"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    registry = []
    for table in tables:
        name = file_name(table)
        (OUT / name).write_text(
            json.dumps(table, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        verified = sum(1 for cell in table["cells"] if cell.get("verified"))
        registry.append(
            {
                "standard_no": table["standard_no"],
                "table_no": table["table_no"],
                "canonical_table_no": table["table_no"].split("(")[0],
                "title": table["title"],
                "file": f"data/tables/{name}",
                "page": table["page"],
                "clause_no": table["clause_no"],
                "row_dimensions": [item["label"] for item in table["row_dimensions"]],
                "column_dimensions": [item["label"] for item in table["column_dimensions"]],
                "cell_count": len(table["cells"]),
                "verified_count": verified,
                "verified_ratio": round(verified / max(1, len(table["cells"])), 4),
                "continues": table["continues"],
                "continued_by": table["continued_by"],
            }
        )
    payload = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "unique_table_count": len(
            {(entry["standard_no"], entry["canonical_table_no"]) for entry in registry}
        ),
        "part_count": len(registry),
        "tables": registry,
        "by_key": {
            f"{entry['standard_no']}|{entry['table_no']}": entry for entry in registry
        },
    }
    (ROOT / "data" / "table_registry.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote", len(tables), "table files; unique tables", len({r["canonical_table_no"] for r in registry}))
    for entry in registry:
        print(entry["standard_no"], entry["table_no"], entry["cell_count"], entry["verified_ratio"])


if __name__ == "__main__":
    main()
