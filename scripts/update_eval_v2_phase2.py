"""Apply the Phase-2 eval_v2 revision (version 2026.12.16-2).

Only the changes explicitly allowed by the Phase-2 specification are made:
6 paraphrase rewrites, 2 wording fixes, 8 condition-choice questions and
the evaluation-set version marker in the corpus manifest.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
EVAL = ROOT / "tests" / "data" / "eval_v2.jsonl"
MANIFEST = ROOT / "data" / "corpus_manifest.json"
VERSION = "2026.12.16-2"

QUESTION_OVERRIDES = {
    "E-V2-069": "一节车厢横着量，最宽能做到多少毫米？",
    "E-V2-076": "每米三十八或四十三公斤的那种铁轨，出厂时一根通常截成哪两档长度？",
    "E-V2-078": "做水泥枕时，用的水泥最差得达到什么标号？",
    "E-V2-079": "水泥枕反复冻了又化，验收时要求达到哪个等级？",
    "E-V2-080": "梁里拉的钢丝，断了几根或者滑了，最多允许占多大比例还算合格？",
    "E-V2-082": "检查仪表显示尺寸时，最小能分辨到多少毫米？",
}

NEW_QUESTIONS = [
    {
        "id": "E-V2-123",
        "category": "limit_value",
        "difficulty": "hard",
        "question": "运营速度200 km/h以下时，75 kg/m轨型钢轨的轨头宽度与钢轨高度允许偏差分别是多少？",
        "expected_standard": "GB/T 2585-2021",
        "expected_clause": "6.1.2",
        "expected_page": 6,
        "expected_table": "表1",
        "expected_answer": "±0.5 mm；±0.6 mm",
        "expected_keywords": ["±0.5 mm", "±0.6 mm", "钢轨高度"],
        "answerable": True,
        "source_tier": "A",
        "source_file": "markdown/GB-T2585-2021.md",
        "notes": (
            "规格原建议为“表1：75 kg/m轨、v>200 km/h列的轨头宽度偏差”，但PDF表1只覆盖"
            "运营速度200 km/h以下、表2才覆盖200 km/h及以上且仅60 kg/m轨型，且轨头宽度在"
            "两组轨型列中同为±0.5 mm，无法构成条件选择题。本题据表1真实行列条件命制，"
            "保留轨头宽度并增加随列变化的钢轨高度（75 kg/m所在组为±0.6 mm）。"
        ),
        "expected_row_condition": "轨头宽度（WH）与钢轨高度（H）",
        "expected_col_condition": "75 kg/m轨型（50 kg/m、60 kg/m、75 kg/m组）；运营速度200 km/h以下",
    },
    {
        "id": "E-V2-124",
        "category": "limit_value",
        "difficulty": "hard",
        "question": "GB/T 2585-2021 表1中，运营速度200 km/h以下时，38 kg/m轨型与60 kg/m轨型的钢轨高度允许偏差分别是多少？",
        "expected_standard": "GB/T 2585-2021",
        "expected_clause": "6.1.2",
        "expected_page": 6,
        "expected_table": "表1",
        "expected_answer": "±0.8 mm；±0.6 mm",
        "expected_keywords": ["±0.8 mm", "±0.6 mm", "钢轨高度"],
        "answerable": True,
        "source_tier": "A",
        "source_file": "markdown/GB-T2585-2021.md",
        "notes": "PDF 表1：钢轨高度在38 kg/m、43 kg/m组为±0.8 mm，在50 kg/m、60 kg/m、75 kg/m组为±0.6 mm。",
        "expected_row_condition": "钢轨高度（H）",
        "expected_col_condition": "38 kg/m、43 kg/m轨型 与 50 kg/m、60 kg/m、75 kg/m轨型；运营速度200 km/h以下",
    },
    {
        "id": "E-V2-125",
        "category": "limit_value",
        "difficulty": "hard",
        "question": "GB/T 5599-2019 表5中，客车和动车组平稳性指标评为2级（良好）时，W值不得超过多少？",
        "expected_standard": "GB/T 5599-2019",
        "expected_clause": "10.3.1.2",
        "expected_page": 12,
        "expected_table": "表5",
        "expected_answer": "2.75",
        "expected_keywords": ["2.75", "平稳性指标"],
        "answerable": True,
        "source_tier": "A",
        "source_file": "markdown/GB-T5599-2019.md",
        "notes": "PDF 表5：2级为2.50<W≤2.75；OCR 把≤识别为<。答案取上限2.75。",
        "expected_row_condition": "客车和动车组，平稳性等级2级（良好）",
        "expected_col_condition": "平稳性指标W",
    },
    {
        "id": "E-V2-126",
        "category": "limit_value",
        "difficulty": "hard",
        "question": "GB/T 5599-2019 表4中，货车在曲线半径250 m≤R≤400 m（含侧向通过9#、12#道岔）时，脱轨系数Q/P的评定限值是多少？",
        "expected_standard": "GB/T 5599-2019",
        "expected_clause": "10.1.1.2",
        "expected_page": 11,
        "expected_table": "表4",
        "expected_answer": "1.2",
        "expected_keywords": ["1.2", "脱轨系数"],
        "answerable": True,
        "source_tier": "A",
        "source_file": "markdown/GB-T5599-2019.md",
        "notes": "规格建议的按速度分档只出现在10.1.1.3正文（轮重减载率）；表4按车种与曲线半径分档，本题据表4实际行列条件命制。",
        "expected_row_condition": "货车",
        "expected_col_condition": "曲线半径250 m≤R≤400 m；侧向通过9#、12#道岔",
    },
    {
        "id": "E-V2-127",
        "category": "limit_value",
        "difficulty": "hard",
        "question": "GB/T 37439-2019 表4中，预制梁跨度L>16 m时，桥梁全长的允许偏差是多少？",
        "expected_standard": "GB/T 37439-2019",
        "expected_clause": "3.4.8",
        "expected_page": 11,
        "expected_table": "表4",
        "expected_answer": "±20 mm",
        "expected_keywords": ["±20 mm", "桥梁全长"],
        "answerable": True,
        "source_tier": "A",
        "source_file": "markdown/GB-T37439-2019.md",
        "notes": "PDF 表4：桥梁全长±20 mm(L>16 m)；±10 mm(L≤16 m)。OCR 把≤识别为<。",
        "expected_row_condition": "桥梁全长",
        "expected_col_condition": "L>16 m",
    },
    {
        "id": "E-V2-128",
        "category": "limit_value",
        "difficulty": "hard",
        "question": "GB/T 37330-2019 表2中，运营速度大于200 km/h时，桥枕两护轨承轨槽外侧底脚间距离的极限偏差是多少？",
        "expected_standard": "GB/T 37330-2019",
        "expected_clause": "4.3.1",
        "expected_page": 7,
        "expected_table": "表2",
        "expected_answer": "±2.0",
        "expected_keywords": ["±2.0", "两护轨承轨槽外侧底脚间距离"],
        "answerable": True,
        "source_tier": "A",
        "source_file": "markdown/GB-T37330-2019.md",
        "notes": "PDF 表2（续）：桥枕该行在速度大于200 km/h列为±2.0 mm，在速度小于或等于200 km/h列为±3.0 mm。",
        "expected_row_condition": "桥枕护轨—两护轨承轨槽外侧底脚间距离",
        "expected_col_condition": "速度大于200 km/h",
    },
    {
        "id": "E-V2-129",
        "category": "limit_value",
        "difficulty": "hard",
        "question": "GB/T 16904.2-2025 表2中，限界仪在距轨面高350 mm以上部分的垂向尺寸最大允许误差是多少（单位：mm）？",
        "expected_standard": "GB/T 16904.2-2025",
        "expected_clause": "5.12",
        "expected_page": 10,
        "expected_table": "表2",
        "expected_answer": "0～4.0",
        "expected_keywords": ["0～4.0", "350 mm以上部分垂向尺寸"],
        "answerable": True,
        "source_tier": "A",
        "source_file": "markdown/GB-T16904.2-2025.md",
        "notes": "规格要求“不同型号检查装置”，实际表2按部位（距轨面高350 mm以上/以下）和垂向/横向分档；本题据实取值，单位mm见表头。",
        "expected_row_condition": "距轨面高350 mm以上部分垂向尺寸",
        "expected_col_condition": "最大允许误差（限界仪示值误差要求）",
    },
    {
        "id": "E-V2-130",
        "category": "limit_value",
        "difficulty": "hard",
        "question": "GB/T 16904.1-2006 表1中，被检内燃机车及蒸汽机车在全整备状态下，乘务员的装载情况是什么？",
        "expected_standard": "GB/T 16904.1-2006",
        "expected_clause": "3.2.3",
        "expected_page": 3,
        "expected_table": "表1",
        "expected_answer": "定员",
        "expected_keywords": ["定员", "乘务员"],
        "answerable": True,
        "source_tier": "A",
        "source_file": "markdown/GB-T16904.1-2006.md",
        "notes": "规格要求“某一行的限值”，但表1是内燃机车及蒸汽机车空车/全整备装载状态表，无数字限值；本题据实命制条件选择题。PDF 表1：乘务员空车为“无”，全整备为“定员”。",
        "expected_row_condition": "乘务员",
        "expected_col_condition": "全整备",
    },
]


def main() -> None:
    cases = [
        json.loads(line)
        for line in EVAL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = [case for case in cases if case["id"] not in {item["id"] for item in NEW_QUESTIONS}]
    by_id = {case["id"]: case for case in cases}
    for case_id, question in QUESTION_OVERRIDES.items():
        if case_id not in by_id:
            raise SystemExit(f"missing case {case_id}")
        by_id[case_id]["question"] = question
    existing_ids = {case["id"] for case in cases}
    for item in NEW_QUESTIONS:
        if item["id"] in existing_ids:
            raise SystemExit(f"case already exists: {item['id']}")
        cases.append(item)
    if len(cases) != 130:
        raise SystemExit(f"expected 130 cases, got {len(cases)}")
    counts = Counter(case["category"] for case in cases)
    expected = {
        "standard_lookup": 12,
        "clause_lookup": 20,
        "limit_value": 33,
        "scope": 10,
        "paraphrase": 15,
        "version_status": 10,
        "amendment": 5,
        "negative": 25,
    }
    if dict(counts) != expected:
        raise SystemExit(f"counts mismatch: {dict(counts)}")
    for item in NEW_QUESTIONS:
        for field in ("expected_table", "expected_row_condition", "expected_col_condition"):
            if not item[field]:
                raise SystemExit(f"{item['id']} missing {field}")
    EVAL.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["eval_v2_version"] = VERSION
    manifest["eval_v2_question_count"] = len(cases)
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("wrote", EVAL, "cases", len(cases), "version", VERSION)


if __name__ == "__main__":
    main()
