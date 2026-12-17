"""Extract/verify T4 cover fields for the 8 A-tier standards."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
META = ROOT / "data" / "standards_meta.json"
OUT = ROOT / "data" / "standards_cover.json"

COVERS = {
    "GB 146.1-2020": {
        "title_zh": "标准轨距铁路限界 第1部分：机车车辆限界",
        "title_en": "Gauge for standard gauge railways—Part 1: Rolling stock gauge",
        "ics": ["45.060.01"],
        "ics_raw": "45.060.01",
        "publish_date": "2020-10-11",
        "implement_date": "2021-05-01",
        "replaces": "GB 146.1—1983",
        "replaces_normalized": "GB 146.1-1983",
        "issuers": ["国家市场监督管理总局", "国家标准化管理委员会"],
    },
    "GB 146.2-2020": {
        "title_zh": "标准轨距铁路限界 第2部分：建筑限界",
        "title_en": "Gauge for standard gauge railways—Part 2: Structure gauge",
        "ics": ["93.100"],
        "ics_raw": "93.100",
        "publish_date": "2020-10-11",
        "implement_date": "2021-05-01",
        "replaces": "GB 146.2—1983",
        "replaces_normalized": "GB 146.2-1983",
        "issuers": ["国家市场监督管理总局", "国家标准化管理委员会"],
    },
    "GB/T 5599-2019": {
        "title_zh": "机车车辆动力学性能评定及试验鉴定规范",
        "title_en": "Specification for dynamic performance assessment and testing verification of rolling stock",
        "ics": ["45.060.01"],
        "ics_raw": "45.060.01",
        "publish_date": "2019-12-10",
        "implement_date": "2020-07-01",
        "replaces": "GB/T 5599—1985",
        "replaces_normalized": "GB/T 5599-1985",
        "issuers": ["国家市场监督管理总局", "国家标准化管理委员会"],
    },
    "GB/T 2585-2021": {
        "title_zh": "铁路用热轧钢轨",
        "title_en": "Hot-rolled steel rails for railway",
        "ics": ["77.140.60", "45.080"],
        "ics_raw": "77.140.60;45.080",
        "publish_date": "2021-03-09",
        "implement_date": "2021-10-01",
        "replaces": "GB/T 2585—2007",
        "replaces_normalized": "GB/T 2585-2007",
        "issuers": ["国家市场监督管理总局", "国家标准化管理委员会"],
    },
    "GB/T 16904.1-2006": {
        "title_zh": "标准轨距铁路机车车辆限界检查 第1部分：检查方法",
        "title_en": "Checking of rolling stock clearance for standard gauge railways—Part 1: Methods for inspecting",
        "ics": ["45.060.01"],
        "ics_raw": "45.060.01",
        "publish_date": "2006-12-14",
        "implement_date": "2007-05-01",
        "replaces": "GB/T 16904.1—1997",
        "replaces_normalized": "GB/T 16904.1-1997",
        "issuers": ["中华人民共和国国家质量监督检验检疫总局", "中国国家标准化管理委员会"],
    },
    "GB/T 16904.2-2025": {
        "title_zh": "标准轨距铁路机车车辆限界检查 第2部分：检查装置",
        "title_en": "Checking of rolling stock clearance for standard gauge railways—Part 2: Inspection device",
        "ics": ["45.060.01"],
        "ics_raw": "45.060.01",
        "publish_date": "2025-12-31",
        "implement_date": "2026-07-01",
        "replaces": "GB/T 16904.2—2006",
        "replaces_normalized": "GB/T 16904.2-2006",
        "issuers": ["国家市场监督管理总局", "国家标准化管理委员会"],
    },
    "GB/T 37330-2019": {
        "title_zh": "有砟轨道轨枕 混凝土枕",
        "title_en": "Sleeper for ballasted track—Concrete sleeper",
        "ics": ["45.080"],
        "ics_raw": "45.080",
        "publish_date": "2019-03-25",
        "implement_date": "2019-07-01",
        "replaces": "无",
        "replaces_normalized": "",
        "issuers": ["国家市场监督管理总局", "中国国家标准化管理委员会"],
    },
    "GB/T 37439-2019": {
        "title_zh": "高速铁路预制后张法预应力混凝土简支梁",
        "title_en": "Precast post-tensioned prestressed concrete simply-supported beam of high-speed railway",
        "ics": ["45.040"],
        "ics_raw": "45.040",
        "publish_date": "2019-05-10",
        "implement_date": "2019-12-01",
        "replaces": "无",
        "replaces_normalized": "",
        "issuers": ["国家市场监督管理总局", "中国国家标准化管理委员会"],
    },
}


def main() -> None:
    entries = json.loads(META.read_text(encoding="utf-8"))
    by_no = {entry.get("standard_no"): entry for entry in entries}
    normalized = []
    for standard_no, cover in COVERS.items():
        entry = by_no.get(standard_no)
        if entry is None:
            raise SystemExit(f"missing metadata entry: {standard_no}")
        payload = {
            **cover,
            "verified_against": "PDF p1 人工目视核对 + markdown p1 转录",
            "verified": True,
        }
        entry["cover"] = payload
        normalized.append({"standard_no": standard_no, **payload})
    META.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "covers": normalized,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("updated", len(normalized), "cover entries")


if __name__ == "__main__":
    main()
