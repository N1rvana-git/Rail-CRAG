"""Rebuild param_synonyms with explicit glossary/manual provenance (T5)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
ALIASES = ROOT / "data" / "aliases.json"
GLOSSARY = ROOT / "data" / "glossary.json"

MANUAL = [
    {
        "canonical": "最小曲线半径",
        "variants": ["最小曲线半径", "曲线半径"],
        "basis": "Phase 1 人工维护；依据 GB/T 5599-2019 7.2.3、表2、表3（第7页）",
    },
    {
        "canonical": "脱轨系数",
        "variants": ["脱轨系数", "Q/P"],
        "basis": "依据 GB/T 5599-2019 9.1.2.2（第10页）",
    },
    {
        "canonical": "轮重减载率",
        "variants": ["轮重减载率", "轮重减载率限值", "△P/P"],
        "basis": "依据 GB/T 5599-2019 9.1.3.2（第10页）",
    },
    {
        "canonical": "轨头宽度",
        "variants": ["轨头宽度", "WH"],
        "basis": "依据 GB/T 2585-2021 表1（第6页）",
    },
    {
        "canonical": "钢轨高度",
        "variants": ["钢轨高度", "H"],
        "basis": "依据 GB/T 2585-2021 表1（第6页）",
    },
    {
        "canonical": "抗冻等级",
        "variants": ["抗冻等级", "F300", "F 300"],
        "basis": "依据 GB/T 37330-2019 4.3.3（第8页）",
    },
    {
        "canonical": "标准轨距",
        "variants": ["标准轨距", "1 435 mm 标准轨距"],
        "basis": "依据 GB 146.1-2020 第1章（第3页）",
    },
]


def main() -> None:
    aliases = json.loads(ALIASES.read_text(encoding="utf-8"))
    glossary = json.loads(GLOSSARY.read_text(encoding="utf-8"))
    existing = {item.get("canonical"): item for item in aliases.get("param_synonyms") or []}
    synonyms: list[dict] = []
    seen = set()
    for entry in glossary.get("entries") or []:
        canonical = entry["term"]
        variants = []
        for candidate in [canonical, entry.get("term_en")]:
            if candidate and candidate not in variants:
                variants.append(candidate)
        old = existing.get(canonical)
        if old:
            for variant in old.get("variants") or []:
                if variant not in variants:
                    variants.append(variant)
        synonyms.append(
            {
                "canonical": canonical,
                "variants": variants,
                "source": "glossary",
                "basis": entry["source"],
                "standard_no": entry["standard_no"],
                "clause": entry["clause"],
                "page": entry["page"],
            }
        )
        seen.add(canonical)
    for manual in MANUAL:
        synonyms.append(
            {
                "canonical": manual["canonical"],
                "variants": list(manual["variants"]),
                "source": "manual",
                "basis": manual["basis"],
            }
        )
        seen.add(manual["canonical"])
    aliases["generated_from"] = (
        "data/glossary.json（术语章） + data/standards_meta.json + "
        "Phase 1 人工同义关系（source=manual 均带 basis）"
    )
    aliases["param_synonyms"] = synonyms
    ALIASES.write_text(json.dumps(aliases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("param_synonyms", len(synonyms), "glossary", sum(1 for x in synonyms if x["source"] == "glossary"),
          "manual", sum(1 for x in synonyms if x["source"] == "manual"))


if __name__ == "__main__":
    main()
