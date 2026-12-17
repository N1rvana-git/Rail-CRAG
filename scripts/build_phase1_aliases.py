"""Build data/aliases.json (T3) from standards_meta plus curated synonyms."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
META = ROOT / "data" / "standards_meta.json"
OUT = ROOT / "data" / "aliases.json"

meta = json.loads(META.read_text(encoding="utf-8"))

standard_aliases: list[dict[str, str]] = []
seen: set[tuple[str, str]] = set()
for entry in meta:
    for alias in entry.get("aliases") or []:
        key = (alias, entry["standard_no"])
        if key in seen:
            continue
        seen.add(key)
        standard_aliases.append(
            {
                "alias": alias,
                "canonical": entry["standard_no"],
                "source": entry["source_url"],
            }
        )

param_synonyms = [
    {
        "canonical": "最小曲线半径",
        "variants": ["曲线半径", "最小曲线半径"],
        "source": "GB/T 5599-2019 7.2.3、表2、表3（第7页）",
    },
    {
        "canonical": "Rmin",
        "variants": ["Rmin"],
        "source": "manual",
    },
    {
        "canonical": "燃弧率",
        "variants": ["燃弧率", "燃弧率限值"],
        "source": "manual",
    },
    {
        "canonical": "建筑限界",
        "variants": ["建筑限界", "structure gauge"],
        "source": "GB 146.2-2020 2.1（第3页）",
    },
    {
        "canonical": "机车车辆限界",
        "variants": ["机车车辆限界", "rolling stock gauge"],
        "source": "GB 146.1-2020 3.1（第3页）",
    },
    {
        "canonical": "脱轨系数",
        "variants": ["脱轨系数", "Q/P"],
        "source": "GB/T 5599-2019 9.1.2.2（第10页）",
    },
    {
        "canonical": "轮重减载率",
        "variants": ["轮重减载率", "轮重减载率限值", "△P/P"],
        "source": "GB/T 5599-2019 9.1.3.2（第10页）",
    },
    {
        "canonical": "轨头宽度",
        "variants": ["轨头宽度", "WH"],
        "source": "GB/T 2585-2021 表1（第6页）、附录B.3",
    },
    {
        "canonical": "钢轨高度",
        "variants": ["钢轨高度", "H"],
        "source": "GB/T 2585-2021 表1（第6页）",
    },
    {
        "canonical": "抗冻等级",
        "variants": ["抗冻等级", "F300", "F 300"],
        "source": "GB/T 37330-2019 4.3.3（第8页）",
    },
    {
        "canonical": "标准轨距",
        "variants": ["标准轨距", "1 435 mm 标准轨距"],
        "source": "GB 146.1-2020 第1章（第3页）",
    },
]

part_aliases = [
    {
        "canonical": "CR400AF",
        "variants": ["CR400AF", "CR400AF型", "复兴号CR400AF"],
        "source": "manual",
    },
    {
        "canonical": "CRTS III",
        "variants": ["CRTS III", "CRTS Ⅲ", "CRTSIII", "CRTS Ⅲ型板式无砟轨道"],
        "source": "manual",
    },
    {
        "canonical": "车限-1A",
        "variants": ["车限-1A", "车限1A", "机车车辆上部限界"],
        "source": "GB 146.1-2020 4.2、图1（第3页）",
    },
    {
        "canonical": "车限-1B",
        "variants": ["车限-1B", "车限1B"],
        "source": "GB 146.1-2020 7.2.1（第6页）",
    },
    {
        "canonical": "车限-1C",
        "variants": ["车限-1C", "车限1C"],
        "source": "GB 146.1-2020 7.2.2（第6页）",
    },
    {
        "canonical": "建限-1",
        "variants": ["建限-1", "建限1"],
        "source": "GB 146.2-2020 4.1.1.1（第3页）",
    },
    {
        "canonical": "建限-3",
        "variants": ["建限-3", "建限3"],
        "source": "GB 146.2-2020 5.1.1（第9页）",
    },
    {
        "canonical": "建限-4",
        "variants": ["建限-4", "建限4"],
        "source": "GB 146.2-2020 6.1（第10页）",
    },
    {
        "canonical": "隧限-1",
        "variants": ["隧限-1", "隧限1"],
        "source": "GB 146.2-2020 4.2.1（第5页）",
    },
    {
        "canonical": "桥限-1",
        "variants": ["桥限-1", "桥限1"],
        "source": "GB 146.2-2020 4.3.1（第7页）",
    },
    {
        "canonical": "60 kg/m 钢轨",
        "variants": ["60 kg/m 钢轨", "60kg/m钢轨", "60kg/m", "60轨"],
        "source": "GB/T 2585-2021 6.1.1（第6页）",
    },
    {
        "canonical": "60N 钢轨",
        "variants": ["60N", "60N 钢轨", "60N钢轨"],
        "source": "GB/T 2585-2021 6.1.1（第6页）",
    },
]

payload = {
    "corpus_version": "2026.12.16-1",
    "generated_from": "data/standards_meta.json + curated synonym list; entries marked source=manual are not verified against a section of the current A corpus",
    "standard_aliases": standard_aliases,
    "param_synonyms": param_synonyms,
    "part_aliases": part_aliases,
}
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("standard_aliases", len(standard_aliases))
print("param_synonyms", len(param_synonyms))
print("part_aliases", len(part_aliases))

# Phase 2 replaces param_synonyms with glossary/manual-with-basis entries.
# Rerun that step here so the Phase-1 builder stays reproducible.
try:
    import sys

    sys.path.insert(0, str(OUT.parents[1] / "scripts"))
    from build_phase2_aliases import main as _apply_phase2_aliases

    _apply_phase2_aliases()
except Exception as exc:  # noqa: BLE001
    print("Phase-2 alias revision was not applied:", exc)
