"""Select and verify 30 four-level clauses for the T2.3 sample."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
TREES = ROOT / "data" / "clause_tree"
OUT = ROOT / "docs" / "phase2_clause_sample30.json"


def main() -> None:
    deep: list[tuple[str, dict, dict[str, dict]]] = []
    for path in sorted(TREES.glob("GB*.json")):
        tree = json.loads(path.read_text(encoding="utf-8"))
        by_clause = {node["clause_no"]: node for node in tree["nodes"]}
        for node in tree["nodes"]:
            if node.get("node_type") == "clause" and len(str(node["clause_no"]).split(".")) >= 4:
                deep.append((tree["standard_no"], tree, by_clause, node))
    # Spread the sample across standards: take every Nth item from each.
    by_standard: dict[str, list[tuple[str, dict, dict, dict]]] = {}
    for item in deep:
        by_standard.setdefault(item[0], []).append(item)
    sample: list[dict] = []
    targets = {"GB/T 5599-2019": 15, "GB/T 2585-2021": 12, "GB 146.2-2020": 3}
    for standard_no, count in targets.items():
        items = by_standard.get(standard_no, [])
        if not items:
            continue
        if len(items) <= count:
            chosen = items
        else:
            step = len(items) / count
            chosen = [items[int(index * step)] for index in range(count)]
        for _std, tree, by_clause, node in chosen:
            components = str(node["clause_no"]).split(".")
            expected_parent = ".".join(components[:-1])
            parent = by_clause.get(node.get("parent") or "")
            record = {
                "standard_no": standard_no,
                "clause_no": node["clause_no"],
                "parent": node.get("parent"),
                "parent_title": node.get("parent_title"),
                "page_start": node.get("page_start"),
                "page_end": node.get("page_end"),
                "parent_page_start": parent.get("page_start") if parent else None,
                "parent_page_end": parent.get("page_end") if parent else None,
                "depth": node.get("depth"),
                "depth_uncertain": node.get("depth_uncertain"),
                "check_parent_prefix": node.get("parent") == expected_parent,
                "check_parent_children": bool(
                    parent and node["clause_no"] in parent.get("children", [])
                ),
                "check_page_contained": bool(
                    parent
                    and parent.get("page_start", 9999) <= node.get("page_start", 0)
                    and node.get("page_end", 0) <= parent.get("page_end", 0)
                ),
            }
            sample.append(record)
    errors = [
        item for item in sample
        if not (
            item["check_parent_prefix"]
            and item["check_parent_children"]
            and item["check_page_contained"]
        )
    ]
    payload = {
        "description": "Phase 2 T2.3：4 级条款父链抽样，程序化复核父前缀、父子 children、页码包含关系。",
        "sample_size": len(sample),
        "errors": len(errors),
        "items": sample,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("sample", len(sample), "errors", len(errors))


if __name__ == "__main__":
    main()
