"""Build data/clause_tree/<standard>.json for all 8 A-tier standards."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
CORPUS = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards\markdown")
OUT = ROOT / "data" / "clause_tree"
sys.path.insert(0, str(ROOT))

from src.rag.structure import parse_clause_tree, write_clause_tree  # noqa: E402

FILES = sorted(CORPUS.glob("*.md"))


def standard_no(markdown: str, fallback: str) -> str:
    match = re.search(r"-\s*标准编号[：:]\s*([^\n]+)", markdown)
    if match:
        return match.group(1).strip()
    heading = markdown.splitlines()[0].lstrip("# ").strip()
    return heading.split()[0] if heading else fallback


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in FILES:
        markdown = path.read_text(encoding="utf-8")
        number = standard_no(markdown, path.stem)
        tree = parse_clause_tree(markdown, standard_no=number, source_file=f"markdown/{path.name}")
        target = OUT / f"{path.stem}.json"
        write_clause_tree(tree, target)
        nodes = tree["nodes"]
        deep = [n for n in nodes if n["node_type"] == "clause" and n["depth"] >= 4]
        uncertain = [n["clause_no"] for n in nodes if n.get("depth_uncertain")]
        summary[number] = {
            "file": target.name,
            "nodes": len(nodes),
            "chapter": sum(n["node_type"] == "chapter" for n in nodes),
            "clause": sum(n["node_type"] == "clause" for n in nodes),
            "appendix": sum(n["node_type"] == "appendix" for n in nodes),
            "table": sum(n["node_type"] == "table" for n in nodes),
            "figure": sum(n["node_type"] == "figure" for n in nodes),
            "depth_ge4": len(deep),
            "depth_uncertain": uncertain,
        }
    (OUT / "_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for number, item in summary.items():
        print(number, item["nodes"], "clauses", item["clause"], "deep", item["depth_ge4"],
              "uncertain", len(item["depth_uncertain"]))


if __name__ == "__main__":
    main()
