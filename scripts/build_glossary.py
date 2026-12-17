"""Extract terminology entries from the terms chapters of the A standards."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
CORPUS = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards\markdown")
OUT = ROOT / "data" / "glossary.json"

import sys

sys.path.insert(0, str(ROOT))

from src.rag.structure import parse_clause_tree  # noqa: E402

STANDARD_RE = re.compile(r"-\s*标准编号[：:]\s*([^\n]+)")
PAGE_ANCHOR_RE = re.compile(r"^\s*<!-- page:\d+ -->\s*$")
PAGE_HEADING_RE = re.compile(r"^\s*#{1,6}\s*第\s*\d+\s*页\s*$")
RUNNING_HEADER_RE = re.compile(
    r"^\s*(?:GB/T|GB|TB/T|TB)\s*\d+(?:\.\d+)?\s*[—–-]\s*(?:19|20)\d{2}\s*$"
)


def split_term(line: str) -> tuple[str, str]:
    match = re.search(r"[A-Za-z]", line)
    if not match:
        return line.strip(), ""
    return line[: match.start()].strip(), line[match.start() :].strip()


def main() -> None:
    entries = []
    for path in sorted(CORPUS.glob("*.md")):
        markdown = path.read_text(encoding="utf-8")
        standard_match = STANDARD_RE.search(markdown)
        standard_no = standard_match.group(1).strip() if standard_match else path.stem
        tree = parse_clause_tree(markdown, standard_no=standard_no, source_file=path.name)
        nodes = tree["nodes"]
        term_chapters = [
            node
            for node in nodes
            if node["node_type"] == "chapter" and "术语和定义" in node.get("title", "")
        ]
        for chapter in term_chapters:
            children = [
                node
                for node in nodes
                if node["node_type"] == "clause"
                and node.get("parent") == chapter["clause_no"]
            ]
            for node in children:
                start, end = node["own_text_span"]
                raw = markdown[start:end]
                lines = [line.strip() for line in raw.splitlines() if line.strip()]
                lines = [
                    line
                    for line in lines
                    if not PAGE_ANCHOR_RE.match(line)
                    and not PAGE_HEADING_RE.match(line)
                    and not RUNNING_HEADER_RE.match(line)
                ]
                if not lines:
                    continue
                lines[0] = re.sub(r"^\s*" + re.escape(node["clause_no"]) + r"\s*", "", lines[0])
                if not lines[0]:
                    lines = lines[1:]
                if not lines:
                    continue
                term_line = lines[0]
                term, term_en = split_term(term_line)
                definition = "".join(lines[1:]).strip()
                if definition.startswith("。"):
                    definition = definition[1:]
                entries.append(
                    {
                        "term": term,
                        "term_en": term_en,
                        "definition": definition,
                        "standard_no": standard_no,
                        "clause": node["clause_no"],
                        "page": node["page_start"],
                        "source": f"{standard_no} {node['clause_no']}（第{node['page_start']}页）",
                    }
                )
    payload = {
        "generated_at": "2026-12-16",
        "source": "A 级标准「术语和定义」章，PDF 目视未逐条复核；定义逐字来自转录。",
        "entries": entries,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("terms", len(entries), "standards", len({entry["standard_no"] for entry in entries}))


if __name__ == "__main__":
    main()
