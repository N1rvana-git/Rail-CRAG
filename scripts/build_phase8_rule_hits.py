"""Render before/after evidence for the Phase-8 OCR rules (OCR-018..023).

The audit applies each verified rule in file order, exactly as ingestion does,
and records the line at the moment the rule changes it.  The source corpus is
read-only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingestion.ocr_corrections import (  # noqa: E402
    apply_corrections,
    load_corrections,
    rule_match_spans,
)
from src.utils.logging_utils import configure_stdio  # noqa: E402

MANIFEST = ROOT / "data" / "corpus_manifest.json"
OUTPUT = ROOT / "docs" / "phase8_rule_hits.md"
PAGE_RE = re.compile(r"<!--\s*page:(\d+)\s*-->")
TARGET_IDS = [f"OCR-{number:03d}" for number in range(18, 24)]


def _pages(markdown: str) -> Iterable[tuple[int, int, str]]:
    page: int | None = None
    for line_no, line in enumerate(markdown.splitlines(), start=1):
        match = PAGE_RE.match(line.strip())
        if match:
            page = int(match.group(1))
            continue
        if page is not None:
            yield page, line_no, line


def _ab_files() -> list[Path]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [
        Path(str(entry.get("path") or ""))
        for entry in manifest.get("files", [])
        if str(entry.get("tier") or "").upper() in {"A", "B"}
        and Path(str(entry.get("path") or "")).exists()
    ]


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def main() -> int:
    configure_stdio()
    rules = load_corrections()
    targets = [rule for rule in rules if str(rule.get("id")) in TARGET_IDS]
    hits: list[dict[str, Any]] = []

    for path in _ab_files():
        markdown = path.read_text(encoding="utf-8")
        for page, line_no, line in _pages(markdown):
            current = line
            for rule in rules:
                updated, applied = apply_corrections(
                    path.name, page, current, [rule]
                )
                if not applied or updated == current:
                    continue
                rule_id = str(rule.get("id") or "")
                if rule_id in TARGET_IDS:
                    hits.append(
                        {
                            "rule_id": rule_id,
                            "file": path.name,
                            "page": page,
                            "line": line_no,
                            "count": len(rule_match_spans(current, rule)),
                            "before": current.strip(),
                            "after": updated.strip(),
                        }
                    )
                current = updated

    counts: dict[str, dict[str, int]] = {
        rule_id: {"lines": 0, "replacements": 0} for rule_id in TARGET_IDS
    }
    for hit in hits:
        bucket = counts[hit["rule_id"]]
        bucket["lines"] += 1
        bucket["replacements"] += int(hit["count"])

    lines = [
        "# Phase 8 OCR 规则命中抽查（OCR-018～OCR-023）",
        "",
        "- 规则来源：`data/ocr_corrections.json`",
        "- 扫描范围：`data/corpus_manifest.json` 中 A/B 级文件",
        "- 应用顺序：按规则文件顺序逐条应用；`应用前` 为该条执行时的文本（前序规则已生效），"
        "`应用后` 为该条执行后的文本。",
        "- 本文件只读审计，不修改官方语料。",
        "",
        "## 汇总",
        "",
        "| 规则 | 替换 | 命中行数 | 替换次数 |",
        "| --- | --- | ---: | ---: |",
    ]
    for rule in targets:
        rule_id = str(rule.get("id") or "")
        bucket = counts[rule_id]
        lines.append(
            f"| {_md_cell(rule_id)} | `{_md_cell(rule.get('pattern'))}` → "
            f"`{_md_cell(rule.get('replacement'))}` | {bucket['lines']} | "
            f"{bucket['replacements']} |"
        )
    lines.extend(
        [
            "",
            "## 逐行对照",
            "",
        ]
    )
    for rule in targets:
        rule_id = str(rule.get("id") or "")
        rule_hits = [hit for hit in hits if hit["rule_id"] == rule_id]
        lines.extend(
            [
                f"### {rule_id}｜{rule.get('file')} p{rule.get('page')}",
                "",
                "| 文件 | 页 | 行 | 替换数 | 应用前 | 应用后 |",
                "| --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        if not rule_hits:
            lines.append("| - | - | - | 0 | （本阶段语料未命中） | - |")
        for hit in rule_hits:
            lines.append(
                f"| {_md_cell(hit['file'])} | {hit['page']} | {hit['line']} | "
                f"{hit['count']} | {_md_cell(hit['before'])} | "
                f"{_md_cell(hit['after'])} |"
            )
        lines.append("")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "counts": counts,
                "hit_lines": len(hits),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
