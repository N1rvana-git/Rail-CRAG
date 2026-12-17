"""Render before/after evidence for the Phase-9 OCR rules and global guards.

The audit applies rules in ingestion order (page-level OCR corrections, then
normalizations, then the guarded global rules) and records each line at the
moment a target rule changes it.  The source corpus is read-only.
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
from src.ingestion.text_normalization import (  # noqa: E402
    apply_guarded_global_rules,
    apply_normalizations,
    load_guarded_global_rules,
    load_normalizations,
)
from src.utils.logging_utils import configure_stdio  # noqa: E402

MANIFEST = ROOT / "data" / "corpus_manifest.json"
OUTPUT = ROOT / "docs" / "phase9_rule_hits.md"
PAGE_RE = re.compile(r"<!--\s*page:(\d+)\s*-->")
TARGET_OCR_IDS = [f"OCR-{number:03d}" for number in range(24, 35)]
TARGET_GUARD_IDS = ["GUARD-004", "GUARD-005"]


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
    normalizations = load_normalizations()
    guards = load_guarded_global_rules()
    targets = [rule for rule in rules if str(rule.get("id")) in TARGET_OCR_IDS]
    guard_targets = [
        rule for rule in guards if str(rule.get("id")) in TARGET_GUARD_IDS
    ]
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
                if rule_id in TARGET_OCR_IDS:
                    hits.append(
                        {
                            "kind": "ocr",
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
            current, _normalized = apply_normalizations(current, normalizations)
            for rule in guards:
                pattern = str(rule.get("pattern") or "")
                matches = list(re.finditer(pattern, current)) if pattern else []
                if not matches:
                    continue
                updated, applied = apply_guarded_global_rules(current, [rule])
                if not applied or updated == current:
                    continue
                rule_id = str(rule.get("id") or "")
                if rule_id in TARGET_GUARD_IDS:
                    hits.append(
                        {
                            "kind": "guard",
                            "rule_id": rule_id,
                            "file": path.name,
                            "page": page,
                            "line": line_no,
                            "count": len(matches),
                            "before": current.strip(),
                            "after": updated.strip(),
                        }
                    )
                current = updated

    def _counts(target_ids: list[str]) -> dict[str, dict[str, int]]:
        counts = {
            rule_id: {"lines": 0, "replacements": 0} for rule_id in target_ids
        }
        for hit in hits:
            if hit["rule_id"] not in counts:
                continue
            bucket = counts[hit["rule_id"]]
            bucket["lines"] += 1
            bucket["replacements"] += int(hit["count"])
        return counts

    ocr_counts = _counts(TARGET_OCR_IDS)
    guard_counts = _counts(TARGET_GUARD_IDS)

    lines = [
        "# Phase 9 OCR 规则与全局守卫命中抽查（OCR-024～OCR-034、GUARD-004/005）",
        "",
        "- 规则来源：`data/ocr_corrections.json`、`data/text_normalization.json` 的 `guarded_global_rules`",
        "- 扫描范围：`data/corpus_manifest.json` 中 A/B 级文件",
        "- 应用顺序：页级 OCR 校正 → 千位空格归一化（NORM-001）→ 全局守卫，与入库顺序一致。",
        "- `应用前` 为该条规则执行时的文本（前序规则已生效），`应用后` 为该条执行后的文本。",
        "- 本文件只读审计，不修改官方语料。",
        "",
        "## 汇总",
        "",
        "| 规则 | 替换 | 命中行数 | 替换次数 |",
        "| --- | --- | ---: | ---: |",
    ]
    for rule in targets:
        rule_id = str(rule.get("id") or "")
        bucket = ocr_counts[rule_id]
        lines.append(
            f"| {_md_cell(rule_id)} | `{_md_cell(rule.get('pattern'))}` → "
            f"`{_md_cell(rule.get('replacement'))}` | {bucket['lines']} | "
            f"{bucket['replacements']} |"
        )
    for rule in guard_targets:
        rule_id = str(rule.get("id") or "")
        bucket = guard_counts[rule_id]
        lines.append(
            f"| {_md_cell(rule_id)} | `{_md_cell(rule.get('pattern'))}` → "
            f"`{_md_cell(rule.get('replacement'))}` | {bucket['lines']} | "
            f"{bucket['replacements']} |"
        )
    lines.extend(["", "## 逐行对照", ""])

    for rule in targets:
        rule_id = str(rule.get("id") or "")
        rule_hits = [
            hit
            for hit in hits
            if hit["kind"] == "ocr" and hit["rule_id"] == rule_id
        ]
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

    for rule in guard_targets:
        rule_id = str(rule.get("id") or "")
        rule_hits = [
            hit
            for hit in hits
            if hit["kind"] == "guard" and hit["rule_id"] == rule_id
        ]
        lines.extend(
            [
                f"### {rule_id}｜全局守卫",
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
                "ocr_counts": ocr_counts,
                "guard_counts": guard_counts,
                "hit_lines": len(hits),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
