"""Scan A/B Markdown for OCR suspects and global-guard hits (report only).

The outputs are ``docs/ocr_suspects.md``/``.json``, the Phase-7
``docs/phase7_global_rule_hits.md``/``.json`` audit files, and one rendered
PDF page PNG per (file, page) under ``docs/ocr_suspect_crops/``.  Suspects
covered by a verified rule in ``data/ocr_corrections.json`` or by a
``guarded_global_rules`` entry in ``data/text_normalization.json`` are marked
with that rule id; everything else is a candidate for human review and is
*not* applied to the corpus.

Usage::

    python scripts/scan_ocr_suspects.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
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
from src.rag.standard_ids import normalize as normalize_standard  # noqa: E402
from src.utils.logging_utils import configure_stdio  # noqa: E402

MANIFEST = ROOT / "data" / "corpus_manifest.json"
WHITELIST = ROOT / "data" / "ocr_whitelist.json"
OUTPUT = ROOT / "docs" / "ocr_suspects.md"
OUTPUT_JSON = ROOT / "docs" / "ocr_suspects.json"
GLOBAL_HITS_OUTPUT = ROOT / "docs" / "phase7_global_rule_hits.md"
GLOBAL_HITS_JSON = ROOT / "docs" / "phase7_global_rule_hits.json"
CROPS = ROOT / "docs" / "ocr_suspect_crops"
PAGE_RE = re.compile(r"<!--\s*page:(\d+)\s*-->")
STANDARD_PREFIX_RE = re.compile(r"(?:TB/T|GB/T|JGJ/T|TB|GB)\s*$")
CLAUSE_INDEX_HEADING_RE = re.compile(
    r"^\s*#{0,6}\s*附录\s*[:：]\s*条款编号索引"
)
CONTEXT = 40
_WONTFIX_FORMULA = {
    ("GB-T5599-2019.md", 22): "O/o代替数字0",
    ("GB-T5599-2019.md", 23): "O/o代替数字0",
}
_GUARD_SUSPECT_TYPES = {
    "GUARD-001": "有碓/碓",
    "GUARD-002": "士(应为±)",
    "GUARD-003": "X10/x10(应为×10ⁿ)",
}

_SUSPECT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("士(应为±)", re.compile(r"士")),
    ("X10/x10(应为×10ⁿ)", re.compile(r"[Xx]10[\-−]?\d")),
    ("比较符<或>紧跟数字", re.compile(r"[<>](?=\s?\d)")),
    ("百分号出现在坡度/轨距语境", re.compile(r"%")),
    ("有碓/碓", re.compile(r"碓")),
    ("u<或u>(速度符号应为v)", re.compile(r"u[<>≤≥]")),
    ("O/o代替数字0", re.compile(r"\d[oO]|[oO]\d")),
    ("乘号在、指数未上标", re.compile(r"×10-?\d")),
    ("乘号丢失", re.compile(r"(?<![×Xx\d])\d{2,3}10-?\d(?!\d)")),
    ("负号误作“一”", re.compile(r"[一—](?=\d+\s*℃)")),
    ("入/人混淆", re.compile(r"(注|装|嵌|凹|进|伸|导)人")),
]


def _load_ab_entries() -> list[dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    for entry in manifest.get("files", []):
        if str(entry.get("tier") or "").upper() not in {"A", "B"}:
            continue
        path = Path(str(entry.get("path") or ""))
        if path.exists():
            entries.append(
                {
                    "path": path,
                    "standard_no": str(entry.get("standard_no") or ""),
                }
            )
    return entries


def _load_whitelist() -> list[dict[str, Any]]:
    """Load verified-genuine tokens that must not be counted as pending."""
    if not WHITELIST.exists():
        return []
    payload = json.loads(WHITELIST.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        entries = payload.get("entries") or payload.get("whitelist") or []
    else:
        entries = payload
    result: list[dict[str, Any]] = []
    for index, raw in enumerate(entries):
        if not isinstance(raw, dict):
            raise ValueError(f"whitelist entry #{index} is not an object")
        entry = dict(raw)
        for field in ("file", "page", "token", "verified_by"):
            if not str(entry.get(field) or "").strip():
                raise ValueError(
                    f"whitelist entry #{index} is missing field {field!r}"
                )
        result.append(entry)
    return result


def _whitelist_match(
    line: str,
    start: int,
    end: int,
    file_name: str,
    page: int,
    whitelist: Iterable[dict[str, Any]],
) -> str:
    """Return the whitelist token covering a suspect span, if any."""
    for entry in whitelist:
        if str(entry.get("file") or "") != file_name:
            continue
        if int(entry.get("page")) != int(page):
            continue
        token = str(entry.get("token") or "")
        if not token:
            continue
        cursor = line.find(token)
        while cursor != -1:
            if cursor < end and cursor + len(token) > start:
                return token
            cursor = line.find(token, cursor + 1)
    return ""


def _is_wontfix_formula(file_name: str, page: int, label: str) -> bool:
    expected = _WONTFIX_FORMULA.get((file_name, int(page)))
    return bool(expected and expected == label)

def _pages(markdown: str) -> Iterable[tuple[int | None, int, str]]:
    page: int | None = None
    for line_no, line in enumerate(markdown.splitlines(), start=1):
        match = PAGE_RE.match(line.strip())
        if match:
            page = int(match.group(1))
            continue
        if page is not None:
            yield page, line_no, line


def _page_texts(markdown: str) -> dict[int, str]:
    pages: dict[int, list[str]] = {}
    for page, _line_no, line in _pages(markdown):
        pages.setdefault(page, []).append(line)
    return {page: "\n".join(lines) for page, lines in pages.items()}


def _clause_index_pages(
    entries: Iterable[dict[str, Any]],
) -> set[tuple[str, int]]:
    """Return ``(normalized standard_no, page)`` for clause-index appendices.

    The primary source is the persisted ``chunk_type=clause_index`` metadata.
    If the index has not been built yet, fall back to the same appendix heading
    used by the ingestion pipeline.
    """
    pages: set[tuple[str, int]] = set()
    persist_dir = Path(
        os.environ.get("CHROMA_PERSIST_DIR") or (ROOT / "data" / "chroma")
    )
    if (persist_dir / "chroma.sqlite3").exists():
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(persist_dir.resolve()))
            for collection in client.list_collections():
                try:
                    result = collection.get(
                        where={"chunk_type": "clause_index"},
                        include=["metadatas"],
                    )
                except Exception:
                    continue
                for metadata in result.get("metadatas") or []:
                    if not isinstance(metadata, dict):
                        continue
                    standard_no = normalize_standard(
                        str(metadata.get("standard_no") or "")
                    )
                    start = metadata.get("page_start")
                    end = metadata.get("page_end") or start
                    if not isinstance(start, int):
                        continue
                    if not isinstance(end, int):
                        end = start
                    for page in range(start, end + 1):
                        pages.add((standard_no, page))
            if pages:
                return pages
        except Exception:
            pass

    # Fallback: derive the appended index pages from the Markdown heading.
    for entry in entries:
        standard_no = normalize_standard(str(entry.get("standard_no") or ""))
        markdown = Path(entry["path"]).read_text(encoding="utf-8")
        in_index = False
        for page, _line_no, line in _pages(markdown):
            if page is None:
                continue
            if CLAUSE_INDEX_HEADING_RE.match(line):
                in_index = True
            if in_index:
                pages.add((standard_no, page))
    return pages


def _find_pdf(markdown_path: Path) -> Path | None:
    # markdown/<file>.md or markdown/nra/<file>.md -> originals/**/<stem>.pdf
    corpus_root = markdown_path.parent
    while corpus_root.name != "markdown" and corpus_root.parent != corpus_root:
        corpus_root = corpus_root.parent
    if corpus_root.name == "markdown":
        originals = corpus_root.parent / "originals"
        matches = sorted(originals.rglob(markdown_path.stem + ".pdf")) if originals.is_dir() else []
        if matches:
            return matches[0]
    return None


def _line_hits(line: str, page_has_comparator: bool) -> list[tuple[str, int, int, str]]:
    hits: list[tuple[str, int, int, str]] = []
    for label, pattern in _SUSPECT_PATTERNS:
        if label == "比较符<或>紧跟数字" and not page_has_comparator:
            continue
        if label == "百分号出现在坡度/轨距语境":
            if not any(word in line for word in ("坡度", "坡", "轨距")):
                continue
        for match in pattern.finditer(line):
            if label == "乘号丢失" and STANDARD_PREFIX_RE.search(
                line[: match.start()]
            ):
                continue
            hits.append((label, match.start(), match.end(), match.group(0)))
    return hits


def _context(line: str, start: int, end: int) -> str:
    left = line[max(0, start - CONTEXT) : start]
    right = line[end : end + CONTEXT]
    return f"{left}【{line[start:end]}】{right}".strip()


def _scope_matches(entry: dict[str, Any], file_name: str, page: int) -> bool:
    if str(entry.get("file") or "") != file_name:
        return False
    rule_page = entry.get("page")
    if isinstance(rule_page, str) and rule_page.strip().lower() == "all":
        return True
    return int(rule_page) == int(page)


def _correction_spans(
    line: str,
    file_name: str,
    page: int,
    corrections: Iterable[dict[str, Any]],
) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for entry in corrections:
        if not _scope_matches(entry, file_name, page):
            continue
        rule_id = str(entry.get("id") or "")
        if not str(entry.get("pattern") or "") or not rule_id:
            continue
        for start, end in rule_match_spans(line, entry):
            spans.append((start, end, rule_id))
    return spans


def _guard_spans(
    line: str,
    guarded_rules: Iterable[dict[str, Any]],
) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for entry in guarded_rules:
        pattern = str(entry.get("pattern") or "")
        rule_id = str(entry.get("id") or "")
        if not pattern:
            continue
        for match in re.finditer(pattern, line):
            spans.append((match.start(), match.end(), rule_id))
    return spans


def _first_covering_rule_id(
    spans: Iterable[tuple[int, int, str]],
    start: int,
    end: int,
) -> list[str]:
    for span_start, span_end, rule_id in spans:
        if span_start < end and span_end > start and rule_id:
            return [rule_id]
    return []


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def main() -> int:
    configure_stdio()
    entries = _load_ab_entries()
    files = [entry["path"] for entry in entries]
    clause_index_pages = _clause_index_pages(entries)
    corrections = load_corrections()
    normalizations = load_normalizations()
    guarded_rules = load_guarded_global_rules()
    whitelist = _load_whitelist()
    rows: list[dict[str, Any]] = []
    crop_pages: dict[tuple[Path, int], Path | None] = {}
    by_type: dict[str, int] = {}
    by_file: dict[str, int] = {}
    guard_hits: dict[str, list[dict[str, Any]]] = {
        str(rule.get("id") or ""): [] for rule in guarded_rules
    }

    for entry in entries:
        path = entry["path"]
        standard_no = normalize_standard(entry["standard_no"])
        markdown = path.read_text(encoding="utf-8")
        page_texts = _page_texts(markdown)
        for page, line_no, line in _pages(markdown):
            assert page is not None
            retrieval_irrelevant = (standard_no, page) in clause_index_pages
            page_has_comparator = any(sym in page_texts.get(page, "") for sym in "≤≥")
            hits = _line_hits(line, page_has_comparator)
            corrected_line, _ocr_applied = apply_corrections(
                path.name, page, line, corrections
            )
            normalized_line, _normalized = apply_normalizations(
                corrected_line, normalizations
            )
            current_line = normalized_line
            for rule in guarded_rules:
                rule_id = str(rule.get("id") or "")
                pattern = str(rule.get("pattern") or "")
                matches = list(re.finditer(pattern, current_line)) if pattern else []
                if not matches:
                    continue
                after_line, applied_ids = apply_guarded_global_rules(
                    current_line, [rule]
                )
                if not applied_ids or after_line == current_line:
                    continue
                guard_hits.setdefault(rule_id, []).append(
                    {
                        "file": path.name,
                        "page": page,
                        "line": line_no,
                        "count": len(matches),
                        "tokens": [match.group(0) for match in matches],
                        "before": current_line.strip(),
                        "after": after_line.strip(),
                    }
                )
                current_line = after_line
            final_line = current_line
            if not hits:
                continue
            ocr_spans = _correction_spans(line, path.name, page, corrections)
            guard_spans = _guard_spans(line, guarded_rules)
            for label, start, end, token in hits:
                ocr_covered = _first_covering_rule_id(ocr_spans, start, end)
                guard_covered = _first_covering_rule_id(guard_spans, start, end)
                applied = ocr_covered or guard_covered
                whitelist_token = _whitelist_match(
                    line, start, end, path.name, page, whitelist
                )
                rows.append(
                    {
                        "file": path.name,
                        "page": page,
                        "line": line_no,
                        "type": label,
                        "token": token,
                        "context": _context(line, start, end),
                        "line_text": line.strip(),
                        "corrected_line": final_line.strip(),
                        "applied": list(applied),
                        "retrieval_irrelevant": retrieval_irrelevant,
                        "verified_genuine": bool(whitelist_token),
                        "whitelist_token": whitelist_token,
                        "wontfix_formula": _is_wontfix_formula(
                            path.name, page, label
                        ),
                        "crop": f"docs/ocr_suspect_crops/{path.stem}_p{page}.png",
                    }
                )
                by_type[label] = by_type.get(label, 0) + 1
                by_file[path.name] = by_file.get(path.name, 0) + 1

    # Render every unique suspect page once.
    import fitz  # PyMuPDF

    CROPS.mkdir(parents=True, exist_ok=True)
    for row in rows:
        key = (Path(row["file"]), int(row["page"]))
        if key not in crop_pages:
            word_path = next(path for path in files if path.name == row["file"])
            pdf = _find_pdf(word_path)
            target = CROPS / f"{word_path.stem}_p{row['page']}.png"
            if pdf is None:
                crop_pages[key] = None
            else:
                document = fitz.open(pdf)
                try:
                    pixmap = document[int(row["page"]) - 1].get_pixmap(dpi=130)
                    pixmap.save(target)
                finally:
                    document.close()
                crop_pages[key] = target
        row["crop"] = (
            f"docs/ocr_suspect_crops/{key[0].stem}_p{key[1]}.png"
            if crop_pages[key] is not None
            else "（未找到 PDF）"
        )

    covered = [row for row in rows if row["applied"]]
    retrieval_irrelevant = [row for row in rows if row["retrieval_irrelevant"]]
    retrieval_irrelevant_pending = [
        row
        for row in retrieval_irrelevant
        if not row["applied"]
        and not row["verified_genuine"]
        and not row["wontfix_formula"]
    ]
    verified_genuine = [row for row in rows if row["verified_genuine"]]
    wontfix_formula = [row for row in rows if row["wontfix_formula"]]
    pending = [
        row
        for row in rows
        if not row["applied"]
        and not row["retrieval_irrelevant"]
        and not row["verified_genuine"]
        and not row["wontfix_formula"]
    ]
    retrieval_irrelevant_covered = [
        row for row in retrieval_irrelevant if row["applied"]
    ]
    type_breakdown: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = type_breakdown.setdefault(
            row["type"],
            {
                "total": 0,
                "covered": 0,
                "retrieval_irrelevant": 0,
                "verified_genuine": 0,
                "wontfix_formula": 0,
                "pending": 0,
            },
        )
        bucket["total"] += 1
        if row["applied"]:
            bucket["covered"] += 1
        elif row["retrieval_irrelevant"]:
            bucket["retrieval_irrelevant"] += 1
        elif row["verified_genuine"]:
            bucket["verified_genuine"] += 1
        elif row["wontfix_formula"]:
            bucket["wontfix_formula"] += 1
        else:
            bucket["pending"] += 1
    pending_by_type: dict[str, int] = {}
    pending_by_file: dict[str, int] = {}
    pending_file_page: dict[tuple[str, int, str], int] = {}
    for row in pending:
        pending_by_type[row["type"]] = pending_by_type.get(row["type"], 0) + 1
        pending_by_file[row["file"]] = pending_by_file.get(row["file"], 0) + 1
        key = (row["file"], int(row["page"]), row["type"])
        pending_file_page[key] = pending_file_page.get(key, 0) + 1
    pending_by_file_page = [
        {"file": file, "page": page, "type": label, "count": count}
        for (file, page, label), count in sorted(pending_file_page.items())
    ]
    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    lines: list[str] = [
        "# OCR 可疑点扫描（Phase 10 重扫，只列不应用）",
        "",
        f"- 生成时间：{generated_at}",
        f"- 扫描文件：A/B 级共 {len(files)} 份（{', '.join(path.name for path in files)}）",
        f"- 候选命中：{len(rows)} 条；已由页级 OCR 规则或全局守卫覆盖 {len(covered)} 条；"
        f"未覆盖但检索无关 {len(retrieval_irrelevant_pending)} 条；"
        f"已核实无需修改 {len(verified_genuine)} 条；"
        f"公式内不处理 {len(wontfix_formula)} 条；"
        f"**待人工核实 {len(pending)} 条**"
        "（不含检索无关、已核实无需修改与公式内不处理项）",
        f"- 标记 `retrieval_irrelevant=true` 的候选共 {len(retrieval_irrelevant)} 条"
        f"（其中已覆盖 {len(retrieval_irrelevant_covered)} 条），位于 "
        "`chunk_type=clause_index` 对应的附录页；页码来自索引块 metadata"
        "（索引不可用时回退为 Markdown 索引标题）。检索无关候选不计入待核实数。",
        "- 覆盖判定以可疑 token 的命中范围为准；页级规则见 `data/ocr_corrections.json`，"
        "全局守卫见 `data/text_normalization.json` 的 `guarded_global_rules`（仅 A/B 级文件）。",
        "- `verified_genuine=true` 的候选来自 `data/ocr_whitelist.json`，属于已核实无需修改、"
        "不计入待核实；`wontfix_formula=true` 仅用于 GB/T 5599 第 22/23 页附录公式中的 "
        "`o/O`（附录公式、OCR 结构性损坏、无检索价值）。",
        "- 每个 (文件, 页) 的 PDF 渲染页保存在 `docs/ocr_suspect_crops/<file>_p<page>.png`。",
        "- 本扫描不修改官方语料，也不自动应用任何候选。",
        "",
        "## 计数",
        "",
        "| 文件 | 候选命中条数 |",
        "| --- | ---: |",
    ]
    for name, count in sorted(by_file.items()):
        lines.append(f"| {name} | {count} |")
    lines.extend(
        [
            "",
            "| 可疑类型 | 候选总数 | 已覆盖 | 检索无关（未覆盖） | 已核实无需修改 | 公式内不处理 | 待人工核实 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, bucket in sorted(
        type_breakdown.items(), key=lambda item: (-item[1]["total"], item[0])
    ):
        lines.append(
            f"| {label} | {bucket['total']} | {bucket['covered']} | "
            f"{bucket['retrieval_irrelevant']} | {bucket['verified_genuine']} | "
            f"{bucket['wontfix_formula']} | {bucket['pending']} |"
        )
    lines.extend(
        [
            "",
            "## 待人工核实分布（按文件/页/类型）",
            "",
            "| 文件 | 页 | 可疑类型 | 条数 |",
            "| --- | ---: | --- | ---: |",
        ]
    )
    for item in pending_by_file_page:
        lines.append(
            f"| {_md_cell(item['file'])} | {item['page']} | "
            f"{_md_cell(item['type'])} | {item['count']} |"
        )
    lines.extend(
        [
            "",
            "## 明细",
            "",
            "说明：`状态` 为“待人工核实”表示该可疑 token 没有被任何已核实规则命中；"
            "“已应用规则”表示该 token 的命中范围被 `ocr_corrections.json` 的页级规则或 "
            "`text_normalization.json` 的 `guarded_global_rules` 覆盖，页级 OCR 规则优先于全局守卫；"
            "“已核实无需修改”来自 `ocr_whitelist.json`；“公式内不处理”为 `wontfix_formula=true`。",
            "",
        ]
    )
    current_file = ""
    for row in sorted(rows, key=lambda item: (item["file"], item["page"], item["line"], item["type"])):
        if row["file"] != current_file:
            lines.extend(["", f"### {row['file']}", ""])
            current_file = row["file"]
        if row["applied"]:
            status = "已应用规则 " + ", ".join(row["applied"])
            if row["retrieval_irrelevant"]:
                status += "；检索无关（clause_index 附录页）"
        elif row["retrieval_irrelevant"]:
            status = "检索无关（clause_index 附录页）"
        elif row["verified_genuine"]:
            status = f"已核实无需修改（{row['whitelist_token']}）"
        elif row["wontfix_formula"]:
            status = "公式内不处理（wontfix_formula=true）"
        else:
            status = "待人工核实"
        lines.append(
            f"- p{row['page']} L{row['line']}｜{row['type']}｜`{row['token']}`｜"
            f"上下文：{row['context']}｜状态：{status}｜图：`{row['crop']}`"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        "generated_at": generated_at,
        "scanned_files": [path.name for path in files],
        "total": len(rows),
        "already_applied": len(covered),
        "retrieval_irrelevant": len(retrieval_irrelevant),
        "retrieval_irrelevant_pending": len(retrieval_irrelevant_pending),
        "verified_genuine": len(verified_genuine),
        "wontfix_formula": len(wontfix_formula),
        "pending_human_review": len(pending),
        "by_type": by_type,
        "by_type_breakdown": type_breakdown,
        "by_file": by_file,
        "pending_by_type": pending_by_type,
        "pending_by_file": pending_by_file,
        "pending_by_file_page": pending_by_file_page,
        "rows": rows,
    }
    OUTPUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    guard_totals: dict[str, int] = {}
    guard_lines: list[str] = [
        "# Phase 7 全局守卫命中抽查",
        "",
        f"- 生成时间：{generated_at}",
        "- 规则来源：`data/text_normalization.json` 的 `guarded_global_rules`",
        f"- 扫描文件：A/B 级共 {len(files)} 份",
        "- 应用顺序：页级 OCR 校正 → 千位空格归一化（NORM-001）→ 全局守卫，与入库顺序一致。",
        "- 本文件只读审计，不修改官方语料。",
        "",
        "## 汇总",
        "",
        "| 规则 | 标签 | 命中数 | 涉及文件数 | 涉及页数 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for rule in guarded_rules:
        rule_id = str(rule.get("id") or "")
        items = guard_hits.get(rule_id, [])
        count = sum(int(item["count"]) for item in items)
        guard_totals[rule_id] = count
        guard_lines.append(
            f"| {_md_cell(rule_id)} | {_md_cell(rule.get('label') or '')} | {count} | "
            f"{len({item['file'] for item in items})} | "
            f"{len({(item['file'], item['page']) for item in items})} |"
        )
    guard_lines.append("")
    guard_lines.append(f"全局守卫命中合计 **{sum(guard_totals.values())}** 处。")
    guard_lines.extend(
        [
            "",
            "## 明细",
            "",
            "| 规则 | 文件 | 页 | 行 | 命中 | 应用前（OCR/千位归一化后） | 应用后 |",
            "| --- | --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    guard_comparison: list[dict[str, Any]] = []
    for rule in guarded_rules:
        rule_id = str(rule.get("id") or "")
        for item in guard_hits.get(rule_id, []):
            tokens = "、".join(f"`{token}`" for token in item["tokens"])
            guard_lines.append(
                f"| {_md_cell(rule_id)} | {_md_cell(item['file'])} | {item['page']} | "
                f"{item['line']} | {item['count']}：{_md_cell(tokens)} | "
                f"{_md_cell(item['before'])} | {_md_cell(item['after'])} |"
            )
    guard_ids = set(guard_totals)
    guard_lines.extend(
        [
            "",
            "## 与 ocr_suspects.json 对应类型的数量关系",
            "",
            "| 全局规则 | 候选类型 | 候选数 | 页级 OCR 规则覆盖 | 全局守卫命中 | 剩余候选 | 说明 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for rule in guarded_rules:
        rule_id = str(rule.get("id") or "")
        suspect_type = _GUARD_SUSPECT_TYPES.get(rule_id)
        if not suspect_type:
            continue
        type_rows = [row for row in rows if row["type"] == suspect_type]
        ocr_covered_rows = [
            row
            for row in type_rows
            if row["applied"] and not any(item in guard_ids for item in row["applied"])
        ]
        guard_covered_rows = [
            row
            for row in type_rows
            if row["applied"] and any(item in guard_ids for item in row["applied"])
        ]
        pending_rows = [
            row
            for row in type_rows
            if not row["applied"]
            and not row["retrieval_irrelevant"]
            and not row["verified_genuine"]
            and not row["wontfix_formula"]
        ]
        ocr_detail_counts: dict[str, int] = {}
        for row in ocr_covered_rows:
            for applied_id in row["applied"]:
                if applied_id not in guard_ids:
                    ocr_detail_counts[applied_id] = (
                        ocr_detail_counts.get(applied_id, 0) + 1
                    )
        ocr_detail = "、".join(
            f"{applied_id} {count}"
            for applied_id, count in sorted(ocr_detail_counts.items())
        ) or "无"
        note = (
            f"候选数 = 页级 OCR 覆盖 {len(ocr_covered_rows)} + 全局守卫命中 "
            f"{guard_totals[rule_id]} + 剩余 {len(pending_rows)}；"
            f"页级规则明细：{ocr_detail}。页级规则先执行，故全局命中数小于候选数。"
        )
        if len(guard_covered_rows) != guard_totals[rule_id]:
            note += (
                f" 注意：按候选行统计的守卫覆盖为 {len(guard_covered_rows)}，"
                f"与全局命中数 {guard_totals[rule_id]} 不同。"
            )
        if rule_id == "GUARD-003":
            note += " 守卫按上下文排除普通编号 X100、X10-04（当前语料 0 处）；OCR-016 在当前语料 0 命中。"
        guard_comparison.append(
            {
                "rule_id": rule_id,
                "suspect_type": suspect_type,
                "suspects": len(type_rows),
                "ocr_covered": len(ocr_covered_rows),
                "guard_hits": guard_totals[rule_id],
                "pending": len(pending_rows),
                "ocr_rule_counts": ocr_detail_counts,
                "note": note,
            }
        )
        guard_lines.append(
            f"| {_md_cell(rule_id)} | {_md_cell(suspect_type)} | {len(type_rows)} | "
            f"{len(ocr_covered_rows)} | {guard_totals[rule_id]} | {len(pending_rows)} | "
            f"{_md_cell(note)} |"
        )
    guard_lines.extend(
        [
            "",
            "比较符、`O/o` 代 0 和 `%` 类型不在全局守卫范围内；"
            "未覆盖且非检索无关的项仍留在 `docs/ocr_suspects.md` 的待核实清单。",
        ]
    )
    GLOBAL_HITS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    GLOBAL_HITS_OUTPUT.write_text(
        "\n".join(guard_lines) + "\n", encoding="utf-8"
    )
    GLOBAL_HITS_JSON.write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "scanned_files": [path.name for path in files],
                "total_hits": sum(guard_totals.values()),
                "rules": [
                    {
                        "id": str(rule.get("id") or ""),
                        "label": rule.get("label"),
                        "pattern": rule.get("pattern"),
                        "replacement": rule.get("replacement"),
                        "hit_count": guard_totals[str(rule.get("id") or "")],
                        "by_row": guard_hits.get(str(rule.get("id") or ""), []),
                    }
                    for rule in guarded_rules
                ],
                "comparison": guard_comparison,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "json": str(OUTPUT_JSON),
                "global_hits": str(GLOBAL_HITS_OUTPUT),
                "global_hits_json": str(GLOBAL_HITS_JSON),
                "total": len(rows),
                "retrieval_irrelevant": len(retrieval_irrelevant),
                "verified_genuine": len(verified_genuine),
                "wontfix_formula": len(wontfix_formula),
                "pending_human_review": len(pending),
                "by_type": by_type,
                "guard_hits": guard_totals,
                "crops": len({row["crop"] for row in rows}),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
