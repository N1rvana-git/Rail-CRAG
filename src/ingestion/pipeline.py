"""Ingestion pipeline shared by the CLI and the HTTP API.

There used to be two independent ingestion paths (``src/main.py`` and
``src/ingestion/ingest_mineru.py``) that drifted apart. Everything now goes
through :class:`Ingestor`, which decides how to read a file, how to split it and
how to write it to the store.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..rag.store import (
    HNSW_CONSTRUCTION_EF,
    HNSW_M,
    HNSW_NUM_THREADS,
    HNSW_SEARCH_EF,
    MAX_UPLOAD_SOURCE_NAME_LENGTH,
    _RAIL_SOURCE_KEY,
    ChromaStore,
    canonical_file_source_key,
    logical_source_key,
    normalize_source_name,
)
from ..rag.standard_ids import normalize
from ..rag.structure import (
    clause_components,
    parse_clause_tree,
)
from ..rag.table_lookup import load_tables, table_to_text
from .mineru_parser import Chunk, MarkdownHierarchySplitter, pack_paragraphs
from .ocr_corrections import apply_corrections, load_corrections
from .text_normalization import (
    apply_guarded_global_rules,
    apply_normalizations,
    load_guarded_global_rules,
    load_normalizations,
)

SUPPORTED_SUFFIXES = (".md", ".markdown")
_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_CHUNK_CHARS = 800

_PAGE_ANCHOR_RE = re.compile(r"<!-- page:(\d+) -->")
_PAGE_HEADING_RE = re.compile(r"^#{1,6}\s*第\s*\d+\s*页\s*$")
_RUNNING_HEADER_RE = re.compile(
    r"^\s*(?:GB/T|GB|TB/T|TB)\s*\d+(?:\.\d+)?\s*[—–−\-]?\s*(?:19|20)\d{2}\s*$"
)
_CLAUSE_META_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,2})\s")
_CLAUSE_HEAD_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,2})(\s*)(.*)$")
_CHAPTER_RE = re.compile(r"^\s*([1-9]\d?)[\s　]*([\u4e00-\u9fff].*)$")
_APPENDIX_RE = re.compile(r"^\s*(附录\s*[A-Z].*)$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TABLE_CAPTION_RE = re.compile(
    r"^\s*表\s*([A-Z]?(?:\d+)(?:\.\d+)*(?:[-—–]\d+)?)"
)
_CLAUSE_INDEX_HEADING_RE = re.compile(
    r"^\s*#{0,6}\s*附录\s*[:：]\s*条款编号索引"
)
_CATALOG_ROW_RE = re.compile(
    r"^\s*(\d+)\s+((?:TB/T|TB|GB/T|GB)\s*\d+(?:\.\d+)*\s*[—–−\-－]\s*\d{4})\s+(.+?)\s*$"
)
_AMENDMENT_TITLE_RE = re.compile(
    r"^\s*[一二三四五六七八九十]+[、.．]?\s*《([^》]+)》\s*"
    r"((?:TB/T|TB|GB/T|GB)\s*\d+(?:\.\d+)*\s*[—–−\-－]\s*\d{4})\s*$"
)
_AMENDMENT_HEADING_RE = re.compile(r"^《(.+?)》局部修订条文\s*$")
_AMENDMENT_TITLE_ONLY_RE = re.compile(r"^《([^》]+)》\s*$")
_AMENDMENT_ITEM_RE = re.compile(
    r"^\s*[一二三四五六七八九十]+[、.．]\s*"
    r"(?:修改|新增|删除|补充|调整)?\s*第\s*(\d+(?:\.\d+){1,2})\s*条"
)


def _read_frontmatter(markdown: str) -> Dict[str, str]:
    """Read the metadata bullet list at the top of official Markdown files."""
    result: Dict[str, str] = {}
    for line in markdown.splitlines()[:24]:
        match = re.match(r"^\s*-\s*([^：:]+)[：:]\s*(.*?)\s*$", line)
        if match:
            result[match.group(1).strip()] = match.group(2).strip()
    first = markdown.splitlines()[0] if markdown else ""
    heading = re.match(r"^#\s+(.+?)\s*$", first)
    result["_heading"] = heading.group(1) if heading else ""
    return result


def _split_pages(markdown: str) -> List[tuple[int, str]]:
    """Split on ``<!-- page:N -->`` and return (N, page text)."""
    matches = list(_PAGE_ANCHOR_RE.finditer(markdown))
    pages: List[tuple[int, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        pages.append((int(match.group(1)), markdown[match.end() : end]))
    return pages


def _records_by_page(markdown: str) -> Dict[int, List[tuple[int, str]]]:
    """Group source lines by page anchor, preserving global line numbers."""
    grouped: Dict[int, List[tuple[int, str]]] = {}
    current: Optional[int] = None
    for line_no, line in enumerate(markdown.splitlines(), start=1):
        match = _PAGE_ANCHOR_RE.match(line.strip())
        if match:
            current = int(match.group(1))
            continue
        if current is not None:
            grouped.setdefault(current, []).append((line_no, line))
    return grouped


def _prepare_page_records(
    records: Sequence[tuple[int, str]],
) -> List[tuple[int, str]]:
    """Same filtering as :func:`_prepare_page_lines`, keeping line numbers."""
    lines: List[tuple[int, str]] = []
    started = False
    for line_no, line in records:
        if _PAGE_HEADING_RE.match(line):
            continue
        if not started and _RUNNING_HEADER_RE.match(line):
            continue
        if line.strip():
            started = True
        lines.append((line_no, line))
    while lines and not lines[0][1].strip():
        lines.pop(0)
    while lines and not lines[-1][1].strip():
        lines.pop()
    return lines


def _detect_tier(markdown: str) -> str:
    """Infer A/B/C/D from official front-matter markers."""
    front = _read_frontmatter(markdown)
    file_type = front.get("文件类型", "")
    if "局部修订" in file_type:
        return "B"
    if "目录" in file_type:
        return "C"
    if front.get("标准编号") and _PAGE_ANCHOR_RE.search(markdown):
        return "A"
    return "D"


def _clause_heading(line: str) -> Optional[str]:
    """Return a clause number when a line looks like a clause heading."""
    match = _CLAUSE_HEAD_RE.match(line)
    if not match:
        return None
    remainder = match.group(3).lstrip()
    if remainder and not _CJK_RE.match(remainder):
        return None
    return match.group(1)


def _extract_clause_meta(line: str) -> str:
    """Apply the exact clause regex required by the specification."""
    match = _CLAUSE_META_RE.match(line)
    return match.group(1) if match else ""


def _chapter_heading(line: str) -> Optional[str]:
    """Return a normalised chapter heading, or ``None`` for data rows."""
    if _clause_heading(line):
        return None
    match = _CHAPTER_RE.match(line)
    if not match:
        return None
    rest = match.group(2).strip()
    if len(rest) > 80 or rest.endswith(("。", "；", ";", "，", ",")):
        return None
    return line.strip()


def _appendix_heading(line: str) -> Optional[str]:
    match = _APPENDIX_RE.match(line)
    return line.strip() if match else None


def _table_caption(line: str) -> str:
    match = _TABLE_CAPTION_RE.match(line)
    if not match:
        return ""
    return "表" + match.group(1).replace("—", "-").replace("–", "-")


def _page_footer(line: str, page: int) -> bool:
    """Whether a line is a page footer such as ``— 9 —`` or ``9``."""
    stripped = line.strip()
    if not re.fullmatch(r"[—–\-\s]*\d{1,3}[—–\-\s]*", stripped):
        return False
    digits = re.search(r"\d+", stripped)
    return bool(digits and int(digits.group()) == page)


def _prepare_page_lines(text: str, *, skip_running_header: bool = True) -> List[str]:
    lines: List[str] = []
    started = False
    for line in text.splitlines():
        if _PAGE_HEADING_RE.match(line):
            continue
        # Only the repeated header at the very top of a page is boilerplate.
        # On cover pages the standard number can occur mid-page and is content.
        if skip_running_header and not started and _RUNNING_HEADER_RE.match(line):
            continue
        if line.strip():
            started = True
        lines.append(line)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _find_body_start(pages: Sequence[tuple[int, str]]) -> int:
    """Find the first page that starts the standard body (usually 第1章 范围)."""
    for index, (_number, text) in enumerate(pages):
        if "目次" in text or "目 次" in text:
            continue
        if re.search(r"(?m)^\s*(?:1\s*)?范围\s*$", text):
            return index
    return 0


def _pack(content: str) -> List[str]:
    return pack_paragraphs(content, MAX_CHUNK_CHARS)


def _new_chunk_meta(
    *,
    tier: str,
    standard_no: str,
    title: str,
    status: str,
    clause: str,
    section_path: str,
    page_start: int,
    page_end: int,
    table_no: str,
    source_url: str,
    corpus_version: str,
    doc_kind: str,
    source: str,
    source_file: str,
    usable_as_evidence: bool,
    clause_path: Optional[Sequence[str]] = None,
    parent_clause: str = "",
    parent_title: str = "",
    parent_first_sentence: str = "",
    depth: int = 0,
    depth_uncertain: bool = False,
    chunk_type: str = "text",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    metadata = {
        "tier": tier,
        "standard_no": standard_no,
        "title": title,
        "status": status,
        "clause": clause,
        "section_path": section_path,
        "page_start": page_start,
        "page_end": page_end,
        "table_no": table_no,
        "source_url": source_url,
        "corpus_version": corpus_version,
        "doc_kind": doc_kind,
        "source": source,
        "source_file": source_file,
        "path": section_path,
        "usable_as_evidence": usable_as_evidence,
        "clause_path": json.dumps(list(clause_path or []), ensure_ascii=False),
        "parent_clause": parent_clause,
        "parent_title": parent_title,
        "parent_first_sentence": parent_first_sentence,
        "depth": int(depth),
        "depth_uncertain": bool(depth_uncertain),
        "chunk_type": chunk_type,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return metadata


def _chunk_table_no(buffer: Sequence[str], current_table: str) -> str:
    if not current_table:
        return ""
    has_table = any(line.lstrip().startswith("|") for line in buffer)
    has_caption = any(_table_caption(line) for line in buffer)
    return current_table if (has_table or has_caption) else ""


def _section_path(standard_no: str, title: str, chapter: str, clause: str) -> str:
    parts = [f"{standard_no} {title}".strip()]
    if chapter:
        parts.append(chapter)
    if clause:
        parts.append(clause)
    return " > ".join(parts)


class StandardCorpusIngestor:
    """Tier-aware ingestion for Revision-1 official Markdown and legacy Markdown.

    Unlike the legacy :class:`Ingestor`, this class:
    * reads ``<!-- page:N -->`` anchors and labels every chunk with its page;
    * extracts chapter/clause/table metadata;
    * routes A/B/C/D chunks to separate collections through
      :class:`TieredCorpusStore`;
    * commits all successfully preflighted sources as one staged generation;
    * replaces whole source documents across tiers, never an implicit tier prune.
    """

    def __init__(
        self,
        store: Any,
        *,
        corpus_dir: Optional[str] = None,
        corpus_version: Optional[str] = None,
        standards_meta_path: Optional[str] = None,
        ocr_corrections_path: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._store = store
        self._logger = logger or logging.getLogger(__name__)
        self._corpus_dir = Path(corpus_dir).resolve() if corpus_dir else None
        self._default_version = corpus_version or str(
            getattr(getattr(store, "_settings", None), "corpus_version", "") or ""
        )
        self._meta = self._load_standards_meta(standards_meta_path)
        self._ocr_corrections = load_corrections(ocr_corrections_path)
        self._normalizations = load_normalizations()
        self._guarded_rules = load_guarded_global_rules()
        self.last_failures: List[Dict[str, Any]] = []
        self.last_commit: Optional[int] = None

    def _text_parts(
        self,
        content: str,
        *,
        source_name: str,
        page: Optional[int],
        tier: Optional[str] = None,
    ) -> List[tuple[str, str, List[str], List[str]]]:
        """Pack content, apply OCR corrections, then global typography rules."""
        parts: List[tuple[str, str, List[str], List[str]]] = []
        for original in _pack(content):
            corrected, ocr_applied = apply_corrections(
                source_name,
                page,
                original,
                self._ocr_corrections,
            )
            normalized, norm_applied = self._normalize_text(
                corrected, tier=tier
            )
            parts.append((original, normalized, ocr_applied, norm_applied))
        return parts

    def _normalize_text(
        self,
        text: str,
        *,
        tier: Optional[str],
    ) -> tuple[str, List[str]]:
        normalized, applied = apply_normalizations(text, self._normalizations)
        if str(tier or "").upper() in {"A", "B"}:
            normalized, guarded = apply_guarded_global_rules(
                normalized, self._guarded_rules
            )
            applied.extend(guarded)
        return normalized, applied

    @staticmethod
    def _with_text_metadata(
        metadata: Dict[str, Any],
        original: str,
        corrected: str,
        applied: Sequence[str],
        normalizations: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Record provenance for a chunk whose text was corrected/normalized."""
        if applied or normalizations:
            metadata["content_original"] = original
        if applied:
            metadata["ocr_corrections_applied"] = json.dumps(
                list(applied), ensure_ascii=False
            )
        if normalizations:
            metadata["normalizations_applied"] = json.dumps(
                list(normalizations), ensure_ascii=False
            )
        return metadata

    @staticmethod
    def _load_standards_meta(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
        meta_path = Path(path) if path else PROJECT_ROOT / "data" / "standards_meta.json"
        if not meta_path.exists():
            return {}
        try:
            entries = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {entry["standard_no"]: entry for entry in entries if entry.get("standard_no")}

    def _source_label(self, path: Path) -> str:
        resolved = path.resolve()
        if self._corpus_dir is not None:
            for root in (self._corpus_dir, self._corpus_dir.parent):
                try:
                    return resolved.relative_to(root).as_posix()
                except ValueError:
                    continue
        return resolved.name

    def parse_file(
        self,
        path: str,
        *,
        tier: Optional[str] = None,
        corpus_version: Optional[str] = None,
    ) -> tuple[List[Chunk], List[Dict[str, Any]]]:
        """Parse one file into tier-aware chunks.

        Args:
            path: Markdown file path.
            tier: Optional explicit A/B/C/D override.
            corpus_version: Version to record in metadata.

        Returns:
            tuple: ``(chunks, parse_failures)``.
        """
        source = Path(path)
        markdown = read_text_file(str(source))
        version = corpus_version or self._default_version or "unknown"
        selected = (tier or _detect_tier(markdown)).upper()
        if selected not in {"A", "B", "C", "D"}:
            raise ValueError(f"unknown corpus tier: {tier!r}")
        source_name = source.name
        source_file = self._source_label(source)
        source_key = canonical_file_source_key(source)
        failures: List[Dict[str, Any]] = []
        if selected == "A":
            chunks = self._parse_standard(
                markdown, source_name=source_name, source_file=source_file, version=version
            )
        elif selected == "B":
            chunks, failures = self._parse_amendment(
                markdown, source_name=source_name, source_file=source_file, version=version
            )
        elif selected == "C":
            chunks = self._parse_catalog(
                markdown, source_name=source_name, source_file=source_file, version=version
            )
        else:
            chunks = self._parse_legacy(
                markdown,
                source_name=source_name,
                source_file=source_file,
                version=version,
                path=source,
            )
        for chunk in chunks:
            # Explicit persistent identity is carried by parsed metadata even
            # when direct API callers omit corpus_dir or switch to --file/glob.
            chunk.metadata[_RAIL_SOURCE_KEY] = source_key
        return chunks, failures

    # -- A: standards -----------------------------------------------------
    def _parse_standard(
        self,
        markdown: str,
        *,
        source_name: str,
        source_file: str,
        version: str,
    ) -> List[Chunk]:
        front = _read_frontmatter(markdown)
        raw_number = front.get("标准编号") or front.get("_heading") or source_name
        standard_no = normalize(raw_number) or raw_number
        title = front.get("标准名称") or front.get("_heading") or standard_no
        status = front.get("状态") or "未知"
        source_url = front.get("官方来源") or f"local://{source_file}"
        pages = _split_pages(markdown)
        body_start = _find_body_start(pages)
        tree = parse_clause_tree(
            markdown, standard_no=standard_no, source_file=source_file
        )
        by_clause = dict(tree.get("by_clause") or {})
        node_by_line = {
            int(node["line_start"]): node for node in tree.get("nodes") or []
        }
        records_by_page = _records_by_page(markdown)
        chunks: List[Chunk] = []
        base = {
            "tier": "A",
            "standard_no": standard_no,
            "title": title,
            "status": status,
            "source_url": source_url,
            "corpus_version": version,
            "doc_kind": "standard",
            "source": source_name,
            "source_file": source_file,
            "usable_as_evidence": True,
        }

        def structure_fields(path: Sequence[str]) -> Dict[str, Any]:
            if not path:
                return {
                    "clause_path": [],
                    "parent_clause": "",
                    "parent_title": "",
                    "parent_first_sentence": "",
                    "depth": 0,
                    "depth_uncertain": False,
                }
            node = by_clause.get(path[-1])
            parent_no = str((node or {}).get("parent") or "")
            parent = by_clause.get(parent_no) if parent_no else None
            return {
                "clause_path": list(path),
                "parent_clause": parent_no,
                "parent_title": str((parent or {}).get("title") or ""),
                "parent_first_sentence": str(
                    (parent or {}).get("first_sentence") or ""
                ),
                "depth": len(path),
                "depth_uncertain": (
                    bool(node.get("depth_uncertain")) if node is not None else True
                ),
            }

        # Front matter: cover, contents, foreword. No clause parsing.
        for page, text in pages[:body_start]:
            prepared = _prepare_page_records(records_by_page.get(page, []))
            lines = [line for _line_no, line in prepared]
            if not lines:
                lines = _prepare_page_lines(text)
            if not lines:
                continue
            content = "\n".join(lines).strip()
            section = _section_path(standard_no, title, "前置部分", "")
            fields = structure_fields([])
            for original, part, applied, normalizations in self._text_parts(
                content, source_name=source_name, page=page, tier="A"
            ):
                meta = _new_chunk_meta(
                    **base,
                    clause="",
                    section_path=section,
                    page_start=page,
                    page_end=page,
                    table_no="",
                    **fields,
                )
                self._with_text_metadata(
                    meta, original, part, applied, normalizations
                )
                chunks.append(Chunk(part, meta))

        chapter = ""
        clause = ""
        clause_path: List[str] = []
        current_table = ""
        in_clause_index = False
        index_section = f"{standard_no} {title} > 附录：条款编号索引"
        for page, text in pages[body_start:]:
            prepared = _prepare_page_records(records_by_page.get(page, []))
            if not prepared:
                prepared = [(0, line) for line in _prepare_page_lines(text)]
            buffer: List[str] = []

            def flush() -> None:
                nonlocal buffer
                if not buffer:
                    return
                content = "\n".join(buffer).strip()
                if in_clause_index:
                    index_base = {**base, "usable_as_evidence": False}
                    for original, part, applied, normalizations in self._text_parts(
                        content, source_name=source_name, page=page, tier="A"
                    ):
                        meta = _new_chunk_meta(
                            **index_base,
                            clause="",
                            section_path=index_section,
                            page_start=page,
                            page_end=page,
                            table_no="",
                            chunk_type="clause_index",
                        )
                        self._with_text_metadata(
                            meta, original, part, applied, normalizations
                        )
                        chunks.append(Chunk(part, meta))
                else:
                    table_no = _chunk_table_no(buffer, current_table)
                    section = _section_path(standard_no, title, chapter, clause)
                    fields = structure_fields(clause_path)
                    for original, part, applied, normalizations in self._text_parts(
                        content, source_name=source_name, page=page, tier="A"
                    ):
                        meta = _new_chunk_meta(
                            **base,
                            clause=clause,
                            section_path=section,
                            page_start=page,
                            page_end=page,
                            table_no=table_no,
                            **fields,
                        )
                        self._with_text_metadata(
                            meta, original, part, applied, normalizations
                        )
                        chunks.append(Chunk(part, meta))
                buffer = []

            for line_no, line in prepared:
                if not line.strip():
                    if buffer:
                        buffer.append("")
                    continue
                if _CLAUSE_INDEX_HEADING_RE.match(line):
                    flush()
                    in_clause_index = True
                    current_table = ""
                    clause = ""
                    clause_path = []
                    chapter = ""
                    buffer.append(line)
                    continue
                if in_clause_index:
                    buffer.append(line)
                    continue
                node = node_by_line.get(line_no)
                if node:
                    node_type = str(node.get("node_type") or "")
                    if node_type == "chapter":
                        flush()
                        chapter = f"{node.get('clause_no')} {node.get('title')}".strip()
                        clause = ""
                        clause_path = [str(node.get("clause_no"))]
                        current_table = ""
                    elif node_type == "appendix":
                        flush()
                        chapter = f"{node.get('clause_no')} {node.get('title')}".strip()
                        clause = ""
                        clause_path = [str(node.get("clause_no"))]
                        current_table = ""
                    elif node_type == "clause":
                        flush()
                        clause = str(node.get("clause_no"))
                        clause_path = clause_components(clause)
                        current_table = ""
                caption = _table_caption(line)
                if caption:
                    # A clause can contain several tables (e.g. GB/T 5599-2019
                    # page 12).  Close the previous block so every table gets
                    # its own chunk and an unambiguous table_no.
                    flush()
                    current_table = caption
                buffer.append(line)
            flush()

        # Semantic table chunks are appended for standards that have a
        # Revision-2 table JSON.  The raw OCR table chunks above are kept for
        # byte-level traceability; these chunks expose the parameter /
        # condition / limit structure.
        for table in load_tables(standard_no):
            table_path = [str(item) for item in table.get("clause_path") or []]
            if not table_path and table.get("clause_no"):
                table_path = clause_components(str(table["clause_no"]))
            fields = structure_fields(table_path)
            clause_no = str(table.get("clause_no") or "")
            section = (
                f"{standard_no} {title} > {clause_no} > "
                f"{table.get('table_no')} {table.get('title')}"
            )
            table_no = str(table.get("table_no") or "")
            table_stem = Path(source_name).stem
            table_number = table_no.split("(")[0].replace("表", "")
            table_suffix = "_2" if "续" in table_no else ""
            table_json = (
                f"data/tables/{table_stem}_table{table_number}{table_suffix}.json"
            )
            metadata = _new_chunk_meta(
                **base,
                clause=clause_no,
                section_path=section,
                page_start=int(table.get("page") or 1),
                page_end=int(table.get("page") or 1),
                table_no=table_no,
                **fields,
                chunk_type="table",
                extra_metadata={
                    "page": int(table.get("page") or 1),
                    "row_dimensions": json.dumps(
                        table.get("row_dimensions") or [], ensure_ascii=False
                    ),
                    "col_dimensions": json.dumps(
                        table.get("column_dimensions") or [], ensure_ascii=False
                    ),
                    "table_title": str(table.get("title") or ""),
                    "table_json": table_json,
                    "continues": str(table.get("continues") or ""),
                    "continued_by": str(table.get("continued_by") or ""),
                },
            )
            table_text = table_to_text(table)
            normalized_table, table_normalizations = self._normalize_text(
                table_text, tier="A"
            )
            self._with_text_metadata(
                metadata,
                table_text,
                normalized_table,
                (),
                table_normalizations,
            )
            chunks.append(Chunk(normalized_table, metadata))

        meta_entry = self._meta.get(standard_no) or {}
        cover = meta_entry.get("cover") if isinstance(meta_entry, dict) else None
        if isinstance(cover, dict) and cover.get("title_zh"):
            ics_values = cover.get("ics") or []
            if isinstance(ics_values, str):
                ics_values = [ics_values]
            ics_text = ";".join(str(item) for item in ics_values)
            replaces = str(cover.get("replaces") or "无")
            cover_content = "｜".join(
                [
                    standard_no,
                    str(cover.get("title_zh") or title),
                    str(cover.get("title_en") or ""),
                    f"ICS {ics_text}" if ics_text else "ICS",
                    str(cover.get("publish_date") or ""),
                    str(cover.get("implement_date") or ""),
                    replaces,
                ]
            )
            cover_metadata = _new_chunk_meta(
                **base,
                clause="",
                section_path=f"{standard_no} {title} > 封面",
                page_start=1,
                page_end=1,
                table_no="",
                clause_path=[],
                depth=0,
                depth_uncertain=False,
                chunk_type="cover",
                extra_metadata={
                    "title_zh": str(cover.get("title_zh") or ""),
                    "title_en": str(cover.get("title_en") or ""),
                    "ics": ics_text,
                    "publish_date": str(cover.get("publish_date") or ""),
                    "implement_date": str(cover.get("implement_date") or ""),
                    "replaces": replaces,
                    "issuers": "；".join(
                        str(item) for item in (cover.get("issuers") or [])
                    ),
                },
            )
            normalized_cover, cover_normalizations = self._normalize_text(
                cover_content, tier="A"
            )
            self._with_text_metadata(
                cover_metadata,
                cover_content,
                normalized_cover,
                (),
                cover_normalizations,
            )
            chunks.append(Chunk(normalized_cover, cover_metadata))
        return chunks

    # -- B: NRA amendments ------------------------------------------------
    def _parse_amendment(
        self,
        markdown: str,
        *,
        source_name: str,
        source_file: str,
        version: str,
    ) -> tuple[List[Chunk], List[Dict[str, Any]]]:
        front = _read_frontmatter(markdown)
        doc_title = front.get("_heading") or source_file
        source_url = front.get("官方来源") or f"local://{source_file}"
        pages = _split_pages(markdown)
        records: List[tuple[int, str]] = []
        for page, text in pages:
            for line in text.splitlines():
                if _PAGE_HEADING_RE.match(line):
                    continue
                records.append((page, line))

        title_to_no: Dict[str, str] = {}
        for _page, line in records:
            match = _AMENDMENT_TITLE_RE.match(line)
            if match:
                standard_no = normalize(match.group(2)) or match.group(2)
                title_to_no[match.group(1).strip()] = standard_no
        title_to_no_compact = {
            re.sub(r"\s+", "", title): number for title, number in title_to_no.items()
        }

        starts: List[Dict[str, Any]] = []
        for index, (_page, line) in enumerate(records):
            stripped = line.strip()
            heading = _AMENDMENT_HEADING_RE.match(stripped)
            title: Optional[str] = None
            content_index = index + 1
            if heading:
                title = heading.group(1).strip()
            else:
                title_only = _AMENDMENT_TITLE_ONLY_RE.match(stripped)
                if title_only:
                    cursor = index + 1
                    while cursor < len(records) and not records[cursor][1].strip():
                        cursor += 1
                    if cursor < len(records) and records[cursor][1].strip().startswith("局部修订条文"):
                        title = title_only.group(1).strip()
                        content_index = cursor + 1
            if title is not None:
                starts.append(
                    {
                        "start": index,
                        "content_start": content_index,
                        "title": title,
                    }
                )

        chunks: List[Chunk] = []
        failures: List[Dict[str, Any]] = []
        for position, info in enumerate(starts):
            title = info["title"]
            standard_no = title_to_no.get(title) or title_to_no_compact.get(
                re.sub(r"\s+", "", title)
            )
            end = starts[position + 1]["start"] if position + 1 < len(starts) else len(records)
            if not standard_no:
                page = records[info["start"]][0]
                failures.append(
                    {
                        "source_file": source_file,
                        "page": page,
                        "reason": f"无法将局部修订条文标题映射到标准号: {title}",
                    }
                )
                continue
            meta_entry = self._meta.get(standard_no, {})
            target_title = meta_entry.get("title") or title
            status = meta_entry.get("status") or "未知"
            section = (
                f"{doc_title} > {standard_no} {target_title} > 局部修订条文"
            )
            base = {
                "tier": "B",
                "standard_no": standard_no,
                "title": target_title,
                "status": status,
                "source_url": source_url,
                "corpus_version": version,
                "doc_kind": "amendment",
                "source": source_name,
                "source_file": source_file,
                "usable_as_evidence": True,
            }
            content_records = records[info["content_start"] : end]
            chunks.extend(
                self._chunk_records(
                    content_records,
                    base=base,
                    section_path=section,
                    source_file=source_file,
                    source_name=source_name,
                    amendment_items=True,
                )
            )
        return chunks, failures

    def _chunk_records(
        self,
        records: Sequence[tuple[int, str]],
        *,
        base: Dict[str, Any],
        section_path: str,
        source_file: str,
        source_name: str,
        amendment_items: bool = False,
    ) -> List[Chunk]:
        """Chunk a page-bounded record sequence with clause/table metadata."""
        chunks: List[Chunk] = []
        clause = ""
        current_table = ""
        current_page: Optional[int] = None
        buffer: List[str] = []

        def flush() -> None:
            nonlocal buffer
            if not buffer or current_page is None:
                buffer = []
                return
            content = "\n".join(buffer).strip()
            table_no = _chunk_table_no(buffer, current_table)
            for original, part, applied, normalizations in self._text_parts(
                content,
                source_name=source_name,
                page=current_page,
                tier=str(base.get("tier") or ""),
            ):
                meta = _new_chunk_meta(
                    **base,
                    clause=clause,
                    section_path=section_path,
                    page_start=current_page,
                    page_end=current_page,
                    table_no=table_no,
                )
                self._with_text_metadata(
                    meta, original, part, applied, normalizations
                )
                chunks.append(Chunk(part, meta))
            buffer = []

        for page, line in records:
            if current_page is not None and page != current_page:
                flush()
            current_page = page
            if not line.strip():
                if buffer:
                    buffer.append("")
                continue
            if _page_footer(line, page):
                continue
            if amendment_items:
                item = _AMENDMENT_ITEM_RE.match(line)
                if item:
                    flush()
                    clause = item.group(1)
                    current_table = ""
            clause_heading = _clause_heading(line)
            if clause_heading:
                flush()
                clause = _extract_clause_meta(line)
                current_table = ""
            caption = _table_caption(line)
            if caption:
                flush()
                current_table = caption
            buffer.append(line)
        flush()
        return chunks

    # -- C: NRA current catalogues ---------------------------------------
    def _parse_catalog(
        self,
        markdown: str,
        *,
        source_name: str,
        source_file: str,
        version: str,
    ) -> List[Chunk]:
        front = _read_frontmatter(markdown)
        doc_title = front.get("_heading") or source_file
        source_url = front.get("官方来源") or f"local://{source_file}"
        pages = _split_pages(markdown)
        chunks: List[Chunk] = []
        category = "标准目录"
        for page, text in pages:
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped or _PAGE_HEADING_RE.match(line):
                    continue
                if stripped in {"铁路行业标准", "铁路国家标准", "工程建设标准"}:
                    category = stripped
                    continue
                match = _CATALOG_ROW_RE.match(line)
                if not match:
                    continue
                standard_no = normalize(match.group(2)) or match.group(2)
                title = match.group(3).strip()
                section = f"{doc_title} > {category}"
                meta = _new_chunk_meta(
                    tier="C",
                    standard_no=standard_no,
                    title=title,
                    status="现行",
                    clause="",
                    section_path=section,
                    page_start=page,
                    page_end=page,
                    table_no="",
                    source_url=source_url,
                    corpus_version=version,
                    doc_kind="catalog",
                    source=source_name,
                    source_file=source_file,
                    usable_as_evidence=True,
                )
                original, corrected, applied, normalizations = self._text_parts(
                    stripped,
                    source_name=source_name,
                    page=page,
                    tier="C",
                )[0]
                self._with_text_metadata(
                    meta, original, corrected, applied, normalizations
                )
                chunks.append(Chunk(corrected, meta))
        return chunks

    # -- D: legacy secondary material ------------------------------------
    def _parse_legacy(
        self,
        markdown: str,
        *,
        source_name: str,
        source_file: str,
        version: str,
        path: Path,
    ) -> List[Chunk]:
        front = _read_frontmatter(markdown)
        title = front.get("_heading") or path.stem
        standard_no = f"LEGACY-{path.stem.upper()}"
        source_url = f"local://{source_file}"
        splitter = MarkdownHierarchySplitter()
        chunks: List[Chunk] = []
        for parsed in splitter.parse(markdown):
            section = str(parsed.metadata.get("path") or title)
            clause_heading = str(parsed.metadata.get("section") or "")
            clause = _extract_clause_meta(clause_heading) if _clause_heading(clause_heading) else ""
            table_no = ""
            for line in parsed.content.splitlines():
                caption = _table_caption(line)
                if caption:
                    table_no = caption
                    break
            for original, part, applied, normalizations in self._text_parts(
                parsed.content,
                source_name=source_name,
                page=1,
                tier="D",
            ):
                meta = _new_chunk_meta(
                    tier="D",
                    standard_no=standard_no,
                    title=title,
                    status="未知",
                    clause=clause,
                    section_path=section,
                    page_start=1,
                    page_end=1,
                    table_no=table_no,
                    source_url=source_url,
                    corpus_version=version,
                    doc_kind="secondary",
                    source=source_name,
                    source_file=source_file,
                    usable_as_evidence=False,
                )
                self._with_text_metadata(
                    meta, original, part, applied, normalizations
                )
                chunks.append(Chunk(part, meta))
        return chunks

    # -- batch / report ---------------------------------------------------
    def preflight_files(
        self,
        paths: Sequence[str],
        *,
        tier: Optional[str] = None,
        corpus_version: Optional[str] = None,
    ) -> tuple[List[Chunk], List[IngestOutcome], List[Dict[str, Any]]]:
        """Read/parse/validate a Markdown batch without touching a store.

        This pure Revision is shared by :meth:`ingest_files` and the CLI so that
        ``--reset`` cannot delete anything before empty/missing/bad-encoding/
        zero-chunk/partial-segment failures have been ruled out.
        """
        version = corpus_version or self._default_version or "unknown"
        outcomes: List[IngestOutcome] = []
        collected: List[Chunk] = []
        failures: List[Dict[str, Any]] = []
        if not paths:
            failures.append(
                {"source_file": "<batch>", "page": None, "reason": "no input files"}
            )
        for raw_path in paths:
            path = Path(raw_path)
            try:
                chunks, file_failures = self.parse_file(
                    str(path), tier=tier, corpus_version=version
                )
            except Exception as exc:  # noqa: BLE001 - report and continue
                self._logger.exception("Failed to parse %s", path)
                outcomes.append(IngestOutcome(str(path), 0, str(exc), False))
                failures.append(
                    {"source_file": self._source_label(path), "page": None, "reason": str(exc)}
                )
                continue
            if not chunks:
                outcomes.append(IngestOutcome(str(path), 0, "no chunks produced", False))
                if file_failures:
                    failures.extend(file_failures)
                else:
                    failures.append(
                        {
                            "source_file": self._source_label(path),
                            "page": None,
                            "reason": "no chunks produced",
                        }
                    )
                continue
            if file_failures:
                reason = f"partial parse failure: {len(file_failures)} segment(s) could not be mapped"
                outcomes.append(IngestOutcome(str(path), 0, reason, False))
                failures.extend(file_failures)
                continue
            collected.extend(chunks)
            outcomes.append(IngestOutcome(str(path), len(chunks), None, False))

        self.last_failures = failures
        self.last_commit = None
        if failures or not collected:
            if not failures:
                failures.append(
                    {
                        "source_file": "<batch>",
                        "page": None,
                        "reason": "no chunks produced",
                    }
                )
            self.last_failures = failures
            outcomes = [
                replace(
                    outcome,
                    chunks=0,
                    error="batch not committed: preflight failed",
                    committed=False,
                )
                if outcome.error is None and outcome.chunks > 0
                else outcome
                for outcome in outcomes
            ]
            return [], outcomes, failures
        return collected, outcomes, failures

    def commit_preflight(
        self,
        chunks: Sequence[Chunk],
        outcomes: Sequence[IngestOutcome],
        *,
        corpus_version: Optional[str] = None,
        prune_missing: bool = False,
    ) -> tuple[List[IngestOutcome], List[Dict[str, Any]], Optional[int]]:
        """Publish one already-preflighted Markdown batch as one transaction."""
        version = corpus_version or self._default_version or "unknown"
        if not chunks:
            raise ValueError("cannot commit an empty preflighted batch")
        result_outcomes = list(outcomes)
        failures: List[Dict[str, Any]] = []
        self.last_failures = []
        self.last_commit = None
        try:
            replacer = getattr(self._store, "replace_version", None)
            if not callable(replacer):
                raise TypeError("store does not provide atomic replace_version")
            written = int(
                replacer(list(chunks), version, full_snapshot=bool(prune_missing))
            )
        except Exception as exc:  # noqa: BLE001 - report commit failure to caller
            self._logger.exception("Failed to commit ingestion batch")
            failures.append(
                {
                    "source_file": "<batch>",
                    "page": None,
                    "reason": f"batch not committed: {exc}",
                }
            )
            self.last_failures = failures
            result_outcomes = [
                replace(
                    outcome,
                    chunks=0,
                    error=f"batch not committed: {exc}",
                    committed=False,
                )
                if outcome.error is None and outcome.chunks > 0
                else outcome
                for outcome in result_outcomes
            ]
            return result_outcomes, failures, None

        self.last_commit = written
        result_outcomes = [
            replace(outcome, committed=True)
            if outcome.error is None and outcome.chunks > 0
            else outcome
            for outcome in result_outcomes
        ]
        return result_outcomes, failures, written

    def ingest_files(
        self,
        paths: Sequence[str],
        *,
        tier: Optional[str] = None,
        corpus_version: Optional[str] = None,
        prune_missing: bool = False,
    ) -> tuple[List[IngestOutcome], List[Dict[str, Any]]]:
        """Preflight a whole Markdown batch, then publish it atomically or not.

        This atomic batch boundary covers the standard-Markdown ingestor only.
        Mixed Markdown/PDF and multi-PDF CLI/direct batches are rejected by
        their entry points before any write; they are not rolled back here.
        """
        version = corpus_version or self._default_version or "unknown"
        collected, outcomes, failures = self.preflight_files(
            paths, tier=tier, corpus_version=version
        )
        if failures or not collected:
            return outcomes, failures
        committed_outcomes, failures, _written = self.commit_preflight(
            collected,
            outcomes,
            corpus_version=version,
            prune_missing=prune_missing,
        )
        return committed_outcomes, failures

    def ingest_directory(
        self,
        corpus_dir: Optional[str] = None,
        *,
        tier: Optional[str] = None,
        corpus_version: Optional[str] = None,
        prune_missing: bool = False,
    ) -> tuple[List[IngestOutcome], List[Dict[str, Any]]]:
        """Ingest the shared visible-only Markdown snapshot under a directory.

        Hidden inputs are not part of this default snapshot.  When
        ``prune_missing=True``, any hidden supported input or visible PDF found
        by the independent preflight refuses the whole prune before writes;
        the caller can then ingest those inputs explicitly or rebuild with
        ``--reset`` instead of silently deleting their old sources.
        """
        root = Path(corpus_dir) if corpus_dir else self._corpus_dir
        if root is None:
            raise ValueError("corpus_dir is required")
        paths, unscanned = find_corpus_sources(root)
        if prune_missing:
            hidden = find_ignored_hidden_supported_inputs(root)
            if unscanned or hidden:
                shown = sorted(unscanned + hidden)
                raise ValueError(
                    "prune_missing refused: corpus directory contains unsupported "
                    "or hidden supported inputs outside the visible Markdown "
                    "snapshot: "
                    + ", ".join(str(path) for path in shown[:5])
                )
        return self.ingest_files(
            paths,
            tier=tier,
            corpus_version=corpus_version,
            prune_missing=prune_missing,
        )

    def write_index_report(
        self,
        path: Optional[str] = None,
        *,
        corpus_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Write ``data/index_report.json`` from the current store contents."""
        version = corpus_version or self._default_version or "unknown"
        report = build_index_report(
            self._store,
            corpus_version=version,
            parse_failures=self.last_failures,
        )
        target = Path(path) if path else PROJECT_ROOT / "data" / "index_report.json"
        target.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return report


_REPORT_FIELDS = [
    "tier",
    "standard_no",
    "title",
    "status",
    "clause",
    "section_path",
    "page_start",
    "page_end",
    "table_no",
    "source_url",
    "corpus_version",
]
_REQUIRED_REPORT_FIELDS = [
    "tier",
    "standard_no",
    "page_start",
    "page_end",
    "source_url",
    "corpus_version",
]


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return False


def _missing_rate(records: Sequence[Any], field: str) -> float:
    if not records:
        return 0.0
    missing = sum(
        1 for record in records if _is_missing(record.metadata.get(field))
    )
    return round(missing / len(records), 6)


def build_index_report(
    store: Any,
    *,
    corpus_version: str,
    parse_failures: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build the machine-readable ingestion report for a tiered store.

    Args:
        store: Tiered corpus store.
        corpus_version: Version recorded on the current chunks.
        parse_failures: Parser-reported failures (chunk-level parse failures).

    Returns:
        Dict[str, Any]: Report with collection counts, lengths and missing rates.
    """
    try:
        records = store.all_chunks(include_aux=True, include_clause_index=True)
    except TypeError:  # legacy single-collection store
        try:
            records = store.all_chunks(include_clause_index=True)
        except TypeError:
            records = store.all_chunks()
    try:
        clause_index_records = store.clause_index_chunks()
    except (AttributeError, TypeError):
        clause_index_records = [
            record
            for record in records
            if str(record.metadata.get("chunk_type") or "") == "clause_index"
        ]
    if hasattr(store, "collection_names"):
        tier_names = dict(store.collection_names)
    else:
        tier_names = {"A": store.collection_name}
    if hasattr(store, "collection_counts"):
        counts = store.collection_counts()
    else:
        counts = {store.collection_name: store.count()}

    grouped: Dict[str, List[Any]] = {tier: [] for tier in (*tier_names.keys(), "legacy")}
    for record in records:
        tier = str(record.metadata.get("tier") or "legacy")
        if tier not in grouped:
            tier = "legacy"
        grouped[tier].append(record)

    collections: Dict[str, Any] = {}
    for tier, name in tier_names.items():
        group = grouped.get(tier, [])
        counts_key = name
        group_clause_index = sum(
            1
            for record in group
            if str(record.metadata.get("chunk_type") or "") == "clause_index"
        )
        collections[name] = {
            "tier": tier,
            "chunks": len(group) if group else int(counts.get(counts_key, len(group))),
            "evidence_chunks": (
                0 if tier == "D" else max(0, len(group) - group_clause_index)
            ),
            "clause_index_chunks": group_clause_index,
            "avg_chars": round(
                sum(len(record.content) for record in group) / max(1, len(group)), 1
            ),
            "metadata_missing_rates": {
                field: _missing_rate(group, field) for field in _REPORT_FIELDS
            },
            "required_fields_missing_rates": {
                field: _missing_rate(group, field) for field in _REQUIRED_REPORT_FIELDS
            },
            "clause_empty_rate": _missing_rate(group, "clause"),
            "table_no_empty_rate": _missing_rate(group, "table_no"),
        }
    if "legacy" in grouped and grouped["legacy"]:
        name = "legacy"
        group = grouped["legacy"]
        group_clause_index = sum(
            1
            for record in group
            if str(record.metadata.get("chunk_type") or "") == "clause_index"
        )
        collections[name] = {
            "tier": "legacy",
            "chunks": len(group),
            "evidence_chunks": max(0, len(group) - group_clause_index),
            "clause_index_chunks": group_clause_index,
            "avg_chars": round(
                sum(len(record.content) for record in group) / max(1, len(group)), 1
            ),
            "metadata_missing_rates": {
                field: _missing_rate(group, field) for field in _REPORT_FIELDS
            },
            "required_fields_missing_rates": {
                field: _missing_rate(group, field) for field in _REQUIRED_REPORT_FIELDS
            },
            "clause_empty_rate": _missing_rate(group, "clause"),
            "table_no_empty_rate": _missing_rate(group, "table_no"),
        }

    return {
        "corpus_version": corpus_version,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "total_chunks": len(records),
        "evidence_chunks": int(getattr(store, "count", lambda: len(records))()),
        "aux_chunks": int(getattr(store, "aux_count", lambda: 0)()),
        "clause_index_chunks": len(clause_index_records),
        "metadata_fields": _REPORT_FIELDS,
        "required_fields": _REQUIRED_REPORT_FIELDS,
        "metadata_missing_rates": {
            field: _missing_rate(records, field) for field in _REPORT_FIELDS
        },
        "required_fields_missing_rates": {
            field: _missing_rate(records, field) for field in _REQUIRED_REPORT_FIELDS
        },
        "clause_empty_rate": _missing_rate(records, "clause"),
        "table_no_empty_rate": _missing_rate(records, "table_no"),
        "collections": collections,
        "parse_failures": list(parse_failures or []),
        "determinism": {
            "hnsw_space": "l2",
            "search_ef": HNSW_SEARCH_EF,
            "construction_ef": HNSW_CONSTRUCTION_EF,
            "M": HNSW_M,
            "num_threads": HNSW_NUM_THREADS,
            "random_seed": {
                "python_hash_seed": 0,
                "hnsw": (
                    "chromadb 1.4.1/HNSW does not expose a seed parameter; "
                    "determinism comes from single-threaded construction, fixed "
                    "ef/search_ef, source/location-addressed v3 chunk ids and sorted insertion"
                ),
            },
            "rerun_rule": "同配置（同一索引、同一评测集）连跑两次，HitRate@5 与 MRR 必须完全一致",
            "verified_by": "scripts/ci_gate.py",
        },
        "notes": [
            "A/B/C 的 page_start/page_end 来自 <!-- page:N --> 锚点；D 级无页码锚点，按单页文本记 1，不作为证据。",
            "clause_index 为附录“条款编号索引”块，默认检索与证据计数均排除，仅通过 clause_index_chunks() 用于条款号→页码路由。",
            "Chroma metadata 不接受 null；无法解析的 clause/table_no 以空字符串存储，并在本报告中计入空值率。",
            "v3 逻辑块键由持久来源键、collection/tier、语料版本、块类型、结构定位和解析顺序出现序号决定；"
            "展示路径不参与身份，同定位同文兄弟按结构序号分别保留；"
            "整源新代次完整写入后以持久化 manifest 原子切换，旧代次仅作为不可见垃圾等待幂等 GC。",
        ],
    }


@dataclass(frozen=True)
class IngestOutcome:
    """Result of ingesting one source file.

    Args:
        source: File path as given by the caller.
        chunks: Number of chunks written (0 when the batch was not committed).
        error: Optional parse/commit reason.
        committed: Whether this outcome belongs to a published batch.
    """

    source: str
    chunks: int
    error: Optional[str] = None
    committed: bool = False

    @property
    def ok(self) -> bool:
        """Whether the file's chunks are visible in a committed generation."""
        return self.committed and self.chunks > 0 and self.error is None


def read_text_file(path: str) -> str:
    """Read a text file, tolerating UTF-8 BOM and legacy Chinese encodings.

    Args:
        path: File path.

    Returns:
        str: File contents.

    Raises:
        OSError: If the file cannot be read.
        UnicodeDecodeError: If no supported encoding decodes the file.
    """
    raw = Path(path).read_bytes()
    for encoding in _ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", raw, 0, len(raw), f"cannot decode {path}")


@dataclass(frozen=True)
class PreparedLegacyFile:
    """One fully read/split Markdown-or-PDF file before any store write."""

    chunks: tuple[Chunk, ...]
    outcome: IngestOutcome
    source_name: str
    source_key: str


class Ingestor:
    """Read, split and index source documents.

    A single Markdown/PDF file or one uploaded text source is one independent
    replacement transaction.  :meth:`ingest_many` preserves the historical
    per-file independent transactions for Markdown-only calls (a later failure
    does not roll back earlier Markdown files); any multi-file batch containing
    a PDF is refused before reading or writing because PDFs cannot join the
    atomic Markdown transaction.

    Args:
        store: Target knowledge store.
        splitter: Optional splitter override.
        loader: Optional PDF loader override (tests).
        logger: Optional logger.
    """

    def __init__(
        self,
        store: ChromaStore,
        *,
        splitter: Optional[MarkdownHierarchySplitter] = None,
        loader: Optional[object] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._store = store
        self._splitter = splitter or MarkdownHierarchySplitter()
        self._loader = loader
        self._logger = logger or logging.getLogger(__name__)

    def ingest_file(self, path: str) -> IngestOutcome:
        """Ingest one Markdown or PDF file.

        Args:
            path: Source file path.

        Returns:
            IngestOutcome: Written chunk count or the skip reason.
        """
        prepared = self.prepare_file(path)
        if not prepared.chunks:
            return prepared.outcome
        return self.ingest_prepared(prepared)

    def prepare_file(self, path: str) -> PreparedLegacyFile:
        """Read and split one file without touching the store."""
        source = Path(path)
        source_name = source.name
        source_key = canonical_file_source_key(source)
        if not source.exists():
            return PreparedLegacyFile(
                (),
                IngestOutcome(str(source), 0, "file not found"),
                source_name,
                source_key,
            )

        try:
            content = self._read(source)
        except Exception as exc:  # noqa: BLE001 - report per-file failure, keep going
            self._logger.exception("Failed to read %s", source)
            return PreparedLegacyFile(
                (),
                IngestOutcome(str(source), 0, str(exc)),
                source_name,
                source_key,
            )

        chunks = self._splitter.parse(content)
        if not chunks:
            self._logger.warning("No chunks produced from %s", source)
            return PreparedLegacyFile(
                (),
                IngestOutcome(str(source), 0, "no chunks produced"),
                source_name,
                source_key,
            )
        return PreparedLegacyFile(
            tuple(chunks),
            IngestOutcome(str(source), len(chunks), None, False),
            source_name,
            source_key,
        )

    def ingest_prepared(self, prepared: PreparedLegacyFile) -> IngestOutcome:
        """Commit one :meth:`prepare_file` result as a source-level transaction."""
        if not prepared.chunks:
            return prepared.outcome
        try:
            written = self._store.add_chunks(
                list(prepared.chunks),
                source_name=prepared.source_name,
                source_key=prepared.source_key,
            )
        except Exception as exc:  # noqa: BLE001 - report failure to the caller
            self._logger.exception("Failed to commit %s", prepared.outcome.source)
            return replace(
                prepared.outcome,
                chunks=0,
                error=f"not committed: {exc}",
                committed=False,
            )
        return replace(
            prepared.outcome,
            chunks=written,
            error=None,
            committed=bool(written),
        )

    def ingest_many(self, paths: Iterable[str]) -> List[IngestOutcome]:
        """Ingest a Markdown-only list sequentially, or exactly one PDF.

        Markdown-only calls keep per-file independent transactions and continue
        after a failure.  A batch containing a PDF with any other selected file
        (including multiple PDFs) is refused before any read/write; callers
        must submit one PDF per transaction or use the atomic standard-Markdown
        batch entry point for Markdown alone.

        Args:
            paths: Source file paths.

        Returns:
            List[IngestOutcome]: One outcome per file.
        """
        materialized = [str(path) for path in paths]
        if len(materialized) > 1 and any(
            Path(path).suffix.lower() == ".pdf" for path in materialized
        ):
            reason = (
                "batch not supported: mixed Markdown/PDF and multi-PDF batches "
                "are refused before any write; ingest one PDF per transaction"
            )
            return [
                IngestOutcome(path, 0, reason, False) for path in materialized
            ]
        return [self.ingest_file(path) for path in materialized]

    def ingest_text(self, markdown: str, source_name: str) -> IngestOutcome:
        """Ingest Markdown supplied directly (HTTP upload).

        Args:
            markdown: Markdown content.
            source_name: Non-blank logical name of at most 200 characters
                after trimming; surrounding whitespace is stripped and the
                normalized value is used for both display metadata and the
                ``upload:<name>`` persistent identity.

        Returns:
            IngestOutcome: Written chunk count.

        Raises:
            ValueError: If the normalized name is empty or over 200 characters.
            TypeError: If the name is not a string.
        """
        source_name = normalize_source_name(
            source_name, max_length=MAX_UPLOAD_SOURCE_NAME_LENGTH
        )
        chunks = self._splitter.parse(markdown)
        if not chunks:
            return IngestOutcome(source_name, 0, "no chunks produced")
        written = self._store.add_chunks(
            chunks,
            source_name=source_name,
            source_key=logical_source_key(source_name, namespace="upload"),
        )
        return IngestOutcome(source_name, written, None, bool(written))

    def _read(self, source: Path) -> str:
        """Read a source file, invoking MinerU for PDFs.

        Args:
            source: Source path.

        Returns:
            str: Markdown content.

        Raises:
            RuntimeError: If PDF support is not installed.
        """
        if source.suffix.lower() == ".pdf":
            return self._read_pdf(source)
        if source.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(
                f"unsupported file type {source.suffix!r}; use one of {SUPPORTED_SUFFIXES} or .pdf"
            )
        return read_text_file(str(source))

    def _read_pdf(self, source: Path) -> str:
        """Convert a PDF to Markdown through MinerU.

        Args:
            source: PDF path.

        Returns:
            str: Markdown content.

        Raises:
            RuntimeError: If ``magic-pdf`` is not installed.
        """
        loader = self._loader
        if loader is None:
            try:
                from .pdf_loader import MinerULoader
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "PDF ingestion requires the MinerU toolchain; "
                    "install requirements-pdf.txt and run `magic-pdf` once"
                ) from exc
            loader = MinerULoader()
        return loader.parse_pdf(str(source))


def find_source_files(pattern: str) -> List[str]:
    """Expand a glob into a sorted list of ingestible files.

    Args:
        pattern: Glob pattern (``**`` is recursive).

    Returns:
        List[str]: Matching file paths.
    """
    matches = [
        path
        for path in glob.glob(pattern, recursive=True)
        if Path(path).suffix.lower() in SUPPORTED_SUFFIXES + (".pdf",)
    ]
    return sorted(matches)


# These hidden, normally unrelated trees are deliberately not traversed by
# the independent prune preflight.  The conservative --corpus route refuses
# prune when one exists, so an uninspected tree can never become implicitly
# "missing" and have its previously indexed inputs deleted.
_PRUNE_SKIPPED_HIDDEN_DIRS = frozenset(
    {
        ".git",
        ".venv",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".hypothesis",
        ".cache",
    }
)
_PRUNE_SKIPPED_HIDDEN_DIRS_CASEFOLDED = frozenset(
    name.casefold() for name in _PRUNE_SKIPPED_HIDDEN_DIRS
)


def find_corpus_sources(corpus_dir: str | Path) -> tuple[List[str], List[str]]:
    """Split the default visible ``--corpus`` discovery into Markdown and other inputs.

    The CLI and :meth:`StandardCorpusIngestor.ingest_directory` share this
    discovery rule.  It deliberately retains the historical visible-only
    snapshot: hidden files/directories are not part of the default ``--corpus``
    selection.  A destructive ``--prune-missing`` call must separately check
    :func:`find_ignored_hidden_supported_inputs` and refuse when they exist.
    ``corpus_dir`` is always a literal directory (its name is escaped before
    only the recursive discovery suffix is appended); caller-supplied
    ``--glob`` patterns retain their wildcard semantics in
    :func:`find_source_files`.

    Returns:
        tuple[List[str], List[str]]: Sorted Markdown paths and sorted supported
        non-Markdown paths (currently PDFs) that are outside that Markdown
        snapshot.
    """
    # ``CORPUS_DIR`` is a literal directory even when its name contains glob
    # metacharacters (for example ``corpus[ab]`` on Windows).  Escape only the
    # root before adding the recursive discovery wildcard; an explicit
    # ``--glob`` argument keeps its caller-supplied wildcard semantics through
    # :func:`find_source_files`.
    root = Path(corpus_dir)
    pattern = os.path.join(glob.escape(str(root)), "**", "*")
    discovered = find_source_files(pattern)
    markdown = [
        path
        for path in discovered
        if Path(path).suffix.lower() in SUPPORTED_SUFFIXES
    ]
    markdown_set = set(markdown)
    unscanned = [path for path in discovered if path not in markdown_set]
    return markdown, unscanned


def find_ignored_hidden_supported_inputs(
    corpus_dir: str | Path,
) -> List[str]:
    """Find supported inputs omitted by the default visible-only corpus walk.

    A supported entry is reported when either its basename starts with ``.``
    or any descendant path is inside a dot-prefixed directory.  It is reported
    before checking whether its target is an ordinary file, covering dangling
    links, links to files/directories, FIFOs, sockets and same-name special
    directories.  Ordinary hidden directories are still traversed; symlinked
    directories are reported and never followed.  Known unrelated hidden trees
    in ``_PRUNE_SKIPPED_HIDDEN_DIRS`` (case-insensitively) are not descended
    into; the directory itself is reported instead so a prune refuses rather
    than assumes that an uninspected tree has no supported inputs.

    The returned paths are sorted for deterministic diagnostics.  Unreadable
    directories are likewise reported (fail-closed for a delete operation).
    """
    base = Path(corpus_dir)
    if not base.is_dir():
        return []
    supported = set(SUPPORTED_SUFFIXES + (".pdf",))
    found: set[str] = set()

    def visit(directory: Path, *, hidden_ancestor: bool) -> None:
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError:
            found.add(str(directory))
            return
        for entry in entries:
            name = entry.name
            path = Path(entry.path)
            is_hidden = hidden_ancestor or name.startswith(".")
            supported_suffix = Path(name).suffix.lower() in supported
            # Under a hidden ancestor a supported basename is already an input
            # that the visible-only snapshot cannot claim to have scanned.
            # Report it before asking what its target is: dangling links,
            # links to files/directories, FIFOs and other special entries must
            # not become invisible to the destructive-prune preflight.
            if is_hidden and supported_suffix:
                found.add(str(path))
            try:
                is_directory = entry.is_dir(follow_symlinks=False)
            except OSError:
                found.add(str(path))
                continue
            if is_directory:
                if name.casefold() in _PRUNE_SKIPPED_HIDDEN_DIRS_CASEFOLDED:
                    found.add(str(path))
                    continue
                # Ordinary hidden directories are still traversed.  A
                # supported-suffix entry has already been reported above, so
                # it remains refused even if this directory is empty.
                visit(path, hidden_ancestor=is_hidden)
                continue
            if entry.is_symlink():
                try:
                    if entry.is_dir(follow_symlinks=True):
                        # Do not follow directory symlinks (loop risk); report
                        # the tree as uninspected so prune fails closed.
                        found.add(str(path))
                        continue
                except OSError:
                    found.add(str(path))
                    continue

    visit(base, hidden_ancestor=False)
    return sorted(found)
