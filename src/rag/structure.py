"""Structural parsing for official railway-standard Markdown.

The OCR transcriptions keep the page anchors and the clause text verbatim,
but their line layout is not a tree.  This module adds a deterministic,
dependency-free structural view on top of the same text:

* chapter (``X``) -> clause (``X.Y``) -> sub-clause (``X.Y.Z``) ->
  item (``X.Y.Z.W``);
* appendices, table captions and figure captions as separate nodes attached
  to their owning clause;
* page spans, parent links, text spans and a short parent context.

Nothing in this module edits or rewrites the source Markdown.  Titles and
first sentences are exact substrings of the source (up to cosmetic removal of
line-wrap whitespace).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

PAGE_ANCHOR_RE = re.compile(r"<!-- page:(\d+) -->")
PAGE_HEADING_RE = re.compile(r"^#{1,6}\s*第\s*\d+\s*页\s*$")
CLAUSE_RE = re.compile(r"^(?P<num>\d+(?:\s*\.\s*\d+){1,3})(?![\d.])\s*(?P<rest>.*)$")
CHAPTER_RE = re.compile(r"^(?P<num>[1-9]\d?)(?P<rest>[\s　]+[\u4e00-\u9fff].*|[\u4e00-\u9fff].*)$")
APPENDIX_RE = re.compile(r"^附录\s*(?P<letter>[A-Z])(?=$|[\s（(])")
TABLE_RE = re.compile(
    r"^表\s*(?P<num>[A-Z]?(?:\d+)?(?:\.\d+)*)(?P<rest>.*)$"
)
FIGURE_RE = re.compile(r"^图\s*(?P<num>[A-Z]?\d+(?:\.\d+)*)(?P<rest>.*)$")
CHAPTER_CANDIDATE_RE = re.compile(r"^(?P<num>[1-9]\d?)(?P<rest>.*)$")
INDEX_MARKER = "条款编号索引（据 OCR 文本提取）"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# OCR lost the chapter numbers in GB/T 16904.1-2006.  These titles are unique
# to that standard and the semantic order is fixed by the standard itself.
TITLE_ONLY_CHAPTERS = {
    "GB/T 16904.1-2006": {
        "范围": "1",
        "规范性引用文件": "2",
        "机车车辆限界检查条件": "3",
        "限界检查记录": "5",
    }
}
GENERIC_CHAPTER_TITLES = {"范围", "规范性引用文件", "术语和定义"}

# Official chapter skeletons.  These are structural facts from the standard
# table of contents / body, not free-form guesses.  They prevent table rows
# and formula variables (e.g. "2 第一个点的长弦矢距") from becoming chapters.
EXPECTED_CHAPTERS: dict[str, list[tuple[str, str]]] = {
    "GB 146.1-2020": [
        ("1", "范围"),
        ("2", "规范性引用文件"),
        ("3", "术语和定义"),
        ("4", "总则"),
        ("5", "机车车辆垂直轮廓尺寸"),
        ("6", "机车车辆最大容许宽度"),
        ("7", "铁路机车车辆限界图"),
    ],
    "GB 146.2-2020": [
        ("1", "范围"),
        ("2", "术语和定义"),
        ("3", "总则"),
        ("4", "客货共线铁路建筑限界"),
        ("5", "客货共线铁路建筑限界"),
        ("6", "客运专线铁路建筑限界"),
    ],
    "GB/T 5599-2019": [
        ("1", "范围"),
        ("2", "规范性引用文件"),
        ("3", "术语和定义"),
        ("4", "符号"),
        ("5", "机车车辆坐标系"),
        ("6", "总则"),
        ("7", "试验条件"),
        ("8", "测量参数"),
        ("9", "评定指标"),
        ("10", "评定和数据处理方法"),
        ("11", "试验报告"),
    ],
    "GB/T 2585-2021": [
        ("1", "范围"),
        ("2", "规范性引用文件"),
        ("3", "术语和定义"),
        ("4", "订货内容"),
        ("5", "分类"),
        ("6", "尺寸、外形、重量及允许偏差"),
        ("7", "技术要求"),
        ("8", "试验方法"),
        ("9", "检验规则"),
        ("10", "标志及质量证明书"),
    ],
    "GB/T 16904.1-2006": [
        ("1", "范围"),
        ("2", "规范性引用文件"),
        ("3", "机车车辆限界检查条件"),
        ("4", "限界检查的操作"),
        ("5", "限界检查记录"),
    ],
    "GB/T 16904.2-2025": [
        ("1", "范围"),
        ("2", "规范性引用文件"),
        ("3", "术语和定义"),
        ("4", "分类"),
        ("5", "技术要求"),
        ("6", "试验方法"),
        ("7", "检验规则"),
        ("8", "标志和包装"),
    ],
    "GB/T 37330-2019": [
        ("1", "范围"),
        ("2", "规范性引用文件"),
        ("3", "术语和定义"),
        ("4", "技术要求"),
        ("5", "检验方法"),
        ("6", "检验规则"),
        ("7", "标志及储运"),
    ],
    "GB/T 37439-2019": [
        ("1", "范围"),
        ("2", "规范性引用文件"),
        ("3", "技术要求"),
        ("4", "检验方法"),
        ("5", "检验规则"),
        ("6", "标志与制造技术证明书"),
        ("7", "储存及运输"),
    ],
}


def _line_offsets(markdown: str) -> list[tuple[int, int, int, str]]:
    """Return ``(line_no, start, end, line)`` for every source line."""
    result: list[tuple[int, int, int, str]] = []
    offset = 0
    for line_no, raw in enumerate(markdown.splitlines(keepends=True), start=1):
        result.append((line_no, offset, offset + len(raw), raw.rstrip("\r\n")))
        offset += len(raw)
    if offset < len(markdown):  # last line without trailing newline
        result.append((len(result) + 1, offset, len(markdown), markdown[offset:]))
    return result


def _pages(markdown: str) -> list[tuple[int, int, int]]:
    """Return ``(page_number, start_offset, end_offset)`` for each anchor."""
    matches = list(PAGE_ANCHOR_RE.finditer(markdown))
    pages: list[tuple[int, int, int]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        pages.append((int(match.group(1)), match.start(), end))
    if not pages:
        pages.append((1, 0, len(markdown)))
    return pages


def page_at(offset: int, pages: Sequence[tuple[int, int, int]]) -> int:
    """Return the physical page number containing a character offset."""
    chosen = pages[0][0]
    for page, start, end in pages:
        if start <= offset < end:
            return page
        if offset >= end:
            chosen = page
    return chosen


def _compact_heading(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _title_key(text: str) -> str:
    """Fold a title to Chinese/Latin/digit characters for matching."""
    value = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", value)


def _chapter_pass(
    offsets: list[tuple[int, int, int, str]],
    *,
    standard_no: str,
    body_start: int,
    stop_offset: int,
) -> dict[int, tuple[str, str, str]]:
    """Find the accepted chapter heading offsets in order.

    Returns:
        Mapping ``line_start_offset -> (chapter_no, expected_title, line_rest)``.
    """
    expected = EXPECTED_CHAPTERS.get(standard_no)
    if not expected:
        return {}
    title_only = TITLE_ONLY_CHAPTERS.get(standard_no, {})
    accepted: dict[int, tuple[str, str, str]] = {}
    next_index = 0
    for _line_no, start, _end, line in offsets:
        if start < body_start or start >= stop_offset:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("|"):
            continue
        if CLAUSE_RE.match(stripped) or APPENDIX_RE.match(stripped):
            continue
        if stripped.startswith("表") or stripped.startswith("图"):
            continue
        if next_index >= len(expected):
            break
        number = title_only.get(stripped)
        rest = stripped
        if number is None:
            match = CHAPTER_CANDIDATE_RE.match(stripped)
            if not match:
                continue
            number = match.group("num")
            rest = match.group("rest").strip()
        expected_number, expected_title = expected[next_index]
        if number != expected_number:
            continue
        if _title_key(expected_title) not in _title_key(rest):
            # A title-only heading has nothing else to compare against.
            if not (title_only and stripped == expected_title):
                continue
        accepted[start] = (expected_number, expected_title, rest)
        next_index += 1
    return accepted


def _sentence(text: str, limit: int = 120) -> str:
    """Extract the first sentence, preserving source characters."""
    compact = re.sub(r"\s*\n\s*", "", text or "").strip()
    if not compact:
        return ""
    match = re.search(r"[。；;：:]", compact)
    if match:
        compact = compact[: match.end()]
    return compact[:limit]


def _title(text: str, limit: int = 80) -> str:
    first = _sentence(text, limit=limit)
    return first.rstrip("。；;：:")


def _table_node_no(rest: str) -> tuple[str, str]:
    return "表", rest


def _is_table_caption(rest: str) -> bool:
    """Reject table cross-references that happen to start with ``表N``."""
    value = rest.strip()
    if not value:
        return True
    if value.startswith(("的", "规定", "要求", "中", "内", "所", "见")):
        return False
    if value.endswith("。"):
        return False
    if any(token in value for token in ("选取", "应符合", "见表", "规定", "要求")):
        return False
    return True


def classify_heading(
    line: str,
    standard_no: str = "",
) -> Optional[tuple[str, str, str]]:
    """Classify one line as a structural heading.

    Returns:
        ``(kind, clause_no, rest)`` or ``None``.  ``kind`` is one of
        ``chapter``, ``clause``, ``appendix``, ``table``, ``figure``.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("|"):
        return None
    if PAGE_ANCHOR_RE.match(stripped) or PAGE_HEADING_RE.match(stripped):
        return None
    if stripped.startswith("#"):
        return None
    if INDEX_MARKER in stripped:
        return None

    appendix = APPENDIX_RE.match(stripped)
    if appendix:
        rest = stripped[appendix.end() :].strip()
        return "appendix", f"附录{appendix.group('letter')}", rest

    clause = CLAUSE_RE.match(stripped)
    if clause:
        number = re.sub(r"\s*\.\s*", ".", clause.group("num"))
        rest = clause.group("rest").strip()
        if not rest or CJK_RE.match(rest[0]) or rest[0] in "（(“\"":
            return "clause", number, rest

    chapter = CHAPTER_RE.match(stripped)
    if chapter:
        rest = chapter.group("rest").strip()
        if len(rest) <= 80 and "。" not in rest:
            return "chapter", chapter.group("num"), rest

    title_chapters = TITLE_ONLY_CHAPTERS.get(standard_no, {})
    if stripped in title_chapters:
        return "chapter", title_chapters[stripped], stripped
    if stripped in GENERIC_CHAPTER_TITLES and standard_no in TITLE_ONLY_CHAPTERS:
        return "chapter", title_chapters.get(stripped, ""), stripped

    table = TABLE_RE.match(stripped)
    if table:
        number = re.sub(r"\s*", "", table.group("num"))
        rest = table.group("rest").strip()
        if number and _is_table_caption(rest):
            continuation = "续" in rest[:4] or "continued" in rest.lower()
            node_no = f"表{number}" + ("(续)" if continuation else "")
            return "table", node_no, rest

    figure = FIGURE_RE.match(stripped)
    if figure:
        number = re.sub(r"\s*", "", figure.group("num"))
        rest = figure.group("rest").strip()
        if number and rest and "所示" not in rest and "见图" not in rest:
            return "figure", f"图{number}", rest

    return None


def find_body_start(markdown: str, standard_no: str = "") -> int:
    """Return the offset of the first body chapter (usually ``1 范围``)."""
    pages = _pages(markdown)
    for page, start, end in pages:
        page_text = markdown[start:end]
        if "目次" in page_text or "目 次" in page_text:
            continue
        for _line_no, line_start, _line_end, line in _line_offsets(page_text):
            heading = classify_heading(line, standard_no=standard_no)
            if (
                heading
                and heading[0] == "chapter"
                and heading[2].strip() == "范围"
            ):
                return start + line_start
    return 0


def parse_clause_tree(
    markdown: str,
    *,
    standard_no: str = "",
    source_file: str = "",
) -> dict[str, Any]:
    """Parse the structural tree from one official Markdown file.

    Returns:
        dict with ``standard_no``, ``source_file``, ``nodes`` (flat, document
        order) and ``by_clause`` (quick lookup).
    """
    pages = _pages(markdown)
    body_start = find_body_start(markdown, standard_no)
    offsets = _line_offsets(markdown)
    stop_offset = len(markdown)
    for _line_no, start, _end, line in offsets:
        if INDEX_MARKER in line and start >= body_start:
            stop_offset = start
            break

    headings: list[dict[str, Any]] = []
    chapter_headings = _chapter_pass(
        offsets,
        standard_no=standard_no,
        body_start=body_start,
        stop_offset=stop_offset,
    )
    use_chapter_pass = bool(chapter_headings)
    seen_chapters: set[str] = set()
    appendix_seen = False
    for line_no, start, end, line in offsets:
        if start < body_start or start >= stop_offset:
            continue
        page = page_at(start, pages)
        accepted_chapter = chapter_headings.get(start)
        if accepted_chapter is not None:
            chapter_no, expected_title, rest = accepted_chapter
            seen_chapters.add(chapter_no)
            headings.append(
                {
                    "node_type": "chapter",
                    "clause_no": chapter_no,
                    "heading_rest": rest,
                    "fixed_title": expected_title,
                    "line_no": line_no,
                    "line_end": end,
                    "offset": start,
                    "page": page,
                }
            )
            continue
        classified = classify_heading(line, standard_no=standard_no)
        if not classified:
            continue
        kind, clause_no, rest = classified
        if kind == "chapter":
            if use_chapter_pass:
                # An unaccepted chapter candidate is a table row / formula line.
                continue
            seen_chapters.add(clause_no)
            headings.append(
                {
                    "node_type": "chapter",
                    "clause_no": clause_no,
                    "heading_rest": rest,
                    "line_no": line_no,
                    "line_end": end,
                    "offset": start,
                    "page": page,
                }
            )
            continue
        if kind == "appendix":
            appendix_seen = True
        if kind == "clause" and appendix_seen:
            # Appendix clauses are labelled A.1/B.2..., not numeric; numeric
            # lines there are dimension values in drawings or tables.
            continue
        if (
            kind == "clause"
            and use_chapter_pass
            and clause_no.split(".")[0] not in seen_chapters
        ):
            continue
        headings.append(
            {
                "node_type": kind,
                "clause_no": clause_no,
                "heading_rest": rest,
                "line_no": line_no,
                "line_end": end,
                "offset": start,
                "page": page,
            }
        )

    nodes: list[dict[str, Any]] = []
    stack: list[dict[str, Any]] = []
    by_clause: dict[str, dict[str, Any]] = {}

    for heading in headings:
        kind = heading["node_type"]
        clause_no = heading["clause_no"]
        node: dict[str, Any] = {
            "clause_no": clause_no,
            "node_type": kind,
            "title": heading["heading_rest"],
            "page_start": heading["page"],
            "page_end": heading["page"],
            "parent": None,
            "children": [],
            "depth": 0,
            "depth_uncertain": False,
            "text_span": [heading["offset"], heading["line_end"]],
            "own_text_span": [heading["offset"], heading["line_end"]],
            "first_sentence": "",
            "line_start": heading["line_no"],
            "fixed_title": heading.get("fixed_title"),
        }
        if kind == "chapter":
            stack = []
            node["depth"] = 1
            node["parent"] = None
            stack.append(node)
        elif kind == "appendix":
            stack = []
            node["depth"] = 1
            node["parent"] = None
            stack.append(node)
        elif kind == "clause":
            components = clause_no.split(".")
            node["depth"] = len(components)
            # Pop any headings that are not proper ancestors.
            while stack and not (
                stack[-1]["node_type"] in {"chapter", "appendix", "clause"}
                and (
                    stack[-1]["clause_no"] == components[0]
                    if len(components) > 1
                    else False
                )
                or (
                    stack[-1]["node_type"] == "clause"
                    and clause_no.startswith(stack[-1]["clause_no"] + ".")
                )
            ):
                stack.pop()
            immediate = ".".join(components[:-1])
            parent = next(
                (item for item in reversed(stack) if item["clause_no"] == immediate),
                None,
            )
            if parent is None:
                # Fall back to the nearest proper prefix and flag the gap.
                parent = next(
                    (
                        item
                        for item in reversed(stack)
                        if item["node_type"] == "clause"
                        and clause_no.startswith(item["clause_no"] + ".")
                    ),
                    stack[0] if stack and len(components) > 1 else None,
                )
                if parent is not None and parent["clause_no"] != immediate:
                    node["depth_uncertain"] = True
                elif len(components) > 2:
                    node["depth_uncertain"] = True
            if parent is not None:
                node["parent"] = parent["clause_no"]
                parent["children"].append(clause_no)
            stack.append(node)
        else:  # table / figure
            # Captions belong to the innermost open clause/chapter/appendix.
            parent = None
            for item in reversed(stack):
                if item["node_type"] in {"chapter", "appendix", "clause"}:
                    parent = item
                    break
            if parent is not None:
                node["parent"] = parent["clause_no"]
                parent["children"].append(clause_no)
            node["depth"] = (parent["depth"] + 1) if parent else 1
        nodes.append(node)
        by_clause.setdefault(clause_no, node)

    # Compute own text, subtitle and spans.  A node's own text stops at the
    # first following heading (child or sibling), while its subtree span runs
    # until the last descendant.
    for index, node in enumerate(nodes):
        next_start = nodes[index + 1]["text_span"][0] if index + 1 < len(nodes) else stop_offset
        node["own_text_span"] = [node["text_span"][0], next_start]
        body_start_offset = offsets[node["line_start"] - 1][1] if node["line_start"] - 1 < len(offsets) else node["text_span"][0]
        heading_line_end = offsets[node["line_start"] - 1][2] if node["line_start"] - 1 < len(offsets) else body_start_offset
        own = markdown[body_start_offset:next_start]
        # Remove the leading clause/chapter number from the own text only for
        # display fields; first_sentence itself stays a verbatim substring.
        rest = node["title"]
        own_body = rest + markdown[heading_line_end:next_start]
        node["first_sentence"] = _sentence(own_body, limit=120)
        fixed_title = node.get("fixed_title")
        node["title"] = fixed_title or _title(own_body, limit=80)
        if fixed_title is None:
            node.pop("fixed_title", None)
        node["text_span"] = [node["text_span"][0], next_start]

    # Page spans: last page touched by the subtree.
    for node in reversed(nodes):
        # Extend the span to the end of descendants.
        children = node["children"]
        if children:
            ends = [
                child["text_span"][1]
                for child in nodes
                if child["clause_no"] in set(children)
            ]
            if ends:
                node["text_span"][1] = max(ends)
        node["page_end"] = page_at(max(node["text_span"][0], node["text_span"][1] - 1), pages)

    # Parent titles are useful for chunk metadata / parent_context.
    for node in nodes:
        parent_no = node.get("parent")
        parent = by_clause.get(parent_no) if parent_no else None
        node["parent_title"] = parent["title"] if parent else ""
        node["parent_first_sentence"] = parent["first_sentence"] if parent else ""

    return {
        "standard_no": standard_no,
        "source_file": source_file,
        "body_start_offset": body_start,
        "nodes": nodes,
        "by_clause": by_clause,
    }


def clause_components(clause_no: str) -> list[str]:
    """Split ``10.1.1.3`` into ``["10", "10.1", "10.1.1", "10.1.1.3"]``."""
    parts = str(clause_no or "").split(".")
    return [".".join(parts[: index + 1]) for index in range(len(parts))]


def node_for_path(
    tree: dict[str, Any],
    clause_path: Sequence[str],
) -> Optional[dict[str, Any]]:
    """Return the deepest node matching a clause path."""
    by_clause = tree.get("by_clause") or {}
    for part in reversed(list(clause_path)):
        node = by_clause.get(part)
        if node is not None:
            return node
    return None


def parent_context_for_path(tree: dict[str, Any], clause_path: Sequence[str]) -> str:
    """Build the Revision-2 parent context for a clause path."""
    node = node_for_path(tree, clause_path)
    if node is None:
        return ""
    parent = (tree.get("by_clause") or {}).get(node.get("parent") or "")
    if parent is None:
        return ""
    return _join_parent_context(
        str(parent.get("title") or ""),
        str(parent.get("first_sentence") or ""),
    )


def _join_parent_context(title: str, sentence: str) -> str:
    title = title.strip()
    sentence = sentence.strip()
    if sentence and title and not sentence.startswith(title) and title not in sentence:
        return f"{title}｜{sentence}"
    return sentence or title


def parent_context_from_metadata(metadata: dict[str, Any]) -> str:
    """Build parent context from flat chunk metadata."""
    return _join_parent_context(
        str(metadata.get("parent_title") or ""),
        str(metadata.get("parent_first_sentence") or ""),
    )


def decode_clause_path(value: Any) -> list[str]:
    """Decode the JSON-serialised clause path stored in Chroma metadata."""
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    text = str(value or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except ValueError:
        return [part for part in text.split(",") if part]
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return []


def write_clause_tree(tree: dict[str, Any], path: str | Path) -> None:
    """Write a tree as pretty UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(tree, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


__all__ = [
    "classify_heading",
    "clause_components",
    "decode_clause_path",
    "find_body_start",
    "node_for_path",
    "page_at",
    "parent_context_for_path",
    "parent_context_from_metadata",
    "parse_clause_tree",
    "write_clause_tree",
]
