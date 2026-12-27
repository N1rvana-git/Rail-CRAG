"""Structured lookup over the Revision-2 semantic tables (T3.4).

The function is deliberately pure with respect to retrieval/generation: it
reads the persisted table JSON files and filters their cells.  It does not
touch ChromaDB, embeddings, network services or the LLM.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Optional

from .standard_ids import normalize as normalize_standard

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLES_DIR = PROJECT_ROOT / "data" / "tables"
DEFAULT_REGISTRY = PROJECT_ROOT / "data" / "table_registry.json"


def _fold(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    return "".join(text.split())


def _normalize_table_query(table_no: str) -> tuple[str, bool]:
    value = _fold(table_no).replace("（", "(").replace("）", ")")
    continuation = "续" in value or "continued" in value
    value = value.replace("表", "").replace("(续)", "").replace("续", "")
    value = value.strip("() ")
    if value.endswith(".json"):
        value = value[:-5]
    return value, continuation


def _registry_entries(registry_path: Path) -> list[dict[str, Any]]:
    if not registry_path.exists():
        return []
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = payload.get("tables") if isinstance(payload, dict) else payload
    return list(entries or [])


def _table_path(entry: dict[str, Any]) -> Path:
    raw = str(entry.get("file") or "")
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_table_file(entry: dict[str, Any]) -> dict[str, Any]:
    """Read one table JSON file."""
    payload = json.loads(_table_path(entry).read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def load_tables(
    standard_no: Optional[str] = None,
    table_no: Optional[str] = None,
    *,
    include_continuations: bool = True,
) -> list[dict[str, Any]]:
    """Return complete table JSON payloads matching the query."""
    wanted_standard = normalize_standard(str(standard_no)) if standard_no else None
    base_query, query_is_continuation = _normalize_table_query(table_no) if table_no else ("", False)
    payloads: list[dict[str, Any]] = []
    for entry in _registry_entries(DEFAULT_REGISTRY):
        if wanted_standard:
            actual = normalize_standard(str(entry.get("standard_no") or ""))
            if actual != wanted_standard:
                continue
        if table_no:
            canonical = _normalize_table_query(str(entry.get("table_no") or ""))[0]
            if canonical != base_query:
                continue
            if query_is_continuation and "续" not in str(entry.get("table_no") or ""):
                continue
            if not query_is_continuation and not include_continuations:
                if "续" in str(entry.get("table_no") or ""):
                    continue
        try:
            payloads.append(load_table_file(entry))
        except (OSError, ValueError):
            continue
    return payloads


def lookup(
    standard_no: str,
    table_no: str,
    row: Optional[str] = None,
    col: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Look up table cells by standard, table number and optional row/column.

    ``table_no="表1"`` searches both ``表1`` and ``表1(续)``; passing
    ``表1(续)`` limits the search to the continuation.  ``row``/``col`` are
    normalised and matched as substrings, so a coarse condition such as
    ``"75 kg/m"`` selects the corresponding track-type column.

    Args:
        standard_no: Standard identifier in any supported spelling.
        table_no: Table number such as ``表1`` or ``表1(续)``.
        row: Optional row label/condition.
        col: Optional column label/condition.

    Returns:
        list[dict[str, Any]]: Matching cells in document order.  Empty when
        the standard/table or the requested row/column does not exist.
    """
    wanted_standard = normalize_standard(str(standard_no))
    if not wanted_standard:
        return []
    base_query, query_is_continuation = _normalize_table_query(str(table_no))
    if not base_query:
        return []
    row_query = _fold(row) if row else None
    col_query = _fold(col) if col else None
    results: list[dict[str, Any]] = []
    for entry in _registry_entries(DEFAULT_REGISTRY):
        actual = normalize_standard(str(entry.get("standard_no") or ""))
        if actual != wanted_standard:
            continue
        table_label = str(entry.get("table_no") or "")
        canonical, is_continuation = _normalize_table_query(table_label)
        if canonical != base_query:
            continue
        if query_is_continuation and not is_continuation:
            continue
        try:
            table = load_table_file(entry)
        except (OSError, ValueError):
            continue
        for cell in table.get("cells") or []:
            row_text = _fold(
                " ".join(
                    str(cell.get(key) or "")
                    for key in ("row", "row_group")
                )
            )
            col_text = _fold(
                " ".join(
                    str(cell.get(key) or "")
                    for key in ("col", "col_condition")
                )
            )
            if row_query and row_query not in row_text:
                continue
            if col_query and col_query not in col_text:
                continue
            payload = dict(cell)
            payload["standard_no"] = table.get("standard_no") or standard_no
            payload["table_no"] = table.get("table_no") or table_label
            payload["page"] = table.get("page")
            results.append(payload)
    return results


def table_to_text(table: dict[str, Any]) -> str:
    """Turn a semantic table into the text stored in its table chunk.

    Every line is ``row | column | raw``.  Together with the table JSON this
    makes the text losslessly recoverable from ``cells``.
    """
    lines = [str(table.get("caption") or table.get("title") or "")]
    column_labels = [str(item.get("label") or "") for item in table.get("column_dimensions") or []]
    if column_labels:
        lines.append("列： " + " | ".join(column_labels))
    for cell in table.get("cells") or []:
        raw = str(cell.get("raw") or "").strip()
        if not raw:
            raw = f"{cell.get('value') or ''} {cell.get('unit') or ''}".strip()
        lines.append(
            f"{cell.get('row') or ''} | {cell.get('col') or ''} | {raw}"
        )
    for footnote in table.get("footnotes") or []:
        text = str(footnote.get("text") or "").strip()
        if text:
            lines.append("注： " + text)
    return "\n".join(line for line in lines if line).strip()


__all__ = ["lookup", "load_tables", "load_table_file", "table_to_text"]
