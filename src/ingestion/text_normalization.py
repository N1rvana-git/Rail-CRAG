"""Global text normalization rules applied at ingestion time.

These rules are deliberately separate from the verified OCR corrections:
``data/ocr_corrections.json`` fixes misread characters on a specific PDF page,
while this layer normalizes typography that is present in the source on
purpose (for example the GB/T 1.1 thousands space in ``1 435 mm``).  The
original text is retained on affected chunks as ``content_original``.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NORMALIZATIONS_PATH = PROJECT_ROOT / "data" / "text_normalization.json"
_SUPERSCRIPT_DIGITS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def validate_normalization(entry: Dict[str, Any]) -> List[str]:
    """Return a list of problems with one normalization rule."""
    problems: List[str] = []
    pattern = str(entry.get("pattern") or "")
    if not pattern:
        problems.append("missing or empty field 'pattern'")
    else:
        try:
            re.compile(pattern)
        except re.error as exc:
            problems.append(f"invalid regex pattern: {exc}")
    if "replacement" not in entry:
        problems.append("missing field 'replacement'")
    for protected in entry.get("protect_patterns") or []:
        try:
            re.compile(str(protected))
        except re.error as exc:
            problems.append(f"invalid protect pattern: {exc}")
    superscript_group = entry.get("superscript_group")
    if superscript_group is not None and (
        not isinstance(superscript_group, int) or superscript_group < 0
    ):
        problems.append("superscript_group must be a non-negative integer")
    return problems


@lru_cache(maxsize=4)
def load_normalizations(path: Optional[str] = None) -> Tuple[Dict[str, Any], ...]:
    """Load and validate normalization rules, returning an immutable tuple."""
    source = Path(path) if path else DEFAULT_NORMALIZATIONS_PATH
    if not source.exists():
        return ()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        entries: Iterable[Dict[str, Any]] = (
            payload.get("rules") or payload.get("normalizations") or []
        )
    elif isinstance(payload, list):
        entries = payload
    else:
        raise ValueError(
            f"{source} must contain a JSON array or an object with 'rules'"
        )
    validated: List[Dict[str, Any]] = []
    for index, raw in enumerate(entries):
        if not isinstance(raw, dict):
            raise ValueError(f"normalization #{index} is not an object")
        entry = dict(raw)
        entry.setdefault("id", f"NORM-{index + 1:03d}")
        problems = validate_normalization(entry)
        if problems:
            raise ValueError(
                f"invalid normalization {entry.get('id')}: " + "; ".join(problems)
            )
        validated.append(entry)
    return tuple(validated)


@lru_cache(maxsize=4)
def load_guarded_global_rules(
    path: Optional[str] = None,
) -> Tuple[Dict[str, Any], ...]:
    """Load context-guarded OCR rules that apply to every A/B-tier file."""
    source = Path(path) if path else DEFAULT_NORMALIZATIONS_PATH
    if not source.exists():
        return ()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        entries: Iterable[Dict[str, Any]] = payload.get("guarded_global_rules") or []
    elif isinstance(payload, list):
        entries = payload
    else:
        raise ValueError(
            f"{source} must contain a JSON array or an object with 'guarded_global_rules'"
        )
    validated: List[Dict[str, Any]] = []
    for index, raw in enumerate(entries):
        if not isinstance(raw, dict):
            raise ValueError(f"guarded global rule #{index} is not an object")
        entry = dict(raw)
        entry.setdefault("id", f"GUARD-{index + 1:03d}")
        problems = validate_normalization(entry)
        if problems:
            raise ValueError(
                f"invalid guarded global rule {entry.get('id')}: "
                + "; ".join(problems)
            )
        validated.append(entry)
    return tuple(validated)


def _protect(text: str, patterns: Sequence[str]) -> tuple[str, List[tuple[str, str]]]:
    """Temporarily mask spans that must not be changed by normalization."""
    protected: List[tuple[str, str]] = []
    value = text
    for pattern in patterns:
        compiled = re.compile(str(pattern))

        def mask(match: re.Match[str]) -> str:
            token = f"\ue000NORM{len(protected)}\ue001"
            protected.append((token, match.group(0)))
            return token

        value = compiled.sub(mask, value)
    return value, protected


def apply_normalizations(
    text: str,
    rules: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, List[str]]:
    """Apply every global rule and return ``(normalized_text, applied_rule_ids)``."""
    active = tuple(rules) if rules is not None else load_normalizations()
    return _apply_rules(text, active)


def apply_guarded_global_rules(
    text: str,
    rules: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, List[str]]:
    """Apply the A/B-tier OCR guard rules and return applied rule ids."""
    active = tuple(rules) if rules is not None else load_guarded_global_rules()
    return _apply_rules(text, active)


def _replacement(entry: Dict[str, Any]):
    superscript_group = entry.get("superscript_group")
    prefix = str(entry.get("replacement") or "")
    if superscript_group is None:
        return prefix
    group = int(superscript_group)

    def replace(match: re.Match[str]) -> str:
        return prefix + match.group(group).translate(_SUPERSCRIPT_DIGITS)

    return replace


def _apply_rules(
    text: str,
    active: Sequence[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    value = str(text or "")
    applied: List[str] = []
    for entry in active:
        pattern = str(entry.get("pattern") or "")
        if not pattern:
            continue
        working, protected = _protect(
            value, [str(item) for item in (entry.get("protect_patterns") or [])]
        )
        updated, count = re.subn(pattern, _replacement(entry), working)
        if not count:
            continue
        for token, original in protected:
            updated = updated.replace(token, original)
        value = updated
        applied.append(str(entry.get("id") or ""))
    return value, [item for item in applied if item]


__all__ = [
    "DEFAULT_NORMALIZATIONS_PATH",
    "apply_normalizations",
    "apply_guarded_global_rules",
    "load_guarded_global_rules",
    "load_normalizations",
    "validate_normalization",
]
