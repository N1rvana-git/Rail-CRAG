"""Build T1 corpus_manifest.json and T2 standards_meta.json from verified sources.

Inputs are read-only:
  * Agent-Pingbot/railway-standards/manifest.json
  * Agent-Pingbot/railway-standards/markdown/**.md
  * Rail-CRAG/data/railway_standard_guide.md and data/sample_standard.md

The script never writes into the official corpus tree.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
OFFICIAL = Path(r"D:\Projects-practice\Agent-Pingbot\railway-standards")
MANIFEST_PATH = OFFICIAL / "manifest.json"
CORPUS_VERSION = "2026.12.16-1"
PAGE_RE = re.compile(r"<!-- page:(\d+) -->")
CLAUSE_RE = re.compile(r"^\s*\|?\s*(\d+(?:\.\d+){1,2})(?=[^\d.]|$)")
CHAPTER_RE = re.compile(r"^\s*([1-9]\d?)[\s　]+([\u4e00-\u9fff].*)$")
TABLE_SEP_RE = re.compile(r"(?m)^\s*\|?\s*:?-{3,}")
APPENDIX_INDEX = "## 附录：条款编号索引"

OPENSTD_HISTORY = {
    "GB/T 12817-2021": {
        "title": "铁路客车通用技术条件",
        "status": "现行",
        "implement_date": "2021-10-01",
        "replaces": "GB/T 12817-2004",
        "issuer": "国家市场监督管理总局、中国国家标准化管理委员会",
        "competent_authority": "国家铁路局",
        "source_url": "https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=8471F7EA9CA8DD14CC9BB8A3E76E0477",
        "notes": "旧语料误记为 GB/T 12817《铁道工程基本术语标准》；官方为 GB/T 12817-2021《铁路客车通用技术条件》（铁路工程术语标准为 GB/T 50262-2024）。",
    },
    "GB/T 32357-2015": {
        "title": "废弃电器电子产品回收处理污染控制导则",
        "status": "现行",
        "implement_date": "2016-07-01",
        "replaces": None,
        "issuer": "中华人民共和国国家质量监督检验检疫总局、中国国家标准化管理委员会",
        "competent_authority": "国家标准委",
        "source_url": "https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=A0539419213BB10DA859B35A89EEDB5A",
        "notes": "旧语料误记为《轨道交通 机车车辆 阻燃材料》；官方为《废弃电器电子产品回收处理污染控制导则》，与车辆阻燃无关。",
    },
    "GB/T 32593-2016": {
        "title": "轨道交通 地面装置 变电所用电力电子变流器",
        "status": "现行",
        "implement_date": "2016-11-01",
        "replaces": None,
        "issuer": None,
        "competent_authority": "国家铁路局",
        "source_url": "https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=FCDC28482A1EBD36290782E4F2EE9A47",
        "notes": "旧语料误记为《高速铁路 客运服务》；官方为采标标准《轨道交通 地面装置 变电所用电力电子变流器》。",
    },
    "GB/T 3317-2006": {
        "title": "电力机车通用技术条件",
        "status": "废止",
        "implement_date": "2007-05-01",
        "replaces": "GB/T 3317-1982",
        "issuer": None,
        "competent_authority": "国家铁路局",
        "source_url": "https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=45F19F3772354DF09751347C58ACCDA4",
        "notes": "旧语料将其列为现行；国家标准全文公开系统标注废止，未见替代标准。",
    },
}

# Every standard amended by the two NRA batches (25 in 2025, 6 in 2024).
BATCH_2025 = [
    "TB 10063-2016",
    "TB 10064-2019",
    "TB 10100-2018",
    "TB 10305-2020",
    "TB 10505-2019",
    "TB 10621-2014",
    "TB 10623-2014",
    "TB 10301-2020",
    "TB 10424-2018",
    "TB 10001-2016",
    "TB 10012-2019",
    "TB 10025-2019",
    "TB 10035-2018",
    "TB 10038-2022",
    "TB 10077-2019",
    "TB 10450-2020",
    "TB 10002-2017",
    "TB 10091-2017",
    "TB 10092-2017",
    "TB 10093-2017",
    "TB 10303-2020",
    "TB 10003-2016",
    "TB 10020-2017",
    "TB 10120-2019",
    "TB 10304-2020",
]
BATCH_2024 = [
    "TB 10006-2016",
    "TB 10007-2017",
    "TB 10008-2015",
    "TB 10009-2016",
    "TB 10074-2016",
    "TB 10089-2015",
]
AMENDED_STANDARDS = BATCH_2025 + BATCH_2024

# Official identifiers covered by the history-accuracy audit list in the spec.
HISTORY_TB_IDS = [
    "TB/T 3275-2018",
    "TB/T 2710.1-2015",
    "TB/T 2710.2-2015",
    "TB/T 3027-2015",
    "TB/T 3355-2023",
    "TB/T 2344.1-2020",
]
HISTORY_GB_IDS = [
    "GB/T 12817-2021",
    "GB/T 32357-2015",
    "GB/T 32593-2016",
    "GB/T 3317-2006",
]
HISTORY_TB_NOTES = {
    "TB/T 3275-2018": "旧语料误记为《高速铁路无砟轨道轨道板》并用于 CRTS III 轨道板题；官方为《铁路混凝土》。",
    "TB/T 2710.1-2015": "旧语料误记为《机车车辆 轮对组装技术条件》；官方为机车、动车组用空气压缩机组技术条件第1部分。",
    "TB/T 2710.2-2015": "旧语料误记为《机车车辆 轮对组装技术条件》；官方为机车、动车组用空气压缩机组技术条件第2部分。",
    "TB/T 3027-2015": "旧语料误记为《列车运行控制系统技术规范》；官方为《铁路车站计算机联锁技术条件》。",
    "TB/T 3355-2023": "旧语料误记为《高速铁路扣件系统》；官方为《轨道检测 轨道几何状态动态检测》。",
    "TB/T 2344.1-2020": "旧语料误记为《高速铁路钢轨》；官方为《钢轨 第1部分：43kg/m～75kg/m钢轨》。",
}


def read_json(path: Path) -> Any:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_pages(text: str) -> list[tuple[int, str]]:
    matches = list(PAGE_RE.finditer(text))
    pages: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        pages.append((int(match.group(1)), text[match.end() : end]))
    return pages


def frontmatter(markdown: str) -> dict[str, str]:
    """Read the small metadata block used by the official markdown files."""
    result: dict[str, str] = {}
    for line in markdown.splitlines()[:20]:
        match = re.match(r"^\s*-\s*([^：:]+)[：:]\s*(.*?)\s*$", line)
        if match:
            result[match.group(1).strip()] = match.group(2).strip()
    title_match = re.match(r"^#\s+(.+?)\s*$", markdown.splitlines()[0] if markdown else "")
    result["_heading"] = title_match.group(1) if title_match else ""
    return result


def stats_for_standard(text: str) -> dict[str, Any]:
    body = text.split(APPENDIX_INDEX)[0]
    chapters = {
        int(match.group(1))
        for match in (CHAPTER_RE.match(line) for line in body.splitlines())
        if match
    }
    clauses: set[str] = set()
    unfiltered: set[str] = set()
    for line in body.splitlines():
        match = CLAUSE_RE.match(line)
        if not match:
            continue
        clause = match.group(1)
        unfiltered.add(clause)
        if int(clause.split(".")[0]) in chapters:
            clauses.add(clause)
    # Some OCR pages lose chapter heading numbers entirely (e.g. GB/T 16904.1-2006).
    # In that case the chapter filter cannot be applied; keep the unfiltered count.
    if not chapters:
        clauses = unfiltered
    table_count = len(TABLE_SEP_RE.findall(body))
    pages = parse_pages(body)
    return {
        "clause_count": len(clauses),
        "table_count": table_count,
        "pages_with_anchor": len(pages),
    }


def alias_variants(standard_no: str) -> list[str]:
    base = re.sub(r"-\d{4}$", "", standard_no)
    variants = [base, base.replace(" ", "")]
    if base.startswith("GB/T"):
        variants.append(base.replace("GB/T", "GB", 1))
    elif base.startswith("GB "):
        variants.append(base.replace("GB", "GB/T", 1))
    if base.startswith("TB/T"):
        variants.append(base.replace("TB/T", "TB", 1))
    elif base.startswith("TB "):
        variants.append(base.replace("TB", "TB/T", 1))
    return list(dict.fromkeys(item.replace(" ", "") if item == base.replace(" ", "") else item for item in variants))


def doc_kind_for(standard_no: str) -> str:
    if standard_no.startswith("GB/T"):
        return "推荐性国家标准"
    if standard_no.startswith("GB "):
        return "强制性国家标准"
    if standard_no.startswith("TB/T"):
        return "铁道行业标准（推荐性）"
    if standard_no.startswith("TB "):
        return "铁道行业标准"
    return "标准"


def parse_catalog_rows() -> dict[str, dict[str, Any]]:
    """Parse rows from the three NRA current-catalogue markdown files."""
    row_re = re.compile(
        r"^\s*(\d+)\s+((?:TB/T|TB|GB/T|GB)\s*\d+(?:\.\d+)*\s*[—–\-]\s*\d{4})\s+(.+?)\s*$"
    )
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted((OFFICIAL / "markdown" / "nra").glob("*现行标准目录*.md")):
        text = path.read_text(encoding="utf-8")
        page_map: list[tuple[int, int]] = []
        for match in PAGE_RE.finditer(text):
            start = match.end()
            next_marker = re.search(r"<!-- page:\d+ -->", text[start:])
            end = start + next_match.start() if (next_match := next_marker) else len(text)
            page_map.append((start, end, int(match.group(1))))
        for line_index, line in enumerate(text.splitlines()):
            match = row_re.match(line)
            if not match:
                continue
            standard_no = normalize_catalog_id(match.group(2))
            offset = sum(len(item) + 1 for item in text.splitlines()[:line_index])
            page = next(
                (number for start, end, number in page_map if start <= offset < end),
                None,
            )
            rows[standard_no] = {
                "standard_no": standard_no,
                "title": match.group(3).strip(),
                "catalog_file": path.name,
                "page": page,
            }
    return rows


def normalize_catalog_id(raw: str) -> str:
    text = raw.strip().upper().replace("—", "-").replace("–", "-").replace("−", "-")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*-\s*", "-", text)
    # Normalize the space between prefix and number while keeping GB/T / TB/T.
    text = re.sub(r"^(GB/T|GB|TB/T|TB)\s*", r"\1 ", text)
    return text


def main() -> None:
    manifest = read_json(MANIFEST_PATH)
    items = manifest["items"]
    nra_docs = manifest["nra_documents"]
    rows = parse_catalog_rows()

    # Integrity check for the eight official PDF originals.
    integrity: list[dict[str, Any]] = []
    for item in items:
        original = OFFICIAL / item["file"]
        actual = sha256(original)
        ok = actual.lower() == str(item["sha256"]).lower()
        integrity.append(
            {
                "standard_no": item["id"],
                "original": item["file"],
                "expected_sha256": item["sha256"],
                "actual_sha256": actual,
                "match": ok,
            }
        )
        if not ok:
            raise SystemExit(f"original PDF hash mismatch: {original}")
    if len(integrity) != 8 or not all(entry["match"] for entry in integrity):
        raise SystemExit("originals integrity check did not cover 8 PDFs")

    corpus_files: list[dict[str, Any]] = []
    stats: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(items, start=1):
        markdown_path = OFFICIAL / item["markdown"]
        markdown = markdown_path.read_text(encoding="utf-8")
        front = frontmatter(markdown)
        stat = stats_for_standard(markdown)
        stats[item["id"]] = stat
        corpus_files.append(
            {
                "file_id": item["id"],
                "path": str(markdown_path).replace("\\", "/"),
                "tier": "A",
                "doc_kind": "standard",
                "standard_no": item["id"],
                "title": item["title"],
                "status": item["status"],
                "implement_date": item.get("implement_date"),
                "replaces": item.get("replaces"),
                "superseded_by": item.get("superseded_by"),
                "issuer": item.get("issuer"),
                "source_url": item.get("source_url"),
                "license_note": item.get("authorization"),
                "pages": item.get("pages"),
                "sha256": sha256(markdown_path),
                "ocr_engine": item.get("ocr_engine"),
                "known_ocr_issues": [
                    "公式上下标、分式与图形标注无法可靠还原（QA-REPORT §3）",
                    "复杂表格按 OCR 文字框线性化，引用时需回查原文页（QA-REPORT §3）",
                ],
                "fetched_at": item.get("fetched_at"),
                "corpus_version": CORPUS_VERSION,
                "low_conf_boxes": item.get("low_conf_boxes"),
                "stats": stat,
                "frontmatter_status": front.get("状态"),
            }
        )

    # Add QA observations that concern specific standards, without altering text.
    specific_ocr = {
        "GB/T 2585-2021": [
            "表1 第6页核对：数字/单位一致；轨底“凹入”被 OCR 为“凹人”，未静默修正（QA-REPORT §1）",
            "复杂表格线性化，需回查原文页（QA-REPORT §1）",
        ],
        "GB/T 16904.1-2006": [
            "表2 第4页“乘务员”行漏识“无”字（QA-REPORT §2）",
            "中华人民共和国扉页偶缺“中”字；保持 OCR 原文",
        ],
    }
    for entry in corpus_files:
        if entry["standard_no"] in specific_ocr:
            entry["known_ocr_issues"] = specific_ocr[entry["standard_no"]]

    # B files (two NRA amendment batches).
    amendment_ids = {
        "NRA-工程建设标准局部修订条文-2025年第8批.md": ("NRA 2025年第31号", 2025, BATCH_2025),
        "NRA-工程建设标准局部修订条文-2024年第12批.md": ("NRA 2024年第27号", 2024, BATCH_2024),
    }
    for item in nra_docs:
        if item.get("doc_kind") != "局部修订条文":
            continue
        markdown_path = OFFICIAL / item["markdown"]
        markdown = markdown_path.read_text(encoding="utf-8")
        name = markdown_path.name
        doc_id, year, covered = amendment_ids[name]
        corpus_files.append(
            {
                "file_id": doc_id,
                "path": str(markdown_path).replace("\\", "/"),
                "tier": "B",
                "doc_kind": "amendment",
                "standard_no": None,
                "standard_nos": covered,
                "title": item["title"],
                "status": item["status"],
                "implement_date": item.get("implement_date"),
                "replaces": None,
                "superseded_by": None,
                "issuer": item.get("issuer"),
                "source_url": item.get("source_url"),
                "license_note": item.get("authorization"),
                "pages": item.get("pages"),
                "sha256": sha256(markdown_path),
                "ocr_engine": None,
                "known_ocr_issues": [],
                "fetched_at": item.get("fetched_at"),
                "corpus_version": CORPUS_VERSION,
                "document_no": item.get("id"),
            }
        )

    # C files (three NRA current-catalogue PDFs).
    for item in nra_docs:
        if item.get("doc_kind") != "标准目录":
            continue
        markdown_path = OFFICIAL / item["markdown"]
        markdown = markdown_path.read_text(encoding="utf-8")
        corpus_files.append(
            {
                "file_id": "NRA-" + markdown_path.stem.split("-", 1)[1],
                "path": str(markdown_path).replace("\\", "/"),
                "tier": "C",
                "doc_kind": "catalog",
                "standard_no": None,
                "title": item["title"],
                "status": item["status"],
                "implement_date": item.get("implement_date") or None,
                "replaces": None,
                "superseded_by": None,
                "issuer": item.get("issuer"),
                "source_url": item.get("source_url"),
                "license_note": item.get("authorization"),
                "pages": item.get("pages"),
                "sha256": sha256(markdown_path),
                "ocr_engine": None,
                "known_ocr_issues": [],
                "fetched_at": item.get("fetched_at"),
                "corpus_version": CORPUS_VERSION,
            }
        )

    # D files (legacy secondary material, downgraded).
    d_files = [
        (
            "D-railway-standard-guide",
            ROOT / "data" / "railway_standard_guide.md",
            "铁路领域标准体系架构与人工智能 Agent 知识库构建深度研究报告",
            "旧语料：AI 研究综述，非标准原文；降级为 D 级，仅作召回辅助，不作答案依据。",
        ),
        (
            "D-sample-standard",
            ROOT / "data" / "sample_standard.md",
            "sample_standard（示例片段）",
            "旧语料：手写示例片段，非官方标准原文；降级为 D 级。",
        ),
    ]
    for file_id, path, title, note in d_files:
        corpus_files.append(
            {
                "file_id": file_id,
                "path": str(path).replace("\\", "/"),
                "tier": "D",
                "doc_kind": "secondary",
                "standard_no": None,
                "title": title,
                "status": "未知",
                "implement_date": None,
                "replaces": None,
                "superseded_by": None,
                "issuer": None,
                "source_url": f"local://data/{path.name}",
                "license_note": note,
                "pages": None,
                "sha256": sha256(path),
                "ocr_engine": None,
                "known_ocr_issues": [],
                "fetched_at": None,
                "corpus_version": CORPUS_VERSION,
            }
        )

    # The spec's acceptance table says "13 files" while listing A=8,B=2,C=3,D=2
    # (=15); the source tree truly has 15 files, so 15 is authoritative.
    if len(corpus_files) != 15:
        raise SystemExit(f"expected 15 corpus files (A8+B2+C3+D2), got {len(corpus_files)}")

    corpus_manifest = {
        "corpus_version": CORPUS_VERSION,
        "eval_v2_version": "2026.12.16-2",
        "eval_v2_question_count": 130,
        "fetch_date": manifest.get("fetch_date"),
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "tier_counts": dict(Counter(entry["tier"] for entry in corpus_files)),
        "tier_rules": {
            "A": "标准原文全文，可作证据",
            "B": "官方局部修订条文，可作证据",
            "C": "官方现行标准目录，仅作标准号/名称元数据",
            "D": "二手综述，仅作召回辅助，不作证据",
        },
        "files": corpus_files,
        "stats": stats,
        "stats_method": {
            "clause_count": "正文中段首 X.Y / X.Y.Z 条款号去重计数（排除条款索引附录，且首段章号须出现在正文章标题中）",
            "table_count": "正文 Markdown 表格分隔行（|---|）计数",
            "pages_with_anchor": "正文中 <!-- page:N --> 锚点数量",
        },
        "integrity": {
            "originals_sha256_verified": True,
            "pdf_originals": integrity,
        },
    }
    (ROOT / "data" / "corpus_manifest.json").write_text(
        __import__("json").dumps(corpus_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # ---- T2 standards_meta.json ------------------------------------------------
    meta: dict[str, dict[str, Any]] = {}
    engineering_catalog_url = next(
        item["source_url"]
        for item in nra_docs
        if item.get("doc_kind") == "标准目录" and "工程建设" in item["title"]
    )
    equipment_catalog_url = next(
        item["source_url"]
        for item in nra_docs
        if item.get("doc_kind") == "标准目录" and "装备技术" in item["title"]
    )

    def add(entry: dict[str, Any]) -> None:
        number = entry["standard_no"]
        if number in meta:
            existing = meta[number]
            # Keep richer notes; merge aliases.
            if entry.get("notes") and entry["notes"] not in (existing.get("notes") or ""):
                existing["notes"] = (existing.get("notes") or "") + " " + entry["notes"]
            existing["aliases"] = list(
                dict.fromkeys(list(existing.get("aliases") or []) + list(entry.get("aliases") or []))
            )
            return
        meta[number] = entry

    # A-level standards.
    for item in items:
        number = item["id"]
        add(
            {
                "standard_no": number,
                "aliases": alias_variants(number),
                "title": item["title"],
                "doc_kind": doc_kind_for(number),
                "status": item["status"],
                "implement_date": item.get("implement_date"),
                "replaces": item.get("replaces"),
                "superseded_by": item.get("superseded_by"),
                "issuer": item.get("issuer"),
                "competent_authority": item.get("competent_authority"),
                "source_url": item.get("source_url"),
                "verified": True,
                "verified_by": "openstd",
                "full_text_available": True,
                "corpus_tier": "A",
                "notes": "A 级原文全文已入库；OCR 质量说明见 QA-REPORT.md。",
            }
        )

    def add_tb_from_catalog(
        number: str,
        *,
        tier: str | None,
        source_url: str,
        notes: list[str],
        verified_by: str = "nra",
        replace: str | None = None,
        implement_date: str | None = None,
    ) -> None:
        row = rows.get(number)
        if row is None:
            raise SystemExit(f"NRA catalogue row not found for {number}")
        add(
            {
                "standard_no": number,
                "aliases": alias_variants(number),
                "title": row["title"],
                "doc_kind": doc_kind_for(number),
                "status": "现行",
                "implement_date": implement_date,
                "replaces": replace,
                "superseded_by": None,
                "issuer": "国家铁路局",
                "competent_authority": "国家铁路局",
                "source_url": source_url,
                "verified": True,
                "verified_by": verified_by,
                "full_text_available": False,
                "corpus_tier": tier,
                "notes": " ".join(part for part in notes if part),
            }
        )

    # B-level amended standards.
    pending_by_id = {entry["id"]: entry for group in manifest["pending"].values() for entry in group}
    for number in AMENDED_STANDARDS:
        extra = []
        if number in pending_by_id:
            extra.append("manifest pending：标准全文未获取，仅登记元数据/局部修订。")
        if number == "TB 10038-2022":
            extra.append("2025年第8批修订说明称《铁路工程特殊岩土勘察规范》，2026-07 现行目录称《铁路工程特殊岩土勘察规程》；此处采用现行目录名称。")
        add_tb_from_catalog(
            number,
            tier="B",
            source_url=engineering_catalog_url,
            notes=[
                "B 级仅收录国家铁路局局部修订条文，无标准全文；名称/现行状态见现行标准目录（截至2026-07-31）。",
                *extra,
            ],
            replace=(pending_by_id.get(number) or {}).get("replaces"),
        )

    # Pending TB standards not necessarily amended: title/status from manifest.
    for entry in manifest["pending"]["tb_standards_online_only"]:
        number = entry["id"]
        if number in meta:
            continue
        add(
            {
                "standard_no": number,
                "aliases": alias_variants(number),
                "title": entry["title"],
                "doc_kind": doc_kind_for(number),
                "status": "现行",
                "implement_date": None,
                "replaces": entry.get("replaces"),
                "superseded_by": None,
                "issuer": "国家铁路局",
                "competent_authority": "国家铁路局",
                "source_url": entry["source_url"],
                "verified": True,
                "verified_by": "manifest",
                "full_text_available": False,
                "corpus_tier": None,
                "notes": "manifest pending：平台仅提供 PageOffice 在线阅读，未获取原文；本阶段仅登记元数据，未入全文。manifest 状态为“现行（以平台显示为准）”。",
            }
        )

    # Pending adopted GB standards.
    for entry in manifest["pending"]["gb_adopted_no_download"]:
        number = entry["id"]
        row = rows.get(number)
        if row is None:
            raise SystemExit(f"adopted GB row not found in NRA catalogue: {number}")
        add(
            {
                "standard_no": number,
                "aliases": alias_variants(number),
                "title": row["title"],
                "doc_kind": doc_kind_for(number),
                "status": "现行",
                "implement_date": None,
                "replaces": None,
                "superseded_by": None,
                "issuer": None,
                "competent_authority": "国家铁路局",
                "source_url": equipment_catalog_url,
                "verified": True,
                "verified_by": "nra",
                "full_text_available": False,
                "corpus_tier": None,
                "notes": f"manifest pending（{entry.get('adopted', '采标')}）：openstd 不提供下载；本阶段仅登记元数据，未入全文。",
            }
        )

    # Pending MOHURD engineering standards.
    for entry in manifest["pending"]["mohurd_construction_standards"]:
        number = entry["id"]
        row = rows.get(number)
        if row is None:
            raise SystemExit(f"construction standard row not found in NRA catalogue: {number}")
        add(
            {
                "standard_no": number,
                "aliases": alias_variants(number),
                "title": row["title"],
                "doc_kind": doc_kind_for(number),
                "status": "现行",
                "implement_date": entry.get("implement_date"),
                "replaces": None,
                "superseded_by": None,
                "issuer": entry.get("issuer"),
                "competent_authority": None,
                "source_url": engineering_catalog_url,
                "verified": True,
                "verified_by": "nra",
                "full_text_available": False,
                "corpus_tier": None,
                "notes": "manifest pending：住建部仅发布公告，未提供全文 PDF；名称/现行状态见国家铁路局现行标准目录（截至2026-07-31）。",
            }
        )

    # History corrections in GB.
    for number, info in OPENSTD_HISTORY.items():
        add(
            {
                "standard_no": number,
                "aliases": alias_variants(number),
                "title": info["title"],
                "doc_kind": doc_kind_for(number),
                "status": info["status"],
                "implement_date": info["implement_date"],
                "replaces": info["replaces"],
                "superseded_by": None,
                "issuer": info["issuer"],
                "competent_authority": info["competent_authority"],
                "source_url": info["source_url"],
                "verified": True,
                "verified_by": "openstd",
                "full_text_available": False,
                "corpus_tier": None,
                "notes": info["notes"],
            }
        )

    # History corrections in TB/T.
    for number in HISTORY_TB_IDS:
        add_tb_from_catalog(
            number,
            tier=None,
            source_url=equipment_catalog_url,
            notes=[
                HISTORY_TB_NOTES.get(number, ""),
                "旧语料审计对照条目；未收录全文，未纳入本阶段证据语料。",
            ],
        )

    # Make GB/T 5599's old-guide confusion explicit.
    if "GB/T 5599-2019" in meta:
        meta["GB/T 5599-2019"]["notes"] += (
            " 旧语料误写为 GB 5599《铁道车辆动力学性能评定和试验鉴定规范》；官方为推荐性国家标准 GB/T 5599-2019。"
        )
    if "GB/T 2585-2021" in meta:
        meta["GB/T 2585-2021"]["notes"] += " 旧语料写作 GB/T 2585《铁路用热轧钢轨》，现行版本为 2021 版。"
    if "GB/T 16904.2-2025" in meta:
        meta["GB/T 16904.2-2025"]["notes"] += " 旧语料未区分该标准为 2025 版；2006 版已被代替。"

    # Cover all pending entries.
    for group in manifest["pending"].values():
        for entry in group:
            if entry["id"] not in meta:
                raise SystemExit(f"pending standard missing from standards_meta: {entry['id']}")

    standards_meta = sorted(
        meta.values(),
        key=lambda entry: (
            0
            if entry["standard_no"] in {item["id"] for item in items}
            else 1
            if entry["standard_no"] in AMENDED_STANDARDS
            else 2
            if entry["standard_no"] in pending_by_id
            else 3,
            entry["standard_no"],
        ),
    )
    (ROOT / "data" / "standards_meta.json").write_text(
        __import__("json").dumps(standards_meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"corpus files: {len(corpus_files)} => {Counter(e['tier'] for e in corpus_files)}")
    print(f"standards_meta entries: {len(standards_meta)}")
    print("verified false:", sum(1 for entry in standards_meta if not entry["verified"]))
    print("A stats:")
    for number, stat in stats.items():
        print(" ", number, stat)
    missing_tools = [number for number in HISTORY_GB_IDS if number not in meta]
    print("history GB missing:", missing_tools)


if __name__ == "__main__":
    main()
    # Phase 2: restore the PDF-verified cover fields after rebuilding metadata.
    try:
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        from build_covers import main as _apply_phase2_covers

        _apply_phase2_covers()
    except Exception as exc:  # noqa: BLE001
        print("Phase-2 cover fields were not applied:", exc)
