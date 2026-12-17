"""Tests for the Phase-1 tiered corpus ingestion pipeline."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.ingestion.pipeline import StandardCorpusIngestor
from src.rag.retriever import HybridRetriever
from src.rag.store import TieredCorpusStore
from tests.support import TempDirMixin, make_settings

A_MARKDOWN = """# GB/T 9999-2020 示例铁路标准

- 标准编号：GB/T 9999-2020
- 标准名称：示例铁路标准
- 状态：现行
- 官方来源：https://example.test/std

<!-- page:1 -->
## 第 1 页

封面文字

<!-- page:2 -->
## 第 2 页

1 范围

本文件适用于示例铁路。

2 术语和定义

2.1 示例术语

定义文字。

<!-- page:3 -->
## 第 3 页

3 要求

3.1 限值

表1 限值表

| 项目 | 数值 |
|---|---|
| 最大 | 10 mm |
"""

B_MARKDOWN = """# 关于发布示例标准局部修订的公告

- 文件类型：局部修订条文
- 官方来源：https://example.test/amendment

<!-- page:1 -->
## 第 1 页

一、《示例规范》TB 10001-2016

<!-- page:2 -->
## 第 2 页

《示例规范》局部修订条文

一、修改第3.1.2条。

正文修改为：示例修改内容。
"""

C_MARKDOWN = """# 现行标准目录

- 文件类型：标准目录
- 官方来源：https://example.test/catalog

<!-- page:1 -->
## 第 1 页

铁路行业标准
1 TB 10001-2016 铁路路基设计规范
2 TB/T 3275-2018 铁路混凝土
铁路国家标准
1 GB/T 5599-2019 机车车辆动力学性能评定及试验鉴定规范
"""

D_MARKDOWN = """# 旧综述

## 1 概况

这是一份非标准原文的辅助材料，正文足够长，用于测试 D 级隔离。
"""


class _Case(TempDirMixin, unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.temp_dir())
        self.settings = make_settings(chroma_persist_dir=self.temp_dir())
        self.store = TieredCorpusStore(self.settings)
        self.ingestor = StandardCorpusIngestor(
            self.store, corpus_version="test-v1", standards_meta_path=""
        )

    def write(self, name: str, text: str) -> Path:
        path = self.directory / name
        path.write_text(text, encoding="utf-8")
        return path

    def ingest(self, paths: list[Path], version: str = "test-v1"):
        return self.ingestor.ingest_files(
            [str(path) for path in paths], corpus_version=version
        )


class StandardParserTests(_Case):
    def test_a_chunks_carry_page_clause_table_and_source_metadata(self) -> None:
        path = self.write("GB-T9999-2020.md", A_MARKDOWN)
        outcomes, failures = self.ingest([path])
        self.assertEqual(failures, [])
        self.assertEqual(outcomes[0].chunks, self.store.count())
        records = self.store.all_chunks()
        self.assertTrue(records)
        required = {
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
            "usable_as_evidence",
        }
        for record in records:
            self.assertTrue(required.issubset(record.metadata))
            self.assertEqual(record.metadata["tier"], "A")
            self.assertLessEqual(len(record.content), 800)
            self.assertEqual(record.metadata["page_start"], record.metadata["page_end"])
            self.assertEqual(record.metadata["source_url"], "https://example.test/std")
            self.assertEqual(record.metadata["corpus_version"], "test-v1")
            self.assertTrue(record.metadata["usable_as_evidence"])
        self.assertTrue(any(r.metadata["clause"] == "2.1" for r in records))
        table = next(r for r in records if "表1" in r.content)
        self.assertEqual(table.metadata["table_no"], "表1")
        self.assertEqual(table.metadata["page_start"], 3)
        self.assertIn("定义文字", "\n".join(r.content for r in records))

    def test_long_clause_is_still_bounded(self) -> None:
        markdown = (
            "# GB/T 9999-2020 示例\n\n- 标准编号：GB/T 9999-2020\n"
            "- 标准名称：示例\n- 状态：现行\n- 官方来源：https://example.test/x\n"
            "<!-- page:1 -->\n## 第 1 页\n\n1 范围\n\n本文件适用于示例。\n\n"
            "2 条款\n\n2.1 长条款\n\n" + "甲" * 1600
        )
        path = self.write("long.md", markdown)
        self.ingest([path])
        records = self.store.all_chunks()
        self.assertGreater(len(records), 1)
        self.assertTrue(all(len(record.content) <= 800 for record in records))

    def test_multiple_tables_in_a_clause_are_separate_chunks(self) -> None:
        markdown = A_MARKDOWN.replace(
            "| 最大 | 10 mm |\n",
            "| 最大 | 10 mm |\n\n表2 第二张表\n\n| 项目 | 数值 |\n|---|---|\n| 最小 | 5 mm |\n",
        )
        path = self.write("two-tables.md", markdown)
        self.ingest([path])
        records = self.store.all_chunks()
        table1 = next(
            r for r in records if r.metadata["table_no"] == "表1" and "最大" in r.content
        )
        table2 = next(
            r for r in records if r.metadata["table_no"] == "表2" and "最小" in r.content
        )
        self.assertNotIn("表2", table1.content)
        self.assertNotIn("表1", table2.content)
        self.assertNotIn("3 要求", table1.content)
        self.assertNotIn("3.1 限值", table2.content)

    def test_b_amendment_maps_title_to_standard_and_clause(self) -> None:
        path = self.write("amendment.md", B_MARKDOWN)
        outcomes, failures = self.ingest([path])
        self.assertEqual(failures, [])
        self.assertTrue(outcomes[0].ok)
        records = self.store.all_chunks()
        self.assertTrue(records)
        self.assertTrue(all(record.metadata["tier"] == "B" for record in records))
        self.assertTrue(any(record.metadata["standard_no"] == "TB 10001-2016" for record in records))
        self.assertTrue(any(record.metadata["clause"] == "3.1.2" for record in records))
        self.assertTrue(all(record.metadata["section_path"] for record in records))

    def test_c_catalog_rows_become_standard_metadata_chunks(self) -> None:
        path = self.write("catalog.md", C_MARKDOWN)
        self.ingest([path])
        records = self.store.all_chunks()
        self.assertEqual({r.metadata["standard_no"] for r in records}, {
            "TB 10001-2016",
            "TB/T 3275-2018",
            "GB/T 5599-2019",
        })
        self.assertTrue(all(r.metadata["tier"] == "C" for r in records))
        self.assertTrue(all(r.metadata["title"] for r in records))
        self.assertEqual(len(records), 3)

    def test_clause_index_appendix_is_tagged_and_excluded_from_retrieval(self) -> None:
        markdown = A_MARKDOWN + (
            "\n## 附录：条款编号索引（据 OCR 文本提取）\n\n"
            "> 以下条款号仅用于定位。\n\n"
            "- 3.1（第 3 页）：3.1 限值\n"
        )
        path = self.write("with-index.md", markdown)
        self.ingest([path])
        evidence = self.store.all_chunks()
        index_records = self.store.clause_index_chunks()
        self.assertTrue(index_records)
        self.assertTrue(
            all(r.metadata["chunk_type"] == "clause_index" for r in index_records)
        )
        self.assertTrue(
            all(r.metadata["usable_as_evidence"] is False for r in index_records)
        )
        self.assertEqual(self.store.count(), len(evidence))
        self.assertFalse(
            any(r.chunk_id in {item.chunk_id for item in index_records} for r in evidence)
        )
        self.assertFalse(any("条款编号索引" in r.content for r in evidence))

        retriever = HybridRetriever(self.store)
        retrieved = {
            item["id"] for item in retriever.retrieve("条款编号索引", top_k=50)
        }
        self.assertFalse(retrieved & {r.chunk_id for r in index_records})
        vector_hits = self.store.vector_search("条款编号索引", 50)
        self.assertFalse(
            {hit.chunk_id for hit in vector_hits} & {r.chunk_id for r in index_records}
        )


class TieringAndVersionTests(_Case):
    def test_all_four_tiers_route_to_distinct_collections_and_d_is_excluded(self) -> None:
        paths = [
            self.write("A.md", A_MARKDOWN),
            self.write("B.md", B_MARKDOWN),
            self.write("C.md", C_MARKDOWN),
            self.write("D.md", D_MARKDOWN),
        ]
        self.ingest(paths)
        counts = self.store.collection_counts()
        self.assertEqual(counts["standards_full"], 7)
        self.assertEqual(counts["amendments"], 1)
        self.assertEqual(counts["catalog"], 3)
        self.assertGreater(counts["aux"], 0)
        self.assertEqual(self.store.count(), 7 + 1 + 3)
        self.assertTrue(self.store.aux_chunks())
        self.assertTrue(all(r.metadata["usable_as_evidence"] is False for r in self.store.aux_chunks()))
        self.assertTrue(all(r.metadata["tier"] != "D" for r in self.store.all_chunks()))

    def test_d_only_corpus_is_not_read_by_default_retriever(self) -> None:
        path = self.write("D.md", D_MARKDOWN)
        self.ingest([path])
        self.assertEqual(self.store.count(), 0)
        self.assertGreater(self.store.aux_count(), 0)
        retriever = HybridRetriever(self.store)
        self.assertEqual(retriever.retrieve("旧综述", top_k=5), [])

    def test_same_version_is_idempotent(self) -> None:
        path = self.write("A.md", A_MARKDOWN)
        self.ingest([path], version="v1")
        first = sorted(record.chunk_id for record in self.store.all_chunks())
        self.ingest([path], version="v1")
        second = sorted(record.chunk_id for record in self.store.all_chunks())
        self.assertEqual(first, second)
        self.assertEqual(self.store.count(), len(first))

    def test_new_version_replaces_old_chunks_atomically(self) -> None:
        path = self.write("A.md", A_MARKDOWN)
        self.ingest([path], version="v1")
        old_changed = next(
            record for record in self.store.all_chunks() if "定义文字" in record.content
        )
        path.write_text(A_MARKDOWN.replace("定义文字", "修订后的定义文字"), encoding="utf-8")
        self.ingest([path], version="v2")
        new_records = self.store.all_chunks()
        new_ids = {record.chunk_id for record in new_records}
        self.assertNotIn(old_changed.chunk_id, new_ids)
        self.assertTrue(all(record.metadata["corpus_version"] == "v2" for record in new_records))
        self.assertTrue(any("修订后的定义文字" in record.content for record in new_records))

    def test_index_report_has_no_missing_required_fields(self) -> None:
        paths = [
            self.write("A.md", A_MARKDOWN),
            self.write("B.md", B_MARKDOWN),
            self.write("C.md", C_MARKDOWN),
            self.write("D.md", D_MARKDOWN),
        ]
        self.ingest(paths)
        report_path = self.directory / "index_report.json"
        report = self.ingestor.write_index_report(str(report_path), corpus_version="test-v1")
        self.assertTrue(report_path.exists())
        self.assertEqual(set(report["required_fields_missing_rates"]), {
            "tier",
            "standard_no",
            "page_start",
            "page_end",
            "source_url",
            "corpus_version",
        })
        self.assertTrue(all(rate == 0 for rate in report["required_fields_missing_rates"].values()))
        self.assertIn("clause_empty_rate", report)
        self.assertIn("clause_index_chunks", report)
        self.assertNotIn("verified", report["determinism"])
        self.assertIn("standards_full", report["collections"])
        self.assertIn("aux", report["collections"])
        with report_path.open(encoding="utf-8") as handle:
            saved = json.load(handle)
        self.assertEqual(saved["corpus_version"], "test-v1")


if __name__ == "__main__":
    unittest.main()
