"""Tests for the Phase-3 contextual embedding prefix."""
from __future__ import annotations

import dataclasses
import unittest

import numpy as np

from src.ingestion.mineru_parser import Chunk
from src.rag.embeddings import (
    HASH_VECTOR_DIMS,
    build_contextual_prefix,
    build_embedding_input,
)
from src.rag.store import ChromaStore, IndexMismatchError
from src.rag.text import hash_vector, tokenize
from tests.support import TempDirMixin, make_settings


def _metadata(**overrides):
    values = {
        "standard_no": "GB/T 9999-2020",
        "section_path": "GB/T 9999-2020 示例铁路标准 > 6 要求 > 6.1 限值",
        "parent_clause": "6.1",
        "parent_title": "限值",
        "parent_first_sentence": "限值要求。",
        "page_start": 8,
        "page_end": 8,
        "table_no": "",
        "chunk_type": "text",
        "corpus_version": "test-v1",
    }
    values.update(overrides)
    return values


class PrefixBuilderTests(unittest.TestCase):
    def test_text_prefix_uses_standard_chapter_and_parent(self) -> None:
        prefix = build_contextual_prefix("正文", _metadata())
        self.assertEqual(
            prefix,
            "GB/T 9999-2020 6 要求 > 6.1 限值：限值要求。",
        )

    def test_table_prefix_is_fixed_by_registry_fields(self) -> None:
        prefix = build_contextual_prefix(
            "表格正文",
            _metadata(
                standard_no="GB/T 5599-2019",
                chunk_type="table",
                table_no="表2",
                table_title="平稳性指标",
                page_start=7,
            ),
        )
        self.assertEqual(prefix, "GB/T 5599-2019 表2 平稳性指标（第 7 页）")

    def test_raw_table_chunk_derives_title_from_caption(self) -> None:
        prefix = build_contextual_prefix(
            "表1 限值表\n| 项目 | 数值 |",
            _metadata(
                standard_no="GB 146.1-2020",
                chunk_type="text",
                table_no="表1",
                page_start=3,
            ),
        )
        self.assertEqual(prefix, "GB 146.1-2020 表1 限值表（第 3 页）")

    def test_parent_first_sentence_is_truncated_to_120_chars(self) -> None:
        sentence = "甲" * 150
        prefix = build_contextual_prefix(
            "正文", _metadata(parent_first_sentence=sentence)
        )
        self.assertTrue(prefix.endswith("：" + ("甲" * 120)))
        self.assertNotIn("甲" * 121, prefix)

    def test_missing_parent_falls_back_to_standard_and_chapter(self) -> None:
        prefix = build_contextual_prefix(
            "正文",
            _metadata(
                standard_no="GB 146.1-2020",
                section_path="GB 146.1-2020 标准轨距铁路限界 > 4 总则 > 4.1",
                parent_clause="",
                parent_title="",
                parent_first_sentence="",
            ),
        )
        self.assertEqual(prefix, "GB 146.1-2020 4 总则")

    def test_amendment_uses_amendment_section(self) -> None:
        prefix = build_contextual_prefix(
            "修订正文",
            _metadata(
                standard_no="TB 10007-2017",
                section_path=(
                    "关于发布局部修订的公告 > TB 10007-2017 铁路信号设计规范 "
                    "> 局部修订条文"
                ),
                parent_clause="",
                parent_title="",
                parent_first_sentence="",
            ),
        )
        self.assertEqual(prefix, "TB 10007-2017 局部修订条文")

    def test_clause_index_and_empty_metadata_have_no_prefix(self) -> None:
        self.assertEqual(
            build_contextual_prefix(
                "索引正文", _metadata(chunk_type="clause_index")
            ),
            "",
        )
        self.assertEqual(build_contextual_prefix("正文", {}), "")

    def test_content_is_preserved_and_prefix_is_separated_by_newline(self) -> None:
        content = "6.1.2 轨头宽度为±0.5 mm。"
        embedding_text, prefix = build_embedding_input(
            content, _metadata(), contextual=True
        )
        self.assertEqual(embedding_text, f"{prefix}\n{content}")
        self.assertTrue(prefix)
        self.assertTrue(embedding_text.endswith(content))

    def test_switch_off_returns_the_original_content(self) -> None:
        content = "正文内容"
        embedding_text, prefix = build_embedding_input(
            content, _metadata(), contextual=False
        )
        self.assertEqual(embedding_text, content)
        self.assertEqual(prefix, "")


class ContextualStoreTests(TempDirMixin, unittest.TestCase):
    def _settings(self, **overrides):
        return make_settings(
            chroma_persist_dir=self.temp_dir(),
            embedding_backend="hashing",
            **overrides,
        )

    def test_store_keeps_content_and_records_the_embed_prefix(self) -> None:
        settings = self._settings(contextual_chunk=True)
        store = ChromaStore(settings)
        content = "6.1.1 轨头宽度应符合表1的要求。"
        metadata = _metadata(
            title="示例铁路标准",
            source="sample.md",
            usable_as_evidence=True,
        )
        store.add_chunks([Chunk(content, metadata)], "sample.md")
        records = store.all_chunks()
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record.content, content)
        expected_prefix = "GB/T 9999-2020 6 要求 > 6.1 限值：限值要求。"
        self.assertEqual(record.metadata["embed_prefix"], expected_prefix)
        self.assertEqual(record.metadata["chunk_type"], "text")

        page = store._collection.get(include=["embeddings"])
        stored = np.asarray(page["embeddings"][0], dtype=float)
        expected = np.asarray(
            hash_vector(
                tokenize(f"{expected_prefix}\n{content}"),
                HASH_VECTOR_DIMS,
            ),
            dtype=float,
        )
        self.assertTrue(np.allclose(stored, expected, atol=1e-6))

    def test_store_without_contextual_embeds_plain_content(self) -> None:
        settings = self._settings(contextual_chunk=False)
        store = ChromaStore(settings)
        content = "6.1.1 轨头宽度应符合表1的要求。"
        store.add_chunks(
            [Chunk(content, _metadata(usable_as_evidence=True))], "sample.md"
        )
        record = store.all_chunks()[0]
        self.assertNotIn("embed_prefix", record.metadata)
        page = store._collection.get(include=["embeddings"])
        stored = np.asarray(page["embeddings"][0], dtype=float)
        expected = np.asarray(
            hash_vector(tokenize(content), HASH_VECTOR_DIMS), dtype=float
        )
        self.assertTrue(np.allclose(stored, expected, atol=1e-6))

    def test_table_chunk_records_table_prefix(self) -> None:
        settings = self._settings(contextual_chunk=True)
        store = ChromaStore(settings)
        content = "表格语义正文"
        metadata = _metadata(
            chunk_type="table",
            table_no="表2",
            table_title="平稳性指标",
            page_start=7,
            usable_as_evidence=True,
        )
        store.add_chunks([Chunk(content, metadata)], "sample.md")
        record = store.all_chunks()[0]
        self.assertEqual(record.content, content)
        self.assertEqual(
            record.metadata["embed_prefix"],
            "GB/T 9999-2020 表2 平稳性指标（第 7 页）",
        )

    def test_contextual_switch_mismatch_requires_reindex(self) -> None:
        settings = self._settings(contextual_chunk=False)
        store = ChromaStore(settings)
        store.add_chunks(
            [Chunk("正文", _metadata(usable_as_evidence=True))], "sample.md"
        )
        changed = dataclasses.replace(settings, contextual_chunk=True)
        with self.assertRaises(IndexMismatchError):
            ChromaStore(changed)


if __name__ == "__main__":
    unittest.main()
