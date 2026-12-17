"""Tests for environment-driven settings."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from src.config import SettingsError, load_settings

_BASE_ENV = {
    "OPENAI_API_KEY": "",
    "TAVILY_API_KEY": "",
    "RETRIEVAL_MODE": "hybrid",
    "RETRIEVER_K": "5",
    "RAG_RERANK": "1",
    "CRAG_UPPER_THRESHOLD": "0.5",
    "CRAG_LOWER_THRESHOLD": "-0.5",
    "EMBEDDING_BACKEND": "auto",
    "COLLECTION_NAME": "rail_crag",
}


def _env(**overrides: str) -> dict[str, str]:
    values = dict(_BASE_ENV)
    values.update(overrides)
    return values


class SettingsTests(unittest.TestCase):
    """Parsing, validation and defaults."""

    def test_defaults(self) -> None:
        with mock.patch.dict(os.environ, _env(), clear=False):
            settings = load_settings()
        self.assertEqual(settings.retrieval_mode, "hybrid")
        self.assertEqual(settings.retriever_k, 5)
        self.assertTrue(settings.rerank)
        self.assertEqual(settings.collection_name, "rail_crag")
        self.assertFalse(settings.contextual_chunk)
        self.assertEqual(settings.reranker, "heuristic")
        self.assertTrue(settings.query_expansion)
        self.assertEqual(settings.embedding_device, "cpu")
        self.assertEqual(settings.embedding_batch_size, 32)

    def test_values_are_read_from_the_environment(self) -> None:
        with mock.patch.dict(
            os.environ,
            _env(RETRIEVAL_MODE="bm25", RETRIEVER_K="3", RAG_RERANK="0", COLLECTION_NAME="kb"),
            clear=False,
        ):
            settings = load_settings()
        self.assertEqual(settings.retrieval_mode, "bm25")
        self.assertEqual(settings.retriever_k, 3)
        self.assertFalse(settings.rerank)
        self.assertEqual(settings.collection_name, "kb")

    def test_invalid_mode_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, _env(RETRIEVAL_MODE="fuzzy"), clear=False):
            with self.assertRaises(SettingsError):
                load_settings()

    def test_invalid_boolean_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, _env(RAG_RERANK="sometimes"), clear=False):
            with self.assertRaises(SettingsError):
                load_settings()

    def test_invalid_integer_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, _env(RETRIEVER_K="five"), clear=False):
            with self.assertRaises(SettingsError):
                load_settings()

    def test_thresholds_must_be_ordered(self) -> None:
        with mock.patch.dict(
            os.environ,
            _env(CRAG_UPPER_THRESHOLD="-0.9", CRAG_LOWER_THRESHOLD="0.9"),
            clear=False,
        ):
            with self.assertRaises(SettingsError):
                load_settings()

    def test_required_keys_are_enforced_when_requested(self) -> None:
        with mock.patch.dict(os.environ, _env(), clear=False):
            with self.assertRaises(SettingsError):
                load_settings(require_keys=True)

    def test_embedding_key_falls_back_to_the_chat_key(self) -> None:
        with mock.patch.dict(
            os.environ, _env(OPENAI_API_KEY="sk-test", EMBEDDING_API_KEY=""), clear=False
        ):
            settings = load_settings()
        self.assertEqual(settings.embedding_api_key, "sk-test")

    def test_corpus_directory_and_collection_names_are_read(self) -> None:
        with mock.patch.dict(
            os.environ,
            _env(
                CORPUS_DIR=r"D:\corpus\markdown",
                CORPUS_VERSION="2026.12.16-2",
                COLLECTION_NAME="legacy_kb",
                STANDARDS_FULL_COLLECTION="std_full",
                AMENDMENTS_COLLECTION="amend",
                CATALOG_COLLECTION="cat",
                AUX_COLLECTION="legacy_aux",
            ),
            clear=False,
        ):
            settings = load_settings()
        self.assertEqual(settings.corpus_dir, r"D:\corpus\markdown")
        self.assertEqual(settings.corpus_version, "2026.12.16-2")
        self.assertEqual(settings.standards_full_collection, "std_full")
        self.assertEqual(settings.amendments_collection, "amend")
        self.assertEqual(settings.catalog_collection, "cat")
        self.assertEqual(settings.aux_collection, "legacy_aux")

    def test_duplicate_collection_names_are_rejected(self) -> None:
        with mock.patch.dict(
            os.environ,
            _env(STANDARDS_FULL_COLLECTION="rail_crag"),
            clear=False,
        ):
            with self.assertRaises(SettingsError):
                load_settings()

    def test_invalid_reranker_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, _env(RERANKER="fuzzy"), clear=False):
            with self.assertRaises(SettingsError):
                load_settings()

    def test_phase3_switches_are_read(self) -> None:
        with mock.patch.dict(
            os.environ,
            _env(
                EMBEDDING_DEVICE="cuda:0",
                EMBEDDING_BATCH_SIZE="16",
                EMBEDDING_CACHE_DIR="cache-dir",
                CONTEXTUAL_CHUNK="1",
                RERANKER="bge",
                RERANKER_MODEL="BAAI/bge-reranker-base",
                RERANKER_DEVICE="cpu",
                QUERY_EXPANSION="0",
            ),
            clear=False,
        ):
            settings = load_settings()
        self.assertEqual(settings.embedding_device, "cuda:0")
        self.assertEqual(settings.embedding_batch_size, 16)
        self.assertEqual(settings.embedding_cache_dir, "cache-dir")
        self.assertTrue(settings.contextual_chunk)
        self.assertEqual(settings.reranker, "bge")
        self.assertEqual(settings.reranker_model, "BAAI/bge-reranker-base")
        self.assertEqual(settings.reranker_device, "cpu")
        self.assertFalse(settings.query_expansion)


if __name__ == "__main__":
    unittest.main()
