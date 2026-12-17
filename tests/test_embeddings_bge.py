"""Offline tests for the BGE embedding backend and vector cache."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.config import load_settings
from src.rag.embeddings import (
    BGE_QUERY_INSTRUCTION,
    BgeEmbeddingFunction,
    EmbeddingCache,
    build_embedding_function,
    cache_model_slug,
    describe_embedding,
    embed_documents_with_cache,
)
from tests.support import make_settings


class _FakeEncoder:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[tuple[list[str], dict]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), dict(kwargs)))
        rows = []
        for text in texts:
            vector = np.zeros(self.dim, dtype=float)
            for index, char in enumerate(text):
                vector[(ord(char) + index) % self.dim] += 1.0
            norm = float(np.linalg.norm(vector)) or 1.0
            rows.append(vector / norm)
        return np.vstack(rows) if rows else np.zeros((0, self.dim))


class BgeFunctionTests(unittest.TestCase):
    def _function(self, encoder: _FakeEncoder | None = None, **overrides):
        encoder = encoder or _FakeEncoder()
        options = {
            "model": "BAAI/bge-small-zh-v1.5",
            "encoder": encoder,
            "quiet": True,
        }
        options.update(overrides)
        return BgeEmbeddingFunction(**options), encoder

    def test_documents_are_embedded_without_instruction(self) -> None:
        function, encoder = self._function()
        function.embed_documents(["标准轨距铁路"])
        self.assertEqual(encoder.calls[0][0], ["标准轨距铁路"])

    def test_queries_receive_the_bge_instruction(self) -> None:
        function, encoder = self._function()
        function.embed_query(["最小曲线半径"])
        self.assertEqual(
            encoder.calls[0][0],
            [f"{BGE_QUERY_INSTRUCTION}最小曲线半径"],
        )

    def test_name_reports_the_model_id(self) -> None:
        function, _encoder = self._function()
        self.assertEqual(function.name(), "bge:BAAI/bge-small-zh-v1.5")

    def test_dimension_is_inferred_from_the_encoder(self) -> None:
        function, _encoder = self._function(_FakeEncoder(dim=12))
        self.assertEqual(function.dim, 12)
        self.assertTrue(function.is_semantic)

    def test_declared_dimension_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._function(declared_dim=7)[0]

    def test_explicit_dims_are_a_fallback_for_fake_encoders(self) -> None:
        encoder = _FakeEncoder(dim=0)
        function = BgeEmbeddingFunction(
            model="BAAI/bge-small-zh-v1.5",
            encoder=encoder,
            dims=4,
            quiet=True,
        )
        self.assertEqual(function.dim, 4)

    def test_build_backend_uses_fake_encoder_and_reports_semantic(self) -> None:
        fake = _FakeEncoder()
        settings = make_settings(
            embedding_backend="bge",
            embedding_model="BAAI/bge-small-zh-v1.5",
        )
        with mock.patch(
            "src.rag.embeddings.ensure_model_dir", return_value=Path("fake-model")
        ), mock.patch(
            "src.rag.embeddings._load_sentence_transformer", return_value=fake
        ):
            function = build_embedding_function(settings, quiet=True)
        metadata = describe_embedding(function)
        self.assertEqual(metadata["backend"], "bge:BAAI/bge-small-zh-v1.5")
        self.assertTrue(metadata["semantic"])

    def test_settings_default_to_bge_small_for_the_bge_backend(self) -> None:
        with mock.patch.dict(os.environ, {"EMBEDDING_BACKEND": "bge"}, clear=True):
            settings = load_settings(require_keys=False)
        self.assertEqual(settings.embedding_model, "BAAI/bge-small-zh-v1.5")
        self.assertEqual(settings.embedding_device, "cpu")
        self.assertEqual(settings.embedding_batch_size, 32)

    def test_cache_model_slug_is_filesystem_safe(self) -> None:
        function, _encoder = self._function()
        self.assertEqual(cache_model_slug(function), "bge-small-zh-v1.5")


class EmbeddingCacheTests(unittest.TestCase):
    def test_cache_round_trip_is_aligned_by_chunk_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = EmbeddingCache(directory, "2026.12.16-1")
            cache.put(["b", "a"], [[2.0, 2.0], [1.0, 1.0]])
            cache.save()
            reloaded = EmbeddingCache(directory, "2026.12.16-1")
            self.assertEqual(reloaded.lookup("a"), [1.0, 1.0])
            self.assertEqual(reloaded.lookup("b"), [2.0, 2.0])
            self.assertIsNone(reloaded.lookup("missing"))
            self.assertTrue(reloaded.vectors_path.exists())
            self.assertTrue(reloaded.ids_path.exists())

    def test_semantic_embeddings_are_reused_from_cache(self) -> None:
        encoder = _FakeEncoder()
        function = BgeEmbeddingFunction(
            model="BAAI/bge-small-zh-v1.5", encoder=encoder, quiet=True
        )
        with tempfile.TemporaryDirectory() as directory:
            first = embed_documents_with_cache(
                function,
                ["文本一", "文本二"],
                ["id1", "id2"],
                ["v1", "v1"],
                cache_root=directory,
                contextual=False,
            )
            calls_after_first = len(encoder.calls)
            second = embed_documents_with_cache(
                function,
                ["文本一", "文本二"],
                ["id1", "id2"],
                ["v1", "v1"],
                cache_root=directory,
                contextual=False,
            )
            self.assertEqual(calls_after_first, 1)
            self.assertEqual(len(encoder.calls), calls_after_first)
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second):
                self.assertTrue(np.allclose(left, right, atol=1e-6))
            self.assertTrue(
                (Path(directory) / "bge-small-zh-v1.5" / "v1.npy").exists()
            )

    def test_contextual_variant_uses_a_separate_cache_subdirectory(self) -> None:
        encoder = _FakeEncoder()
        function = BgeEmbeddingFunction(
            model="BAAI/bge-small-zh-v1.5", encoder=encoder, quiet=True
        )
        with tempfile.TemporaryDirectory() as directory:
            embed_documents_with_cache(
                function,
                ["文本"],
                ["id1"],
                ["v1"],
                cache_root=directory,
                contextual=False,
            )
            embed_documents_with_cache(
                function,
                ["前缀\n文本"],
                ["id2"],
                ["v1"],
                cache_root=directory,
                contextual=True,
            )
            root = Path(directory) / "bge-small-zh-v1.5"
            self.assertTrue((root / "v1.npy").exists())
            self.assertTrue((root / "contextual" / "v1.npy").exists())


if __name__ == "__main__":
    unittest.main()
