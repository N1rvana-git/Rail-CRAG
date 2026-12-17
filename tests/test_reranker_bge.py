"""Offline tests for the Phase-3 cross-encoder reranker and its fallback."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from src.rag import reranker as reranker_module
from src.rag.reranker import (
    BgeReranker,
    HeuristicReranker,
    build_reranker,
)
from src.rag.retriever import HybridRetriever
from src.rag.store import ChunkRecord
from tests.support import FakeStore, make_settings


class _FakeCrossEncoder:
    def __init__(self, scores) -> None:
        self.scores = list(scores)
        self.calls: list[tuple[list[tuple[str, str]], dict]] = []

    def predict(self, pairs, **kwargs):
        self.calls.append((list(pairs), dict(kwargs)))
        return np.asarray(self.scores[: len(pairs)], dtype=float)


def _candidates():
    return [
        {"id": "a", "content": "正文A", "path": "1 总则", "score": 0.9},
        {"id": "b", "content": "正文B", "path": "2 术语", "score": 0.8},
        {"id": "c", "content": "正文C", "path": "3 要求", "score": 0.7},
    ]


class BgeRerankerTests(unittest.TestCase):
    def test_orders_candidates_by_cross_encoder_score(self) -> None:
        encoder = _FakeCrossEncoder([0.1, 0.9, -0.2])
        reranker = BgeReranker(model="BAAI/bge-reranker-base", encoder=encoder, quiet=True)
        ranked = reranker.rerank("查询", _candidates(), top_k=3)
        self.assertEqual([item["id"] for item in ranked], ["b", "a", "c"])
        self.assertEqual([item["rerank_score"] for item in ranked], [0.9, 0.1, -0.2])
        self.assertEqual(ranked[0]["reranker"], "bge")

    def test_pairs_include_query_and_path_plus_content(self) -> None:
        encoder = _FakeCrossEncoder([0.1, 0.2, 0.3])
        reranker = BgeReranker(model="BAAI/bge-reranker-base", encoder=encoder, quiet=True)
        reranker.rerank("查询", _candidates(), top_k=3)
        pairs, kwargs = encoder.calls[0]
        self.assertEqual(pairs[0], ("查询", "1 总则\n正文A"))
        self.assertEqual(kwargs["batch_size"], 16)
        self.assertFalse(kwargs["show_progress_bar"])

    def test_empty_candidates_do_not_invoke_the_model(self) -> None:
        encoder = _FakeCrossEncoder([])
        reranker = BgeReranker(model="BAAI/bge-reranker-base", encoder=encoder, quiet=True)
        self.assertEqual(reranker.rerank("查询", [], top_k=3), [])
        self.assertEqual(encoder.calls, [])

    def test_negative_scores_are_preserved_for_the_retriever(self) -> None:
        encoder = _FakeCrossEncoder([-2.0, -1.0, -3.0])
        reranker = BgeReranker(model="BAAI/bge-reranker-base", encoder=encoder, quiet=True)
        ranked = reranker.rerank("查询", _candidates(), top_k=2)
        self.assertEqual([item["id"] for item in ranked], ["b", "a"])
        self.assertEqual([item["rerank_score"] for item in ranked], [-1.0, -2.0])

    def test_model_id_is_exposed(self) -> None:
        encoder = _FakeCrossEncoder([0.1])
        reranker = BgeReranker(
            model="BAAI/bge-reranker-v2-m3", encoder=encoder, quiet=True
        )
        self.assertEqual(reranker.model, "BAAI/bge-reranker-v2-m3")
        self.assertEqual(reranker.name, "bge")


class BuildRerankerTests(unittest.TestCase):
    def test_heuristic_is_the_default(self) -> None:
        reranker = build_reranker(make_settings(reranker="heuristic"))
        self.assertIsInstance(reranker, HeuristicReranker)
        self.assertEqual(reranker.name, "heuristic")

    def test_bge_setting_passes_model_and_device(self) -> None:
        sentinel = object()
        settings = make_settings(
            reranker="bge",
            reranker_model="BAAI/bge-reranker-base",
            reranker_device="cpu",
        )
        with mock.patch.object(
            reranker_module, "BgeReranker", return_value=sentinel
        ) as factory:
            reranker = build_reranker(settings)
        self.assertIs(reranker, sentinel)
        factory.assert_called_once_with(
            model="BAAI/bge-reranker-base", device="cpu"
        )

    def test_model_load_failure_falls_back_to_heuristic(self) -> None:
        settings = make_settings(reranker="bge")
        with mock.patch.object(
            reranker_module, "BgeReranker", side_effect=RuntimeError("no model")
        ):
            reranker = build_reranker(settings)
        self.assertIsInstance(reranker, HeuristicReranker)


class RerankerScoreNormalizationTests(unittest.TestCase):
    def test_retriever_min_max_normalises_negative_scores(self) -> None:
        class _ReverseReranker:
            name = "fake"

            def rerank(self, query, candidates, *, top_k):
                ranked = []
                ordered = sorted(candidates, key=lambda candidate: candidate["id"])
                for index, item in enumerate(ordered):
                    enriched = dict(item)
                    enriched["rerank_score"] = -10.0 + (len(ordered) - 1 - index)
                    enriched["reranker"] = self.name
                    ranked.append(enriched)
                return ranked[:top_k]

        chunks = [
            ChunkRecord("a", "甲", {"standard_no": "GB/T 9999-2020"}),
            ChunkRecord("b", "乙", {"standard_no": "GB/T 9999-2020"}),
            ChunkRecord("c", "丙", {"standard_no": "GB/T 9999-2020"}),
        ]
        retriever = HybridRetriever(
            FakeStore(chunks, vector_order=["a", "b", "c"]),
            candidate_pool=3,
            default_rerank=True,
            reranker=_ReverseReranker(),
        )
        results = retriever.retrieve("查询", top_k=3, mode="hybrid", rerank=True)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["score"], 0.99)
        self.assertEqual(results[-1]["score"], 0.0)
        self.assertTrue(all(0.0 <= item["score"] <= 0.99 for item in results))


if __name__ == "__main__":
    unittest.main()
