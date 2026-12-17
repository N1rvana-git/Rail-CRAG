"""Phase 5 T4: FastAPI /ask tests with a fixed fake LLM (no real API calls)."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main as app_main
from src.components.generator import AnswerGenerator
from tests.support import make_settings

ANSWER = """【结论】限值为 10 mm。
【依据】[1] GB/T 9999-2020 第6.1条（第3页）：「6.1 限值为 10 mm。」
【适用条件】见引用条款
【版本状态】现行｜2021-01-01 实施｜代替 无
【未覆盖】无"""

EVIDENCE = {
    "id": "fake-1",
    "content": "6.1 限值为 10 mm。",
    "path": "GB/T 9999-2020 > 6 > 6.1",
    "source": "GB-T9999-2020.md",
    "metadata": {
        "standard_no": "GB/T 9999-2020",
        "title": "示例标准",
        "clause": "6.1",
        "page_start": 3,
        "source_file": "markdown/GB-T9999-2020.md",
        "source": "GB-T9999-2020.md",
        "chunk_type": "text",
        "doc_kind": "standard",
        "status": "现行",
    },
    "score": 0.9,
}

NO_CLAUSE_EVIDENCE = {
    **EVIDENCE,
    "id": "fake-2",
    "content": "无条款正文。",
    "path": "",
    "metadata": {
        "standard_no": "GB/T 9999-2020",
        "title": "示例标准",
        "clause": "",
        "page_start": 3,
        "source_file": "markdown/GB-T9999-2020.md",
        "source": "GB-T9999-2020.md",
        "chunk_type": "text",
        "doc_kind": "standard",
        "path": "",
        "status": "现行",
    },
}


class FakeRetriever:
    def __init__(self, results: list[dict]) -> None:
        self._results = results

    def retrieve(self, query: str, *, top_k: int = 5, mode=None, rerank=None) -> list[dict]:
        return [dict(item) for item in self._results[:top_k]]


class FakeGenerator(AnswerGenerator):
    """AnswerGenerator whose LLM call is replaced by a fixed answer."""

    def __init__(self, settings, fixed_answer: str) -> None:
        super().__init__(settings)
        self._fixed_answer = fixed_answer

    def generate(self, question, context, *, evidence=None, retry=False) -> str:
        self.last_usage = {}
        self.last_error = None
        self.last_used_llm = True
        self.last_prompt_hash = "fake-llm"
        self.usage_totals["calls"] += 1
        return self._fixed_answer


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = make_settings()
        self.runtime = app_main.Runtime(
            settings=self.settings,
            store=None,
            retriever=FakeRetriever([EVIDENCE]),
            generator=FakeGenerator(self.settings, ANSWER),
        )
        patcher = patch.object(app_main, "_runtime", self.runtime)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app_main.app)

    def test_ask_answer_path(self) -> None:
        response = self.client.post("/ask", json={"question": "限值是多少？"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["refused"])
        self.assertIn("10 mm", payload["answer"])
        self.assertEqual(
            payload["citations"],
            [
                {
                    "standard_no": "GB/T 9999-2020",
                    "clause": "6.1",
                    "page": 3,
                    "source_file": "markdown/GB-T9999-2020.md",
                }
            ],
        )
        self.assertIn("现行", payload["version_status"])
        self.assertGreaterEqual(payload["latency_ms"], 0.0)

    def test_ask_refusal_path(self) -> None:
        self.runtime.retriever = FakeRetriever([NO_CLAUSE_EVIDENCE])
        response = self.client.post("/ask", json={"question": "无法回答的问题"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["refused"])
        self.assertIn("抱歉，现行语料中无法确认该问题", payload["answer"])
        self.assertEqual(payload["citations"], [])

    def test_ask_rejects_invalid_input(self) -> None:
        self.assertEqual(self.client.post("/ask", json={}).status_code, 422)
        self.assertEqual(self.client.post("/ask", json={"question": ""}).status_code, 422)
        self.assertEqual(
            self.client.post("/ask", json={"question": "   "}).status_code, 422
        )

    def test_standards_endpoint(self) -> None:
        response = self.client.get("/standards/GB%20146.1-2020")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["standard_no"], "GB 146.1-2020")
        self.assertEqual(payload["title"], "标准轨距铁路限界 第1部分：机车车辆限界")
        self.assertEqual(
            self.client.get("/standards/GB%2FT%209999-9999").status_code, 404
        )

    def test_health_shape(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        for key in ("index_exists", "chunks", "embedding_backend", "model_ready"):
            self.assertIn(key, payload)


if __name__ == "__main__":
    unittest.main()
