"""Offline tests for the Phase-2 answer contract and citation checker."""
from __future__ import annotations

import unittest

from src.components.citation_check import (
    check,
    check_citation_references,
    decide,
    extract_citations,
    extract_claims,
    has_clause_or_table_evidence,
    validate_answer,
)
from src.components.generator import AnswerGenerator
from tests.support import make_settings


def _answer(conclusion: str, evidence: str = "无", applicability: str = "见引用条款") -> str:
    return (
        f"【结论】{conclusion}\n"
        f"【依据】\n{evidence}\n"
        f"【适用条件】{applicability}\n"
        "【版本状态】现行｜2021-10-01 实施｜代替 无\n"
        "【未覆盖】无"
    )


class ExtractClaimsTests(unittest.TestCase):
    def test_extracts_number_and_unit(self) -> None:
        claims = extract_claims(_answer("轨头宽度为±0.5 mm。"))
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].number, "0.5")
        self.assertEqual(claims[0].unit, "mm")

    def test_extracts_plus_minus(self) -> None:
        claims = extract_claims(_answer("允许偏差为±0.6 mm。"))
        self.assertEqual(claims[0].comparator, "±")

    def test_extracts_upper_bound_comparator(self) -> None:
        claims = extract_claims(_answer("W值不得超过2.75。"))
        self.assertEqual(claims[0].number, "2.75")
        self.assertEqual(claims[0].comparator, "≤")

    def test_extracts_lower_bound_comparator(self) -> None:
        claims = extract_claims(_answer("抗拉强度不小于980 N/mm²。"))
        self.assertEqual(claims[0].comparator, "≥")
        self.assertEqual(claims[0].unit, "n/mm2")

    def test_extracts_symbol_comparator(self) -> None:
        claims = extract_claims(_answer("限值为≤0.4 mm。"))
        self.assertEqual(claims[0].comparator, "≤")

    def test_extracts_chinese_comparator_phrase(self) -> None:
        claims = extract_claims(_answer("间隙不大于2.5 mm。"))
        self.assertEqual(claims[0].comparator, "≤")
        self.assertEqual(claims[0].unit, "mm")

    def test_extracts_range(self) -> None:
        claims = extract_claims(_answer("示值误差为0～4.0 mm。"))
        self.assertEqual(claims[0].number, "0～4.0")
        self.assertEqual(claims[0].unit, "mm")

    def test_extracts_percent(self) -> None:
        claims = extract_claims(_answer("断丝比例不超过0.5%。"))
        self.assertEqual(claims[0].number, "0.5")
        self.assertEqual(claims[0].unit, "%")

    def test_extracts_per_mille(self) -> None:
        claims = extract_claims(_answer("坡度应小于1‰。"))
        self.assertEqual(claims[0].number, "1")
        self.assertEqual(claims[0].unit, "‰")

    def test_extracts_compound_unit(self) -> None:
        claims = extract_claims(_answer("平直度要求≤0.6 mm/1.5 m。"))
        self.assertEqual(claims[0].unit, "mm/1.5m")

    def test_ignores_standard_number(self) -> None:
        claims = extract_claims(_answer("GB/T 2585-2021 的轨头宽度为±0.5 mm。"))
        self.assertEqual([claim.number for claim in claims], ["0.5"])

    def test_ignores_clause_reference(self) -> None:
        claims = extract_claims(_answer("第6.1.2条规定轨头宽度为±0.5 mm。"))
        self.assertEqual([claim.number for claim in claims], ["0.5"])

    def test_ignores_date(self) -> None:
        claims = extract_claims(_answer("2021-10-01 实施，轨头宽度为±0.5 mm。"))
        self.assertEqual([claim.number for claim in claims], ["0.5"])

    def test_ignores_evidence_quote(self) -> None:
        answer = _answer(
            "轨头宽度为±0.5 mm。",
            evidence="[1] GB/T 2585-2021 第6.1.2条（第6页）：「轨头宽度±0.9 mm」",
        )
        claims = extract_claims(answer)
        self.assertEqual([claim.number for claim in claims], ["0.5"])

    def test_ignores_applicability_section(self) -> None:
        claims = extract_claims(
            _answer("轨头宽度为±0.5 mm。", applicability="运营速度200 km/h以下")
        )
        self.assertEqual([claim.number for claim in claims], ["0.5"])

    def test_without_sections_extracts_whole_text(self) -> None:
        claims = extract_claims("允许偏差为±0.5 mm。")
        self.assertEqual(claims[0].number, "0.5")

    def test_chinese_unit_normalized(self) -> None:
        claims = extract_claims(_answer("轨头宽度为±0.5 毫米。"))
        self.assertEqual(claims[0].unit, "mm")

    def test_thousands_separator_removed(self) -> None:
        claims = extract_claims(_answer("轨距为1 435 mm。"))
        self.assertEqual(claims[0].number, "1435")

    def test_deduplicates_identical_claims(self) -> None:
        claims = extract_claims(_answer("0.5 mm，且仍为0.5 mm。"))
        self.assertEqual(len(claims), 1)

    def test_multiple_claims_keep_order(self) -> None:
        claims = extract_claims(_answer("轨头宽度为±0.5 mm，钢轨高度为±0.6 mm。"))
        self.assertEqual([claim.number for claim in claims], ["0.5", "0.6"])

    def test_unitless_table_value(self) -> None:
        claims = extract_claims(_answer("W值为2.75。"))
        self.assertEqual(claims[0].number, "2.75")
        self.assertEqual(claims[0].unit, "")


class CheckTests(unittest.TestCase):
    def _claims(self, text: str):
        return extract_claims(_answer(text))

    def test_correct_claim_passes(self) -> None:
        result = check(self._claims("轨头宽度为±0.5 mm。"), ["轨头宽度±0.5 mm"])
        self.assertTrue(result.passed)

    def test_changed_number_fails(self) -> None:
        result = check(self._claims("轨头宽度为±0.6 mm。"), ["轨头宽度±0.5 mm"])
        self.assertFalse(result.passed)
        self.assertTrue(result.reasons)

    def test_changed_unit_fails(self) -> None:
        result = check(self._claims("轨头宽度为±0.5 mm。"), ["轨头宽度±0.5 cm"])
        self.assertFalse(result.passed)

    def test_changed_comparator_fails(self) -> None:
        result = check(self._claims("限值为≤0.5 mm。"), ["限值为≥0.5 mm"])
        self.assertFalse(result.passed)

    def test_wrong_standard_chunk_fails(self) -> None:
        result = check(
            self._claims("轨头宽度为±0.5 mm。"),
            [{"content": "机车车辆限界 3 400 mm", "metadata": {"standard_no": "GB 146.1-2020"}}],
        )
        self.assertFalse(result.passed)

    def test_table_cell_value_passes(self) -> None:
        result = check(
            self._claims("桥梁全长允许偏差为±20 mm。"),
            ["桥梁全长 | 质量要求—L>16 m | ±20 mm"],
        )
        self.assertTrue(result.passed)

    def test_range_claim_passes(self) -> None:
        result = check(
            self._claims("示值误差为0～4.0 mm。"),
            ["距轨面高350 mm以上部分垂向尺寸 | 最大允许误差 | 0～4.0 mm"],
        )
        self.assertTrue(result.passed)

    def test_missing_cited_chunks_fails(self) -> None:
        result = check(self._claims("轨头宽度为±0.5 mm。"), [])
        self.assertFalse(result.passed)
        self.assertEqual(result.cited_count, 0)

    def test_multiple_claims_partial_failure(self) -> None:
        result = check(
            self._claims("轨头宽度为±0.5 mm，钢轨高度为±0.6 mm。"),
            ["轨头宽度±0.5 mm"],
        )
        self.assertFalse(result.passed)
        self.assertEqual(len(result.unsupported), 1)

    def test_chinese_comparator_evidence_normalized(self) -> None:
        result = check(self._claims("间隙不大于2.5 mm。"), ["间隙不大于2.5 mm"])
        self.assertTrue(result.passed)

    def test_negative_claim_fails(self) -> None:
        result = check(self._claims("疲劳限值为0.65。"), ["硬度的变化范围不大于30 HBW"])
        self.assertFalse(result.passed)

    def test_unit_must_be_an_independent_token(self) -> None:
        result = check(self._claims("允许值为≤0.65 m。"), ["≤0.65；160 km/h"])
        self.assertFalse(result.passed)
        self.assertTrue(any("unit" in reason for reason in result.reasons))

    def test_number_must_not_be_a_substring(self) -> None:
        result = check(self._claims("允许值为0.65。"), ["限值为10.65。"])
        self.assertFalse(result.passed)
        self.assertTrue(any("number" in reason for reason in result.reasons))

    def test_unit_from_table_cell_metadata_is_allowed(self) -> None:
        result = check(
            self._claims("允许值为0.65 mm。"),
            [
                {
                    "content": "0.65",
                    "metadata": {"unit": "mm", "table_no": "表1"},
                }
            ],
        )
        self.assertTrue(result.passed)

    def test_unitless_claim_matches_plain_limit(self) -> None:
        result = check(self._claims("允许值为0.65。"), ["限值为≤0.65。"])
        self.assertTrue(result.passed)

    def test_negative_comparator_phrases_are_normalized_in_evidence(self) -> None:
        self.assertTrue(
            check(
                self._claims("各叶板之间的间隙不应大于5 mm。"),
                ["各叶板之间的间隙不应大于 5 mm"],
            ).passed
        )
        self.assertTrue(
            check(
                self._claims("各下部规之间的距离不应小于4 m。"),
                ["各下部规之间的距离不应小于 4 m。"],
            ).passed
        )

    def test_multi_dot_classification_number_is_one_claim(self) -> None:
        result = check(
            self._claims("ICS 分类号为77.140.60。"), ["ICS 77.140.60"]
        )
        self.assertTrue(result.passed)
        self.assertEqual([claim.number for claim in self._claims("分类号为77.140.60。")], ["77.140.60"])


class DecideTests(unittest.TestCase):
    def test_accept_when_supported(self) -> None:
        result = check(extract_claims(_answer("轨头宽度±0.5 mm。")), ["轨头宽度±0.5 mm"])
        self.assertEqual(decide(result, {"has_clause_or_table": True, "attempt": 0}), "accept")

    def test_retry_once_when_unsupported(self) -> None:
        result = check(extract_claims(_answer("轨头宽度±0.6 mm。")), ["轨头宽度±0.5 mm"])
        self.assertEqual(decide(result, {"has_clause_or_table": True, "attempt": 0}), "retry")

    def test_refuse_after_retry(self) -> None:
        result = check(extract_claims(_answer("轨头宽度±0.6 mm。")), ["轨头宽度±0.5 mm"])
        self.assertEqual(decide(result, {"has_clause_or_table": True, "attempt": 1}), "refuse")

    def test_refuse_without_clause_or_table(self) -> None:
        result = check(extract_claims(_answer("轨头宽度±0.5 mm。")), ["轨头宽度±0.5 mm"])
        self.assertEqual(
            decide(result, {"has_clause_or_table": False, "attempt": 0}), "refuse"
        )

    def test_citation_extraction_preserves_first_order(self) -> None:
        self.assertEqual(extract_citations("【依据】[2] a；[1] b；[2] c"), [2, 1])

    def test_clause_evidence_detected(self) -> None:
        self.assertTrue(
            has_clause_or_table_evidence(
                [{"content": "x", "metadata": {"clause": "6.1.2"}}]
            )
        )

    def test_table_evidence_detected(self) -> None:
        self.assertTrue(
            has_clause_or_table_evidence(
                [{"content": "x", "metadata": {"chunk_type": "table"}}]
            )
        )

    def test_cover_evidence_detected(self) -> None:
        self.assertTrue(
            has_clause_or_table_evidence(
                [{"content": "x", "metadata": {"chunk_type": "cover"}}]
            )
        )

    def test_path_clause_evidence_detected(self) -> None:
        self.assertTrue(
            has_clause_or_table_evidence(
                [{"content": "x", "metadata": {"path": "规范 > 2.1 线路"}}]
            )
        )

    def test_plain_catalog_is_not_structured_evidence(self) -> None:
        self.assertFalse(
            has_clause_or_table_evidence(
                [{"content": "1 TB 10001-2016 铁路路基设计规范", "metadata": {}}]
            )
        )


class CitationReferenceTests(unittest.TestCase):
    def test_citation_reference_matches_chunk(self) -> None:
        answer = (
            "【依据】\n[1] GB/T 2585-2021 第6.1.2条（第6页）：「轨头宽度±0.5 mm」"
        )
        chunks = [
            {
                "content": "轨头宽度±0.5 mm",
                "metadata": {
                    "standard_no": "GB/T 2585-2021",
                    "clause": "6.1.2",
                    "page_start": 6,
                },
            }
        ]
        self.assertTrue(check_citation_references(answer, chunks).passed)

    def test_wrong_standard_citation_is_rejected(self) -> None:
        answer = "【依据】\n[1] GB 146.1-2020 第3.1条（第3页）：「轨头宽度±0.5 mm」"
        chunks = [
            {
                "content": "轨头宽度±0.5 mm",
                "metadata": {
                    "standard_no": "GB/T 2585-2021",
                    "clause": "6.1.2",
                    "page_start": 6,
                },
            }
        ]
        result = check_citation_references(answer, chunks)
        self.assertFalse(result.passed)
        self.assertTrue(any("chunk standard" in reason for reason in result.reasons))

    def test_citation_page_mismatch_is_rejected(self) -> None:
        answer = "【依据】\n[1] GB/T 2585-2021 第6.1.2条（第9页）：「轨头宽度±0.5 mm」"
        chunks = [
            {
                "content": "轨头宽度±0.5 mm",
                "metadata": {
                    "standard_no": "GB/T 2585-2021",
                    "clause": "6.1.2",
                    "page_start": 6,
                },
            }
        ]
        result = check_citation_references(answer, chunks)
        self.assertFalse(result.passed)
        self.assertTrue(any("chunk page" in reason for reason in result.reasons))

    def test_citation_id_out_of_range_is_rejected(self) -> None:
        result = check_citation_references(
            "[2] GB/T 2585-2021 第6.1.2条（第6页）", []
        )
        self.assertFalse(result.passed)

    def test_validate_answer_resolves_sparse_out_of_order_citation(self) -> None:
        answer = _answer(
            "无额外数字结论。",
            evidence="[2] GB/T 5599-2019 第10.2.2条（第11页）：「计算统计评定值」",
        )
        chunks = [
            {
                "content": "无关",
                "metadata": {
                    "standard_no": "GB/T 5599-2019",
                    "clause": "10.2.1",
                    "page_start": 11,
                },
            },
            {
                "content": "计算统计评定值",
                "metadata": {
                    "standard_no": "GB/T 5599-2019",
                    "clause": "10.2.2",
                    "page_start": 11,
                },
            },
        ]
        result = validate_answer(answer, chunks)
        self.assertTrue(result["passed"], result["reasons"])


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self.content)


class _FakeChat:
    def __init__(self, content: str) -> None:
        self.completions = _FakeCompletions(content)


class _FakeClient:
    def __init__(self, content: str) -> None:
        self.chat = _FakeChat(content)


class GeneratorContractTests(unittest.TestCase):
    EVIDENCE = [
        {
            "content": "轨头宽度（WH）±0.5 mm",
            "metadata": {
                "standard_no": "GB/T 2585-2021",
                "clause": "6.1.2",
                "page_start": 6,
                "chunk_type": "text",
            },
        }
    ]

    def test_fake_response_contract_round_trip(self) -> None:
        fake = (
            "【结论】轨头宽度允许偏差为±0.5 mm。\n"
            "【依据】\n[1] GB/T 2585-2021 第6.1.2条（第6页）：「轨头宽度（WH）±0.5 mm」\n"
            "【适用条件】运营速度200 km/h以下\n"
            "【版本状态】现行｜2021-10-01 实施｜代替 GB/T 2585-2007\n"
            "【未覆盖】无"
        )
        generator = AnswerGenerator(make_settings())
        generator._client = _FakeClient(fake)
        answer = generator.generate(
            "轨头宽度允许偏差是多少？", "ctx", evidence=self.EVIDENCE
        )
        self.assertEqual(answer, fake)
        claims = extract_claims(answer)
        result = check(claims, self.EVIDENCE)
        self.assertTrue(result.passed)
        self.assertEqual(decide(result, {"has_clause_or_table": True, "attempt": 0}), "accept")
        self.assertTrue(generator._client.chat.completions.calls)

    def test_fake_response_with_changed_number_is_rejected(self) -> None:
        fake = (
            "【结论】轨头宽度允许偏差为±0.6 mm。\n"
            "【依据】\n[1] GB/T 2585-2021 第6.1.2条（第6页）：「轨头宽度（WH）±0.5 mm」\n"
            "【适用条件】运营速度200 km/h以下\n"
            "【版本状态】现行｜2021-10-01 实施｜代替 GB/T 2585-2007\n"
            "【未覆盖】无"
        )
        generator = AnswerGenerator(make_settings())
        generator._client = _FakeClient(fake)
        answer = generator.generate("轨头宽度是多少？", "ctx", evidence=self.EVIDENCE)
        result = check(extract_claims(answer), self.EVIDENCE)
        self.assertFalse(result.passed)
        self.assertEqual(decide(result, {"has_clause_or_table": True, "attempt": 0}), "retry")

    def test_offline_generator_emits_five_sections_and_citations(self) -> None:
        generator = AnswerGenerator(make_settings())
        answer = generator.generate("轨头宽度是多少？", "ctx", evidence=self.EVIDENCE)
        for section in ("结论", "依据", "适用条件", "版本状态", "未覆盖"):
            self.assertIn(f"【{section}】", answer)
        self.assertIn("[1]", answer)
        result = check(extract_claims(answer), self.EVIDENCE)
        self.assertTrue(result.passed)

    def test_evidence_prompt_grounds_version_metadata(self) -> None:
        generator = AnswerGenerator(make_settings())
        prompt = generator._evidence_prompt(self.EVIDENCE)
        self.assertIn("版本状态：现行｜2021-10-01 实施｜代替 GB/T 2585-2007", prompt)

    def test_refusal_template_has_required_structure(self) -> None:
        generator = AnswerGenerator(make_settings())
        answer = generator.refusal("TB 99999-2024 是什么？")
        for section in ("结论", "依据", "适用条件", "版本状态", "未覆盖"):
            self.assertIn(f"【{section}】", answer)
        self.assertIn("本语料未收录", answer)


if __name__ == "__main__":
    unittest.main()
