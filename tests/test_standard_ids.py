"""Tests for canonical standard identifiers (T3)."""
from __future__ import annotations

import unittest

from src.rag.standard_ids import KNOWN_STANDARDS, expand, normalize, same_family


class NormalizeTests(unittest.TestCase):
    """GB/T, GB, TB and TB/T spelling variants."""

    def test_compact_gb_t_number(self) -> None:
        self.assertEqual(normalize("GB5599"), "GB/T 5599-2019")

    def test_gbt_yearless(self) -> None:
        self.assertEqual(normalize("GB/T 5599"), "GB/T 5599-2019")

    def test_em_dash(self) -> None:
        self.assertEqual(normalize("GB/T5599—2019"), "GB/T 5599-2019")

    def test_lowercase(self) -> None:
        self.assertEqual(normalize("gb/t 5599-2019"), "GB/T 5599-2019")

    def test_space_around_dash(self) -> None:
        self.assertEqual(normalize("GB/T 5599 - 2019"), "GB/T 5599-2019")

    def test_tb_without_type_slash(self) -> None:
        self.assertEqual(normalize("TB 10621"), "TB 10621-2014")

    def test_tbt_part(self) -> None:
        self.assertEqual(normalize("TB/T 2344.1-2020"), "TB/T 2344.1-2020")

    def test_eight_a_standard_ids(self) -> None:
        expected = [
            "GB 146.1-2020",
            "GB 146.2-2020",
            "GB/T 5599-2019",
            "GB/T 2585-2021",
            "GB/T 16904.1-2006",
            "GB/T 16904.2-2025",
            "GB/T 37330-2019",
            "GB/T 37439-2019",
        ]
        for standard_no in expected:
            with self.subTest(standard_no=standard_no):
                self.assertEqual(normalize(standard_no), standard_no)

    def test_family_corrects_gb_to_gbt(self) -> None:
        self.assertEqual(normalize("GB 5599"), "GB/T 5599-2019")

    def test_family_corrects_gbt_to_gb(self) -> None:
        self.assertEqual(normalize("GB/T 146.1"), "GB 146.1-2020")

    def test_chinese_parentheses_year(self) -> None:
        self.assertEqual(normalize("GB/T 5599（2019）"), "GB/T 5599-2019")

    def test_english_parentheses_year(self) -> None:
        self.assertEqual(normalize("GB/T 5599(2019)"), "GB/T 5599-2019")

    def test_fullwidth_characters(self) -> None:
        self.assertEqual(normalize("ＧＢ／Ｔ　５５９９—２０１９"), "GB/T 5599-2019")

    def test_extra_spaces(self) -> None:
        self.assertEqual(normalize("  GB / T   5599 - 2019  "), "GB/T 5599-2019")

    def test_part_without_year(self) -> None:
        self.assertEqual(normalize("GB/T 16904.2"), "GB/T 16904.2-2025")

    def test_history_gbt_12817(self) -> None:
        self.assertEqual(normalize("GB/T 12817"), "GB/T 12817-2021")

    def test_history_gbt_32357(self) -> None:
        self.assertEqual(normalize("GB/T 32357"), "GB/T 32357-2015")

    def test_history_gbt_32593(self) -> None:
        self.assertEqual(normalize("GB/T 32593"), "GB/T 32593-2016")

    def test_history_gbt_3317_abolished(self) -> None:
        self.assertNotEqual(normalize("GB/T 3317"), "GB/T 3317")
        self.assertEqual(normalize("GB/T 3317"), "GB/T 3317-2006")

    def test_history_tbt_3275(self) -> None:
        self.assertEqual(normalize("TB/T 3275"), "TB/T 3275-2018")

    def test_history_tbt_3027(self) -> None:
        self.assertEqual(normalize("TB/T 3027"), "TB/T 3027-2015")

    def test_history_tbt_3355(self) -> None:
        self.assertEqual(normalize("TB/T 3355"), "TB/T 3355-2023")

    def test_preserves_explicit_old_edition(self) -> None:
        self.assertEqual(normalize("GB/T 5599-1985"), "GB/T 5599-1985")

    def test_preserves_explicit_old_tb_edition(self) -> None:
        self.assertEqual(normalize("TB 10621-2009"), "TB 10621-2009")

    def test_unknown_with_explicit_year_is_syntactically_kept(self) -> None:
        self.assertEqual(normalize("GB/T 99999-2024"), "GB/T 99999-2024")

    def test_unknown_without_year_returns_none(self) -> None:
        self.assertIsNone(normalize("GB/T 99999"))

    def test_empty_input(self) -> None:
        self.assertIsNone(normalize(""))

    def test_whitespace_only(self) -> None:
        self.assertIsNone(normalize("   "))

    def test_none_input(self) -> None:
        self.assertIsNone(normalize(None))  # type: ignore[arg-type]

    def test_letters_only(self) -> None:
        self.assertIsNone(normalize("GB/T abc"))

    def test_missing_number(self) -> None:
        self.assertIsNone(normalize("GB/T"))

    def test_bad_year(self) -> None:
        self.assertIsNone(normalize("GB/T 5599-19"))

    def test_five_digit_year(self) -> None:
        self.assertIsNone(normalize("GB/T 5599-20199"))

    def test_too_many_parts(self) -> None:
        self.assertIsNone(normalize("GB/T 5599.1.2-2020"))

    def test_trailing_text(self) -> None:
        self.assertIsNone(normalize("GB/T 5599-2019 extra"))

    def test_standard_name_is_not_an_id(self) -> None:
        self.assertIsNone(normalize("铁路用热轧钢轨"))

    def test_foreign_prefix_is_not_recognised(self) -> None:
        self.assertIsNone(normalize("EN 50126"))

    def test_dot_without_part_digits(self) -> None:
        self.assertIsNone(normalize("GB/T 5599."))


class ExpandTests(unittest.TestCase):
    """Lexical variants used for retrieval."""

    def test_canonical_is_first(self) -> None:
        variants = expand("GB/T 5599")
        self.assertEqual(variants[0], "GB/T 5599-2019")

    def test_spacing_variants(self) -> None:
        variants = expand("GB/T 5599-2019")
        self.assertIn("GB/T 5599-2019", variants)
        self.assertIn("GB/T5599-2019", variants)

    def test_year_omitted_variants(self) -> None:
        variants = expand("GB/T 5599-2019")
        self.assertIn("GB/T 5599", variants)
        self.assertIn("GB/T5599", variants)

    def test_prefix_type_variants(self) -> None:
        variants = expand("GB 5599")
        self.assertIn("GB/T 5599-2019", variants)
        self.assertIn("GB 5599-2019", variants)

    def test_tb_prefix_type_variants(self) -> None:
        variants = expand("TB 10621")
        self.assertIn("TB 10621", variants)
        self.assertIn("TB/T 10621-2014", variants)

    def test_em_dash_variant(self) -> None:
        self.assertIn("GB/T 5599—2019", expand("GB/T 5599-2019"))

    def test_part_variants(self) -> None:
        variants = expand("GB/T 16904.2")
        self.assertIn("GB/T 16904.2-2025", variants)
        self.assertIn("GB/T16904.2", variants)

    def test_invalid_returns_empty(self) -> None:
        self.assertEqual(expand("not-a-standard"), [])

    def test_deterministic_and_deduplicated(self) -> None:
        first = expand("GB/T 5599-2019")
        second = expand("GB/T 5599-2019")
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(set(first)))


class FamilyTests(unittest.TestCase):
    """Number/part family comparison, independent of prefix type and year."""

    def test_same_number_and_part(self) -> None:
        self.assertTrue(same_family("GB/T 5599", "GB/T 5599-2019"))

    def test_gb_vs_gbt_is_same_family(self) -> None:
        self.assertTrue(same_family("GB/T 5599", "GB 5599"))

    def test_tb_vs_tbt_is_same_family(self) -> None:
        self.assertTrue(same_family("TB/T 3275-2018", "TB 3275"))

    def test_different_editions_are_same_family(self) -> None:
        self.assertTrue(same_family("GB/T 5599-1985", "GB/T 5599-2019"))

    def test_part_one_vs_part_two(self) -> None:
        self.assertFalse(same_family("GB/T 16904.1-2006", "GB/T 16904.2-2025"))

    def test_gb_vs_tb_is_different_family(self) -> None:
        self.assertFalse(same_family("GB/T 5599-2019", "TB/T 5599-2019"))

    def test_base_vs_part_is_not_same_family(self) -> None:
        self.assertFalse(same_family("GB/T 16904", "GB/T 16904.1-2006"))

    def test_invalid_input_is_not_same_family(self) -> None:
        self.assertFalse(same_family("nonsense", "GB/T 5599-2019"))

    def test_empty_input_is_not_same_family(self) -> None:
        self.assertFalse(same_family("", "GB/T 5599-2019"))


class CatalogueTests(unittest.TestCase):
    """The embedded catalogue must stay internally consistent."""

    def test_all_known_ids_normalise_to_themselves(self) -> None:
        self.assertGreaterEqual(len(KNOWN_STANDARDS), 40)
        for standard_no in KNOWN_STANDARDS:
            with self.subTest(standard_no=standard_no):
                self.assertEqual(normalize(standard_no), standard_no)
                self.assertTrue(same_family(standard_no, standard_no))
                self.assertTrue(expand(standard_no))


if __name__ == "__main__":
    unittest.main()
