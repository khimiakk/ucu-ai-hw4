
"""Unit tests for answer extraction and normalization."""

import unittest

from src.answers import (
    extract_answer,
    normalize_answer,
    parse_answer,
)


class TestAnswerExtraction(unittest.TestCase):

    def test_answer_markers(self):
        cases = [
            ("Відповідь: 42", "42"),
            ("Остаточна відповідь: 15", "15"),
            ("Answer: 100", "100"),
            ("Final answer: 25", "25"),
            ("**Відповідь:** 42", "42"),
            ("**Відповідь: 42**", "42"),
            ("Відповідь:\n42", "42"),
            ("42", "42"),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    extract_answer(text),
                    expected
                )

    def test_last_marked_answer(self):
        text = (
            "Відповідь: 12\n"
            "Перевірка попередньої відповіді.\n"
            "Відповідь: 15"
        )

        self.assertEqual(extract_answer(text), "15")


class TestAnswerNormalization(unittest.TestCase):

    def test_integers(self):
        cases = [
            ("1220", "1220"),
            ("1 220", "1220"),
            ("1\u00a0220", "1220"),
            ("1\u202f220", "1220"),
            ("00042", "42"),
            ("+42", "42"),
            ("-42", "-42"),
            ("−42", "-42"),
            ("-0", "0"),
            ("0", "0"),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    normalize_answer(text),
                    expected
                )

    def test_decimals(self):
        cases = [
            ("17,7", "17.7"),
            ("17.700", "17.7"),
            ("3.50", "3.5"),
            ("0,500", "0.5"),
            ("0003.500", "3.5"),
            ("3.0", "3"),
            ("-0.00", "0"),
            ("0.000001", "0.000001"),
            ("1 220,50", "1220.5"),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    normalize_answer(text),
                    expected
                )

    def test_fractions(self):
        cases = [
            ("9/10", "9/10"),
            ("2/4", "1/2"),
            ("10/20", "1/2"),
            ("6/3", "2"),
            ("-2/4", "-1/2"),
            (r"\frac{2}{4}", "1/2"),
            (r"\dfrac{3}{9}", "1/3"),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    normalize_answer(text),
                    expected
                )

    def test_formatting_and_units(self):
        cases = [
            ("**42**", "42"),
            ("`42`", "42"),
            ("$42$", "42"),
            (r"\boxed{42}", "42"),
            (r"\(\frac{2}{4}\)", "1/2"),
            ("15 см", "15"),
            ("25 кг", "25"),
            ("42 км/год", "42"),
            ("15 м²", "15"),
            ("20%", "20"),
            ("42.", "42"),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    normalize_answer(text),
                    expected
                )

    def test_invalid_answers(self):
        invalid_answers = [
            None,
            "",
            "невідомо",
            "12 + 15",
            "42 або 43",
            "1/0",
            "NaN",
            "inf",
            "12 34",
            "12.3.4",
            "12,3,4",
        ]

        for text in invalid_answers:
            with self.subTest(text=text):
                self.assertIsNone(
                    normalize_answer(text)
                )


class TestAnswerPipeline(unittest.TestCase):

    def test_complete_pipeline(self):
        cases = [
            ("Відповідь: 17,700", "17.7"),
            ("**Відповідь:** 1 220", "1220"),
            ("Відповідь: 2/4", "1/2"),
            ("Відповідь: 0.500", "0.5"),
            ("Відповідь: 15 см", "15"),
            ("Відповідь: 0", "0"),
            (
                "Пояснення моделі.\nВідповідь: 42",
                "42"
            ),
            (
                r"Відповідь: \boxed{\frac{2}{4}}",
                "1/2"
            ),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    parse_answer(text),
                    expected
                )

    def test_missing_final_answer(self):
        cases = [
            "",
            None,
            "Пояснення без кінцевої відповіді.",
            "Перший крок: 12\nДругий крок: 15",
            "Відповідь: невідомо",
            "Відповідь: 12 + 15",
        ]

        for text in cases:
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text))


if __name__ == "__main__":
    unittest.main()
