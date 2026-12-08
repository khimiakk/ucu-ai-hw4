"""Tests for the verified format-aware parser."""

import unittest
import pandas as pd

from src.answers import parse_answer
from src.answer_format_v2 import repair_answer_format

from src.evaluation_v2 import (
    parse_answer_v2,
    evaluate_predictions_v2
)


class TestAnswerFormatV2(unittest.TestCase):

    def test_markdown_formats(self):

        cases = [
            ("**Відповідь:**\n42", "42"),
            ("**5. Відповідь:**\n42", "42"),
            ("5. **Відповідь:**\n42", "42"),
            ("**Відповідь:** 42", "42"),
            ("**Відповідь: 42**", "42"),
            ("Відповідь:\n**42**", "42"),
            ("### Відповідь:\n42", "42"),
            ("Кінцева відповідь:\n3/4", "3/4"),
            ("Остаточна відповідь:\n2.5", "2.5")
        ]

        for raw, expected in cases:

            with self.subTest(raw=raw):

                self.assertEqual(
                    parse_answer_v2(raw),
                    expected
                )

    def test_preserve_original_predictions(self):

        cases = [
            "Відповідь: 42",
            "Відповідь: 3/4",
            "Відповідь: 2.5"
        ]

        for raw in cases:

            self.assertEqual(
                parse_answer_v2(raw),
                parse_answer(raw)
            )

    def test_ambiguous_outputs(self):

        cases = [
            "Обчислення: 10 + 20 = 30",
            "Відповідь:\n42\n43",
            "Відповідь:",
            ""
        ]

        for raw in cases:

            self.assertEqual(
                repair_answer_format(raw),
                raw
            )

    def test_evaluation_integration(self):

        inputs = pd.DataFrame([
            {
                "id": "test_1",
                "skill": "TEST",
                "skill_title": "Test skill",
                "statement": "TEST_STATEMENT"
            }
        ])

        targets = pd.DataFrame([
            {
                "id": "test_1",
                "answer": "42"
            }
        ])

        raw_output = "**5. Відповідь:**\n42"

        predictions = pd.DataFrame([
            {
                "id": "test_1",
                "raw_output": raw_output
            }
        ])

        evaluated = evaluate_predictions_v2(
            inputs,
            targets,
            predictions
        )

        row = evaluated.iloc[0]

        self.assertEqual(row["raw_output"], raw_output)

        self.assertEqual(
            row["evaluation_output"],
            "Відповідь: 42"
        )

        self.assertEqual(row["prediction"], "42")

        self.assertTrue(row["is_correct"])
        self.assertTrue(row["format_recovered"])

        self.assertEqual(row["parser_version"], "v2")


if __name__ == "__main__":
    unittest.main()