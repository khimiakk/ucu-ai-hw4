
"""Unit tests for shared evaluation utilities."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation import (
    evaluate_predictions,
    summarize_metrics,
    evaluate_by_skill,
    get_error_breakdown,
    save_evaluation
)


class TestEvaluation(unittest.TestCase):

    def setUp(self):

        self.inputs = pd.DataFrame({
            "id": ["a", "b", "c", "d", "e", "f"],
            "skill": ["S1", "S1", "S2", "S2", "S3", "S3"],
            "skill_title": [
                "Skill 1", "Skill 1",
                "Skill 2", "Skill 2",
                "Skill 3", "Skill 3"
            ],
            "statement": ["Placeholder"] * 6
        })

        self.targets = pd.DataFrame({
            "id": ["a", "b", "c", "d", "e", "f"],
            "answer": ["42", "1/2", "15", "20", "30", "10"]
        })

        # Deliberately shuffled to test ID-based alignment.
        self.predictions = pd.DataFrame({
            "id": ["c", "f", "a", "e", "b", "d"],
            "raw_output": [
                "Відповідь: 16",
                "",
                "Відповідь: 42",
                "Пояснення.\nБез кінцевої відповіді.",
                "Відповідь: 0.5",
                "Відповідь: невідомо"
            ]
        })

    def evaluate(self):
        return evaluate_predictions(
            self.inputs,
            self.targets,
            self.predictions
        )

    def test_id_alignment(self):
        evaluated = self.evaluate()

        self.assertEqual(
            evaluated["id"].tolist(),
            self.inputs["id"].tolist()
        )

        first = evaluated.loc[
            evaluated["id"] == "a"
        ].iloc[0]

        self.assertEqual(first["prediction"], "42")
        self.assertEqual(first["target"], "42")

    def test_exact_match_accuracy(self):
        metrics = summarize_metrics(self.evaluate())

        self.assertEqual(metrics["total_samples"], 6)
        self.assertEqual(metrics["correct"], 1)
        self.assertEqual(metrics["incorrect"], 5)

        self.assertAlmostEqual(
            metrics["accuracy"],
            1 / 6
        )

    def test_numeric_accuracy(self):
        metrics = summarize_metrics(self.evaluate())

        self.assertEqual(
            metrics["numerically_correct"],
            2
        )

        self.assertAlmostEqual(
            metrics["numeric_accuracy"],
            2 / 6
        )

        self.assertEqual(
            metrics["format_mismatches"],
            1
        )

    def test_parsing_success(self):
        metrics = summarize_metrics(self.evaluate())

        self.assertEqual(metrics["parsed_answers"], 3)
        self.assertEqual(metrics["parsing_failures"], 3)

        self.assertAlmostEqual(
            metrics["parse_success_rate"],
            0.5
        )

    def test_skill_metrics(self):
        skill_metrics = evaluate_by_skill(
            self.evaluate()
        ).set_index("skill")

        self.assertEqual(len(skill_metrics), 3)

        self.assertEqual(
            skill_metrics.loc["S1", "support"],
            2
        )

        self.assertAlmostEqual(
            skill_metrics.loc["S1", "accuracy"],
            0.5
        )

        self.assertEqual(
            skill_metrics.loc["S2", "accuracy"],
            0.0
        )

    def test_macro_skill_accuracy(self):
        # Unequal skill sizes distinguish macro from overall accuracy.
        inputs = self.inputs.copy()

        inputs.loc[:3, "skill"] = "S1"
        inputs.loc[:3, "skill_title"] = "Skill 1"

        evaluated = evaluate_predictions(
            inputs,
            self.targets,
            self.predictions
        )

        metrics = summarize_metrics(evaluated)

        self.assertAlmostEqual(
            metrics["accuracy"],
            1 / 6
        )

        self.assertAlmostEqual(
            metrics["macro_skill_accuracy"],
            (1 / 4 + 0) / 2
        )

    def test_error_categories(self):
        evaluated = self.evaluate().set_index("id")

        expected = {
            "a": "correct",
            "b": "format_mismatch",
            "c": "incorrect_numeric_answer",
            "d": "normalization_failure",
            "e": "extraction_failure",
            "f": "empty_output"
        }

        for sample_id, category in expected.items():
            with self.subTest(sample_id=sample_id):
                self.assertEqual(
                    evaluated.loc[sample_id, "error_category"],
                    category
                )

    def test_error_breakdown(self):
        breakdown = get_error_breakdown(
            self.evaluate()
        )

        self.assertEqual(
            breakdown["count"].sum(),
            6
        )

        self.assertAlmostEqual(
            breakdown["percentage"].sum(),
            100.0
        )

        self.assertTrue(
            breakdown["count"].eq(1).all()
        )

    def test_duplicate_ids(self):
        invalid_predictions = pd.concat(
            [self.predictions, self.predictions.iloc[[0]]],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            evaluate_predictions(
                self.inputs,
                self.targets,
                invalid_predictions
            )

    def test_missing_ids(self):
        with self.assertRaises(ValueError):
            evaluate_predictions(
                self.inputs,
                self.targets,
                self.predictions.iloc[:-1]
            )

    def test_unknown_ids(self):
        invalid_predictions = self.predictions.copy()
        invalid_predictions.loc[0, "id"] = "unknown"

        with self.assertRaises(ValueError):
            evaluate_predictions(
                self.inputs,
                self.targets,
                invalid_predictions
            )

    def test_missing_columns(self):
        invalid_predictions = self.predictions.drop(
            columns=["raw_output"]
        )

        with self.assertRaises(ValueError):
            evaluate_predictions(
                self.inputs,
                self.targets,
                invalid_predictions
            )

    def test_save_evaluation(self):
        evaluated = self.evaluate()

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            metrics = save_evaluation(
                evaluated=evaluated,
                experiment_name="test_run",
                results_dir=root / "results",
                private_dir=root / "private",
                metadata={"strategy": "unit_test"}
            )

            aggregate = root / "results" / "test_run"
            private = root / "private" / "test_run"

            expected_aggregate_files = [
                "metrics.json",
                "skill_metrics.csv",
                "error_breakdown.csv",
                "experiment_config.json"
            ]

            for filename in expected_aggregate_files:
                self.assertTrue(
                    (aggregate / filename).is_file()
                )

            self.assertTrue(
                (private / "predictions.csv").is_file()
            )

            self.assertTrue(
                (private / "errors.csv").is_file()
            )

            with open(
                aggregate / "metrics.json",
                encoding="utf-8"
            ) as file:
                saved_metrics = json.load(file)

            self.assertEqual(saved_metrics, metrics)


if __name__ == "__main__":
    unittest.main()
