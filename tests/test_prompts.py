"""Unit tests for shared prompt construction utilities."""

import unittest
from src.prompts import build_concise_cot_prompt

from src.prompts import (
    ANSWER_FORMAT_INSTRUCTIONS,
    build_zero_shot_prompt,
    build_cot_prompt,
    build_few_shot_prompt,
    build_prompt,
    get_generation_config
)


class TestPromptConstruction(unittest.TestCase):

    def setUp(self):
        self.statement = "QUERY_STATEMENT"

        self.examples = [
            {
                "statement": "TRAIN_EXAMPLE_1",
                "answer": "12"
            },
            {
                "statement": "TRAIN_EXAMPLE_2",
                "answer": "3/4"
            }
        ]

    def test_zero_shot_prompt(self):

        prompt = build_zero_shot_prompt(self.statement)

        self.assertIn(self.statement, prompt)
        self.assertIn(
            ANSWER_FORMAT_INSTRUCTIONS,
            prompt
        )
        self.assertIn(
            "Надай лише кінцеву числову відповідь",
            prompt
        )

        self.assertTrue(
            prompt.endswith("Відповідь: <число>")
        )

    def test_cot_prompt(self):

        prompt = build_cot_prompt(self.statement)

        self.assertIn(self.statement, prompt)
        self.assertIn("покроково", prompt)
        self.assertIn("Перевір", prompt)

        self.assertTrue(
            prompt.endswith("Відповідь: <число>")
        )

    def test_few_shot_prompt(self):

        prompt = build_few_shot_prompt(
            self.statement,
            self.examples
        )

        self.assertIn("Приклад 1", prompt)
        self.assertIn("Приклад 2", prompt)

        self.assertIn("TRAIN_EXAMPLE_1", prompt)
        self.assertIn("TRAIN_EXAMPLE_2", prompt)

        self.assertIn("Відповідь: 12", prompt)
        self.assertIn("Відповідь: 3/4", prompt)

        self.assertIn(self.statement, prompt)

        self.assertTrue(
            prompt.endswith("Відповідь: <число>")
        )

    def test_example_order(self):

        prompt = build_few_shot_prompt(
            self.statement,
            self.examples
        )

        self.assertLess(
            prompt.index("TRAIN_EXAMPLE_1"),
            prompt.index("TRAIN_EXAMPLE_2")
        )

        self.assertLess(
            prompt.index("TRAIN_EXAMPLE_2"),
            prompt.index(self.statement)
        )

    def test_empty_statement(self):

        for builder in [
            build_zero_shot_prompt,
            build_cot_prompt
        ]:
            with self.assertRaises(ValueError):
                builder("   ")

    def test_invalid_statement_type(self):

        with self.assertRaises(TypeError):
            build_zero_shot_prompt(None)

    def test_missing_examples(self):

        with self.assertRaises(ValueError):
            build_few_shot_prompt(
                self.statement,
                []
            )

    def test_missing_example_fields(self):

        with self.assertRaises(ValueError):
            build_few_shot_prompt(
                self.statement,
                [{"statement": "TRAIN_EXAMPLE"}]
            )

    def test_noncanonical_example_answer(self):

        with self.assertRaises(ValueError):
            build_few_shot_prompt(
                self.statement,
                [{
                    "statement": "TRAIN_EXAMPLE",
                    "answer": "2/4"
                }]
            )

    def test_nonstring_example_answer(self):

        with self.assertRaises(TypeError):
            build_few_shot_prompt(
                self.statement,
                [{
                    "statement": "TRAIN_EXAMPLE",
                    "answer": 12
                }]
            )

    def test_query_example_overlap(self):

        with self.assertRaises(ValueError):
            build_few_shot_prompt(
                self.statement,
                [{
                    "statement": self.statement,
                    "answer": "12"
                }]
            )

    def test_duplicate_examples(self):

        with self.assertRaises(ValueError):
            build_few_shot_prompt(
                self.statement,
                [self.examples[0], self.examples[0]]
            )

    def test_prompt_dispatch(self):

        self.assertEqual(
            build_prompt("zero_shot", self.statement),
            build_zero_shot_prompt(self.statement)
        )

        self.assertEqual(
            build_prompt("cot", self.statement),
            build_cot_prompt(self.statement)
        )

        self.assertEqual(
            build_prompt(
                "few_shot",
                self.statement,
                self.examples
            ),
            build_few_shot_prompt(
                self.statement,
                self.examples
            )
        )

    def test_unexpected_examples(self):

        for strategy in ["zero_shot", "cot"]:

            with self.assertRaises(ValueError):
                build_prompt(
                    strategy,
                    self.statement,
                    self.examples
                )

    def test_unknown_strategy(self):

        with self.assertRaises(ValueError):
            build_prompt(
                "unknown",
                self.statement
            )

    def test_concise_cot_prompt(self):

        prompt = build_concise_cot_prompt(
            self.statement
        )

        self.assertIn(self.statement, prompt)
        self.assertIn("Коротко", prompt)
        self.assertIn("Markdown", prompt)

        self.assertTrue(
            prompt.endswith("Відповідь: <число>")
        )


    def test_concise_cot_dispatch(self):

        self.assertEqual(
            build_prompt(
                "concise_cot",
                self.statement
            ),
            build_concise_cot_prompt(
                self.statement
            )
        )


    def test_concise_cot_configuration(self):

        config = get_generation_config(
            "concise_cot"
        )

        self.assertFalse(config["do_sample"])

        self.assertEqual(
            config["max_new_tokens"],
            256
        )


class TestGenerationConfiguration(unittest.TestCase):

    def test_generation_configs(self):

        expected_token_limits = {
            "zero_shot": 128,
            "cot": 512,
            "few_shot": 128
        }

        for strategy, token_limit in (
            expected_token_limits.items()
        ):

            config = get_generation_config(strategy)

            self.assertFalse(config["do_sample"])

            self.assertEqual(
                config["max_new_tokens"],
                token_limit
            )

    def test_independent_configuration(self):

        config = get_generation_config("cot")
        config["max_new_tokens"] = 1

        self.assertEqual(
            get_generation_config("cot")[
                "max_new_tokens"
            ],
            512
        )

    def test_unknown_generation_strategy(self):

        with self.assertRaises(ValueError):
            get_generation_config("unknown")


if __name__ == "__main__":
    unittest.main()