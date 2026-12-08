"""Evaluation with format-aware final-answer extraction."""

from src.answers import parse_answer
from src.answer_format_v2 import repair_answer_format
from src.evaluation import evaluate_predictions


PARSER_VERSION = "v2"


def parse_answer_v2(raw_output):
    """Parse a response using the verified format-aware parser."""

    return parse_answer(
        repair_answer_format(raw_output)
    )


def evaluate_predictions_v2(inputs, targets, predictions):
    """Evaluate predictions while preserving original responses."""

    original = predictions[
        ["id", "raw_output"]
    ].copy()

    prepared = original.copy()

    prepared["raw_output"] = (
        prepared["raw_output"]
        .apply(repair_answer_format)
    )

    evaluated = evaluate_predictions(
        inputs,
        targets,
        prepared
    )

    evaluated["evaluation_output"] = (
        evaluated["raw_output"]
    )

    raw_outputs = original.set_index("id")["raw_output"]

    evaluated["raw_output"] = (
        evaluated["id"].map(raw_outputs)
    )

    evaluated["format_recovered"] = (
        evaluated["raw_output"]
        != evaluated["evaluation_output"]
    )

    evaluated["parser_version"] = PARSER_VERSION

    return evaluated