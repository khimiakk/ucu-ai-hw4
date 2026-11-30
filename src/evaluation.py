
"""Shared evaluation utilities for Ukrainian math LLM experiments."""

import json
import re
from pathlib import Path
from fractions import Fraction

import pandas as pd

from src.answers import extract_answer, normalize_answer


def _validate_ids(dataframe, required_columns, name):
    """Validate the schema and uniqueness of sample identifiers."""

    missing_columns = set(required_columns) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"{name}: missing columns {sorted(missing_columns)}"
        )

    if dataframe["id"].isna().any():
        raise ValueError(f"{name}: missing IDs")

    if dataframe["id"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name}: empty IDs")

    if not dataframe["id"].is_unique:
        raise ValueError(f"{name}: duplicate IDs")


def _numerically_equal(prediction, target):
    """Compare numeric values without changing their representation."""

    if prediction is None or pd.isna(prediction):
        return False

    try:
        return Fraction(prediction) == Fraction(target)

    except (ValueError, TypeError, ZeroDivisionError):
        return False


def evaluate_predictions(
    inputs: pd.DataFrame,
    targets: pd.DataFrame,
    predictions: pd.DataFrame
) -> pd.DataFrame:
    """
    Align predictions and targets by ID and evaluate each answer.

    Required columns:
        inputs: id, skill, skill_title, statement
        targets: id, answer
        predictions: id, raw_output
    """

    input_columns = [
        "id",
        "skill",
        "skill_title",
        "statement"
    ]

    _validate_ids(inputs, input_columns, "Inputs")
    _validate_ids(targets, ["id", "answer"], "Targets")
    _validate_ids(predictions, ["id", "raw_output"], "Predictions")

    if inputs.empty:
        raise ValueError("Evaluation inputs cannot be empty.")

    expected_ids = set(inputs["id"])

    if set(targets["id"]) != expected_ids:
        raise ValueError("Target IDs do not match input IDs.")

    if set(predictions["id"]) != expected_ids:
        raise ValueError("Prediction IDs do not match input IDs.")

    if not targets["answer"].apply(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("Targets must contain non-empty strings.")

    # Align all records using their identifiers.
    evaluated = inputs[input_columns].merge(
        targets[["id", "answer"]],
        on="id",
        how="left",
        validate="one_to_one"
    )

    evaluated = evaluated.merge(
        predictions[["id", "raw_output"]],
        on="id",
        how="left",
        validate="one_to_one"
    )

    evaluated = evaluated.rename(
        columns={"answer": "target"}
    )

    evaluated["raw_output"] = evaluated["raw_output"].apply(
        lambda value: "" if pd.isna(value) else str(value)
    )

    # Extract and normalize model answers.
    evaluated["extracted_answer"] = (
        evaluated["raw_output"].apply(extract_answer)
    )

    evaluated["prediction"] = (
        evaluated["extracted_answer"].apply(normalize_answer)
    )

    evaluated["parse_success"] = (
        evaluated["prediction"].notna()
    )

    # Primary competition metric: exact string match.
    evaluated["is_correct"] = (
        evaluated["prediction"].eq(evaluated["target"])
    )

    # Secondary metric: numerical equivalence.
    evaluated["is_numerically_correct"] = [
        _numerically_equal(prediction, target)
        for prediction, target in zip(
            evaluated["prediction"],
            evaluated["target"]
        )
    ]

    evaluated["format_mismatch"] = (
        evaluated["is_numerically_correct"]
        & ~evaluated["is_correct"]
    )

    # Assign mutually exclusive error categories.
    evaluated["error_category"] = "incorrect_numeric_answer"

    evaluated.loc[
        evaluated["format_mismatch"],
        "error_category"
    ] = "format_mismatch"

    evaluated.loc[
        evaluated["extracted_answer"].notna()
        & ~evaluated["parse_success"],
        "error_category"
    ] = "normalization_failure"

    evaluated.loc[
        evaluated["extracted_answer"].isna(),
        "error_category"
    ] = "extraction_failure"

    evaluated.loc[
        evaluated["raw_output"].str.strip().eq(""),
        "error_category"
    ] = "empty_output"

    evaluated.loc[
        evaluated["is_correct"],
        "error_category"
    ] = "correct"

    return evaluated


def evaluate_by_skill(
    evaluated: pd.DataFrame
) -> pd.DataFrame:
    """Calculate accuracy and parsing statistics for each skill."""

    skill_metrics = (
        evaluated.groupby(
            ["skill", "skill_title"],
            as_index=False
        )
        .agg(
            support=("id", "size"),
            correct=("is_correct", "sum"),
            numerically_correct=(
                "is_numerically_correct", "sum"
            ),
            parsed=("parse_success", "sum"),
            format_mismatches=("format_mismatch", "sum")
        )
    )

    skill_metrics["incorrect"] = (
        skill_metrics["support"]
        - skill_metrics["correct"]
    )

    skill_metrics["accuracy"] = (
        skill_metrics["correct"]
        / skill_metrics["support"]
    )

    skill_metrics["numeric_accuracy"] = (
        skill_metrics["numerically_correct"]
        / skill_metrics["support"]
    )

    skill_metrics["parse_success_rate"] = (
        skill_metrics["parsed"]
        / skill_metrics["support"]
    )

    return (
        skill_metrics
        .sort_values(["accuracy", "skill"])
        .reset_index(drop=True)
    )


def summarize_metrics(evaluated: pd.DataFrame) -> dict:
    """Calculate overall experiment metrics."""

    total = len(evaluated)

    if total == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    correct = int(evaluated["is_correct"].sum())
    parsed = int(evaluated["parse_success"].sum())

    numerically_correct = int(
        evaluated["is_numerically_correct"].sum()
    )

    skill_metrics = evaluate_by_skill(evaluated)

    return {
        "total_samples": total,
        "correct": correct,
        "incorrect": total - correct,

        "accuracy": correct / total,

        "macro_skill_accuracy": float(
            skill_metrics["accuracy"].mean()
        ),

        "numerically_correct": numerically_correct,
        "numeric_accuracy": numerically_correct / total,

        "parsed_answers": parsed,
        "parse_success_rate": parsed / total,
        "parsing_failures": total - parsed,

        "format_mismatches": int(
            evaluated["format_mismatch"].sum()
        ),

        "incorrect_numeric_answers": int(
            evaluated["error_category"]
            .eq("incorrect_numeric_answer")
            .sum()
        ),

        "number_of_skills": len(skill_metrics)
    }


def get_error_breakdown(
    evaluated: pd.DataFrame
) -> pd.DataFrame:
    """Summarize mutually exclusive evaluation outcomes."""

    categories = [
        "correct",
        "incorrect_numeric_answer",
        "format_mismatch",
        "normalization_failure",
        "extraction_failure",
        "empty_output"
    ]

    breakdown = (
        evaluated["error_category"]
        .value_counts()
        .reindex(categories, fill_value=0)
        .rename_axis("error_category")
        .reset_index(name="count")
    )

    breakdown["percentage"] = (
        breakdown["count"] / len(evaluated) * 100
    )

    return breakdown


def save_evaluation(
    evaluated: pd.DataFrame,
    experiment_name: str,
    results_dir: str | Path,
    private_dir: str | Path,
    metadata: dict | None = None
) -> dict:
    """
    Save aggregate metrics separately from individual predictions.

    Individual prediction records should remain private.
    """

    if not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_name):
        raise ValueError("Invalid experiment name.")

    metrics = summarize_metrics(evaluated)
    skill_metrics = evaluate_by_skill(evaluated)
    error_breakdown = get_error_breakdown(evaluated)

    output_dir = Path(results_dir) / experiment_name
    private_output_dir = Path(private_dir) / experiment_name

    output_dir.mkdir(parents=True, exist_ok=True)
    private_output_dir.mkdir(parents=True, exist_ok=True)

    # Aggregate results.
    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=2,
            ensure_ascii=False
        )

    skill_metrics.to_csv(
        output_dir / "skill_metrics.csv",
        index=False
    )

    error_breakdown.to_csv(
        output_dir / "error_breakdown.csv",
        index=False
    )

    if metadata is not None:
        with open(
            output_dir / "experiment_config.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                metadata,
                file,
                indent=2,
                ensure_ascii=False
            )

    # Private diagnostic files.
    evaluated.to_csv(
        private_output_dir / "predictions.csv",
        index=False
    )

    evaluated.loc[
        ~evaluated["is_correct"]
    ].to_csv(
        private_output_dir / "errors.csv",
        index=False
    )

    return metrics
