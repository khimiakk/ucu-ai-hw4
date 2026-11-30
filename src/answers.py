
"""Answer extraction and canonical normalization for LLM outputs."""

import re
from fractions import Fraction


# Final answer markers in Ukrainian and English.
_LABEL = r"(?:остаточна відповідь|відповідь|final answer|answer)"

ANSWER_MARKER = re.compile(
    rf"^(?:\*\*{_LABEL}\s*:\*\*|"
    rf"\*\*{_LABEL}\*\*\s*:|"
    rf"{_LABEL}\s*:)\s*(.*)$",
    re.IGNORECASE,
)

# Common unit suffixes. These are removed without unit conversion.
UNIT_SUFFIX = re.compile(
    r"(?:\s+(?:"
    r"км/год|м/с|мм|см|дм|м|км|"
    r"мм²|см²|дм²|м²|км²|"
    r"мм³|см³|дм³|м³|"
    r"мг|г|кг|ц|т|"
    r"с|сек|хв|год|діб|доба|доби|"
    r"грн|коп|л|мл|"
    r"відсотків|відсотки"
    r")|\s*%)$",
    re.IGNORECASE,
)

# Integer part, optionally containing grouped thousands.
INTEGER_PART = (
    r"(?:[0-9]+|"
    r"[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+)"
)

NUMBER_PATTERN = re.compile(
    rf"(?P<sign>[+-]?)"
    rf"(?P<whole>{INTEGER_PART})"
    rf"(?:[.,](?P<decimal>[0-9]+))?"
)

FRACTION_PATTERN = re.compile(
    r"([+-]?[0-9]+)\s*/\s*([0-9]+)"
)

LATEX_FRACTION_PATTERN = re.compile(
    r"\\(?:frac|dfrac|tfrac)"
    r"\s*\{\s*([+-]?[0-9]+)\s*\}"
    r"\s*\{\s*([0-9]+)\s*\}"
)


def _unwrap_formatting(text: str) -> str:
    """Remove surrounding Markdown and LaTeX formatting."""

    wrappers = [
        ("**", "**"),
        ("__", "__"),
        ("`", "`"),
        (r"\(", r"\)"),
        (r"\[", r"\]"),
        ("$$", "$$"),
        ("$", "$"),
        (r"\boxed{", "}"),
    ]

    text = text.strip()

    while True:
        previous = text

        for left, right in wrappers:
            if (
                len(text) >= len(left) + len(right)
                and text.startswith(left)
                and text.endswith(right)
            ):
                text = text[
                    len(left):len(text) - len(right)
                ].strip()

                break

        if text == previous:
            return text


def extract_answer(text: str | None) -> str | None:
    """
    Extract the last explicitly marked final answer.

    A standalone answer is also accepted. Arbitrary numbers
    inside reasoning are not treated as final answers.
    """

    if text is None or not str(text).strip():
        return None

    lines = [
        line.strip()
        for line in str(text).splitlines()
        if line.strip()
    ]

    marked_answers = []

    for index, line in enumerate(lines):
        match = ANSWER_MARKER.fullmatch(line)

        if match is None:
            match = ANSWER_MARKER.fullmatch(
                _unwrap_formatting(line)
            )

        if match is not None:
            candidate = match.group(1).strip()

            # Handle an answer placed on the following line.
            if not candidate and index + 1 < len(lines):
                candidate = lines[index + 1]

            marked_answers.append(candidate)

    if marked_answers:
        return marked_answers[-1] or None

    # Accept a standalone answer without an explicit label.
    if len(lines) == 1:
        return lines[0]

    return None


def normalize_answer(answer: str | None) -> str | None:
    """
    Convert a numeric answer to the competition's canonical format.

    Preserve decimal and fractional representations.
    Return None when the candidate cannot be parsed reliably.
    """

    if answer is None:
        return None

    value = str(answer).strip()

    if not value or len(value) > 256:
        return None

    # Normalize the Unicode minus sign.
    value = value.replace("\u2212", "-")

    # Remove sentence punctuation and formatting.
    value = value.removesuffix(".").strip()
    value = _unwrap_formatting(value)

    value = UNIT_SUFFIX.sub("", value).strip()
    value = _unwrap_formatting(value)

    # Parse standard or LaTeX fractions.
    fraction_match = FRACTION_PATTERN.fullmatch(value)

    if fraction_match is None:
        fraction_match = LATEX_FRACTION_PATTERN.fullmatch(value)

    if fraction_match is not None:
        numerator, denominator = fraction_match.groups()

        try:
            fraction = Fraction(
                int(numerator),
                int(denominator)
            )

            return str(fraction)

        except (ValueError, ZeroDivisionError):
            return None

    # Parse integers and decimals.
    number_match = NUMBER_PATTERN.fullmatch(value)

    if number_match is None:
        return None

    sign = number_match.group("sign")

    whole = re.sub(
        r"[ \u00a0\u202f]",
        "",
        number_match.group("whole")
    )

    whole = whole.lstrip("0") or "0"

    decimal = number_match.group("decimal") or ""
    decimal = decimal.rstrip("0")

    # Remove redundant signs and negative zero.
    if sign != "-" or (whole == "0" and not decimal):
        sign = ""

    if decimal:
        return f"{sign}{whole}.{decimal}"

    return f"{sign}{whole}"


def parse_answer(text: str | None) -> str | None:
    """Extract and normalize the final model answer."""

    extracted = extract_answer(text)

    return normalize_answer(extracted)
