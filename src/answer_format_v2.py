import re

from src.answers import normalize_answer, parse_answer

FINAL_ANSWER_MARKER = re.compile('^(?:#{1,6}\\s+)?(?:\\*\\*|__)?(?:\\d+[.)]\\s+)?(?:\\*\\*|__)?(?:кінцева\\s+|остаточна\\s+)?відповідь(?:\\*\\*|__)?\\s*:\\s*(?P<tail>.*)$', flags=34)

def unwrap_markdown(value):
    """Remove paired outer Markdown formatting."""

    value = value.strip()

    for marker in ["**", "__", "`", "*"]:

        if (
            value.startswith(marker)
            and value.endswith(marker)
            and len(value) > 2 * len(marker)
        ):
            value = value[
                len(marker):-len(marker)
            ].strip()

    return value


def repair_answer_format(raw_output):
    """Recover explicitly marked final answers."""

    if not isinstance(raw_output, str):
        return raw_output

    # Preserve all previously parsed responses.
    if parse_answer(raw_output) is not None:
        return raw_output

    lines = [
        line.strip()
        for line in raw_output.splitlines()
        if line.strip()
    ]

    if not lines:
        return raw_output

    # Inspect only the final two non-empty lines.
    for index in range(
        len(lines) - 1,
        max(-1, len(lines) - 3),
        -1
    ):

        line = lines[index]

        match = FINAL_ANSWER_MARKER.fullmatch(line)

        if match is None:
            continue

        candidate = match.group("tail").strip()

        # Remove Markdown closing the answer heading.
        candidate = re.sub(
            r"^(?:\*\*|__)(?:\s+|$)",
            "",
            candidate
        ).strip()

        if not candidate:

            # A standalone answer heading must be followed
            # by exactly one final non-empty line.
            if index != len(lines) - 2:
                continue

            candidate = lines[index + 1]

        elif index != len(lines) - 1:
            continue

        candidate = unwrap_markdown(candidate)

        # Handle formatting enclosing the complete
        # answer line, such as **Відповідь: 42**.
        for marker in ["**", "__"]:

            if (
                marker in line[:match.start("tail")]
                and candidate.endswith(marker)
                and candidate.count(marker) == 1
            ):
                candidate = candidate[:-len(marker)].strip()

        canonical = normalize_answer(candidate)

        if canonical is None:
            continue

        repaired = f"Відповідь: {canonical}"

        if parse_answer(repaired) == canonical:
            return repaired

    return raw_output
