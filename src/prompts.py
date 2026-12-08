"""Shared prompt templates for mathematical reasoning experiments."""

from collections.abc import Mapping, Sequence

from src.answers import normalize_answer


ANSWER_FORMAT_INSTRUCTIONS = (
    "Запиши ціле число без роздільників розрядів,\n"
    "десятковий дріб через крапку без зайвих нулів,\n"
    "а звичайний дріб — у нескоротному вигляді a/b.\n"
    "Обери формат відповідно до умови задачі.\n"
    "Не додавай одиниці вимірювання."
)


ZERO_SHOT_PROMPT = (
    "Розв'яжи математичну задачу.\n\n"
    "{statement}\n\n"
    "Надай лише кінцеву числову відповідь без пояснень.\n\n"
    "{format_instructions}\n\n"
    "Формат відповіді:\n"
    "Відповідь: <число>"
)


COT_PROMPT = (
    "Розв'яжи математичну задачу покроково.\n\n"
    "{statement}\n\n"
    "Спочатку уважно визнач, що саме потрібно знайти.\n"
    "Поясни послідовність розв'язання та виконай "
    "необхідні обчислення.\n"
    "Перевір правильність обчислень і переконайся, "
    "що результат відповідає запитанню задачі.\n"
    "Не округлюй результат, якщо цього не вимагає умова.\n\n"
    "{format_instructions}\n\n"
    "Після розв'язання запиши кінцеву числову "
    "відповідь в останньому рядку.\n\n"
    "Відповідь: <число>"
)


CONCISE_COT_PROMPT = (
    "Розв'яжи математичну задачу.\n\n"
    "{statement}\n\n"
    "Визнач, що саме потрібно знайти.\n"
    "Коротко запиши лише необхідні обчислення "
    "та проміжні результати.\n"
    "Перевір результат і відповідність запитанню.\n"
    "Не округлюй, якщо цього не вимагає умова.\n\n"
    "{format_instructions}\n\n"
    "Не використовуй заголовки, нумерацію, "
    "Markdown або розгорнуті пояснення.\n"
    "Останній рядок повинен містити лише "
    "слово Відповідь, двокрапку і число.\n\n"
    "Відповідь: <число>"
)

FEW_SHOT_PROMPT = (
    "Розв'язуй математичні задачі, "
    "орієнтуючись на наведені приклади.\n\n"
    "{examples}\n\n"
    "Тепер розв'яжи нову задачу.\n\n"
    "Задача:\n"
    "{statement}\n\n"
    "Надай лише кінцеву числову відповідь без пояснень.\n\n"
    "{format_instructions}\n\n"
    "Формат відповіді:\n"
    "Відповідь: <число>"
)


GENERATION_CONFIGS = {
    "zero_shot": {
        "do_sample": False,
        "max_new_tokens": 128
    },
    "cot": {
        "do_sample": False,
        "max_new_tokens": 512
    },
    "few_shot": {
        "do_sample": False,
        "max_new_tokens": 128
    },
    "concise_cot": {
        "do_sample": False,
        "max_new_tokens": 256
    }
}


def validate_statement(statement: str) -> str:
    """Validate a non-empty mathematical problem statement."""

    if not isinstance(statement, str):
        raise TypeError("Statement must be a string.")

    if not statement.strip():
        raise ValueError("Statement must not be empty.")

    return statement.strip()


def build_zero_shot_prompt(statement: str) -> str:
    """Construct a direct zero-shot prompt."""

    statement = validate_statement(statement)

    return ZERO_SHOT_PROMPT.format(
        statement=statement,
        format_instructions=ANSWER_FORMAT_INSTRUCTIONS
    )


def build_cot_prompt(statement: str) -> str:
    """Construct a chain-of-thought reasoning prompt."""

    statement = validate_statement(statement)

    return COT_PROMPT.format(
        statement=statement,
        format_instructions=ANSWER_FORMAT_INSTRUCTIONS
    )

def build_concise_cot_prompt(statement: str) -> str:
    """Construct a concise reasoning prompt."""

    statement = validate_statement(statement)

    return CONCISE_COT_PROMPT.format(
        statement=statement,
        format_instructions=ANSWER_FORMAT_INSTRUCTIONS
    )

def format_few_shot_examples(
    examples: Sequence[Mapping],
    query_statement: str
) -> str:
    """Format supplied demonstrations without modifying their answers."""

    if not examples:
        raise ValueError(
            "Few-shot prompting requires at least one example."
        )

    formatted_examples = []
    seen_statements = set()

    for index, example in enumerate(examples, start=1):

        if not isinstance(example, Mapping):
            raise TypeError("Each example must be a mapping.")

        if not {"statement", "answer"}.issubset(example):
            raise ValueError(
                "Each example requires statement and answer."
            )

        statement = validate_statement(
            example["statement"]
        )

        answer = example["answer"]

        if not isinstance(answer, str):
            raise TypeError(
                "Example answers must be canonical strings."
            )

        if normalize_answer(answer) != answer:
            raise ValueError(
                "Example answer is not canonical."
            )

        if statement == query_statement:
            raise ValueError(
                "Query statement cannot be used as a demonstration."
            )

        if statement in seen_statements:
            raise ValueError(
                "Duplicate demonstration detected."
            )

        seen_statements.add(statement)

        formatted_examples.append(
            f"Приклад {index}\n"
            f"Задача:\n{statement}\n"
            f"Відповідь: {answer}"
        )

    return "\n\n".join(formatted_examples)


def build_few_shot_prompt(
    statement: str,
    examples: Sequence[Mapping]
) -> str:
    """Construct a prompt using supplied few-shot demonstrations."""

    statement = validate_statement(statement)

    formatted_examples = format_few_shot_examples(
        examples=examples,
        query_statement=statement
    )

    return FEW_SHOT_PROMPT.format(
        examples=formatted_examples,
        statement=statement,
        format_instructions=ANSWER_FORMAT_INSTRUCTIONS
    )


def get_generation_config(strategy: str) -> dict:
    """Return an independent copy of a strategy configuration."""

    if strategy not in GENERATION_CONFIGS:
        raise ValueError(f"Unknown strategy: {strategy}")

    return GENERATION_CONFIGS[strategy].copy()


def build_prompt(
    strategy: str,
    statement: str,
    examples=None
) -> str:
    """Dispatch prompt construction to the selected strategy."""

    if strategy == "zero_shot":
        if examples is not None:
            raise ValueError(
                "Zero-shot prompting does not accept examples."
            )
        return build_zero_shot_prompt(statement)

    if strategy == "cot":
        if examples is not None:
            raise ValueError(
                "Zero-shot CoT does not accept examples."
            )
        return build_cot_prompt(statement)

    if strategy == "concise_cot":
        if examples is not None:
            raise ValueError(
                "Concise CoT does not accept examples."
            )

        return build_concise_cot_prompt(statement)
    
    if strategy == "few_shot":
        return build_few_shot_prompt(statement, examples)

    raise ValueError(f"Unknown strategy: {strategy}")