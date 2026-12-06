"""Independent grading for strict GSM8K outputs."""

from dataclasses import dataclass
from decimal import Decimal

from ._output import extract_prediction, parse_number


EVALUATOR_VERSION = "0.1.0"


def extract_ground_truth(answer: str) -> Decimal:
    if "####" not in answer:
        raise ValueError("Missing GSM8K answer marker")

    value = parse_number(answer.rsplit("####", 1)[1])

    if value is None:
        raise ValueError("Invalid GSM8K ground truth")

    return value


@dataclass(frozen=True)
class Grade:
    expected: Decimal
    predicted: Decimal | None
    parse_status: str
    is_correct: bool


def evaluate(
    content: str,
    ground_truth: str,
) -> Grade:
    expected = extract_ground_truth(ground_truth)
    predicted = extract_prediction(content)

    return Grade(
        expected=expected,
        predicted=predicted,
        parse_status=(
            "ok" if predicted is not None
            else "unparseable"
        ),
        is_correct=predicted == expected,
    )
