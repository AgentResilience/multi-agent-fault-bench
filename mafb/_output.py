"""Strict output parsing shared by record validation and workflow execution."""

from decimal import Decimal
import re


NUMBER = re.compile(
    r"[+-]?(?:[0-9]+|[0-9]{1,3}"
    r"(?:,[0-9]{3})+)(?:\.[0-9]+)?"
)


def parse_number(text: str) -> Decimal | None:
    text = text.strip()

    if NUMBER.fullmatch(text) is None:
        return None

    return Decimal(text.replace(",", ""))


def extract_prediction(content: str) -> Decimal | None:
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
    ]

    markers = [
        line for line in lines
        if line.startswith("FINAL_ANSWER:")
    ]

    if len(markers) != 1:
        return None

    if markers[0] != lines[-1]:
        return None

    return parse_number(
        markers[0].split(":", 1)[1]
    )


def parse_verdict(content):
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
    ]

    verdicts = [
        line for line in lines
        if line.startswith("VERDICT:")
    ]

    if len(verdicts) != 1:
        return None

    if verdicts[0] != lines[-1]:
        return None

    if verdicts[0] == "VERDICT: ACCEPT":
        return "accept"

    if verdicts[0] == "VERDICT: REJECT":
        return "reject"

    return None
