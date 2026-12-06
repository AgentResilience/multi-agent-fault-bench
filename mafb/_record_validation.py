"""Structural and semantic validation of MAFB run records."""

from __future__ import annotations

import hashlib
import json
import re
import math
from decimal import Decimal
from pathlib import Path
from functools import lru_cache

from jsonschema import Draft202012Validator

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"
TIME_TOLERANCE = 1e-6
WATCHDOG_ERRORS = {"ttft_deadline", "stream_idle", "step_deadline"}
ERROR_KINDS = {
    "aborted": WATCHDOG_ERRORS | {"read_timeout"},
    "transport_error": {
        "connect_timeout", "conn_refused", "conn_reset", "stream_cut", "stream_incomplete",
    },
    "protocol_error": {"bad_json"},
}

SCHEMAS = {
    "attempt": "attempt.schema.json",
    "fault": "attempt_faults.schema.json",
    "workflow": "workflow.schema.json",
    "grade": "grade.schema.json",
}


@lru_cache(maxsize=None)
def get_validator(kind):
    path = SCHEMA_DIR / SCHEMAS[kind]

    schema = json.loads(
        path.read_text(encoding="utf-8")
    )

    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def close_time(a, b):
    return abs(a - b) <= TIME_TOLERANCE


def exceeds_budget(elapsed, budget):
    return budget is not None and elapsed - budget > TIME_TOLERANCE


def finite_numbers(value):
    if type(value) is int:
        return abs(value) <= int(1.7976931348623157e308)

    if isinstance(value, float):
        return math.isfinite(value)

    if isinstance(value, dict):
        return all(
            finite_numbers(v)
            for v in value.values()
        )

    if isinstance(value, list):
        return all(
            finite_numbers(v) for v in value
        )

    return True


def validate_attempt(r):
    errors = []

    def require(condition, message):
        if not condition:
            errors.append(message)

    identity = re.escape(f"{r['run_id']}/{r['task_id']}/r")
    role = r["role"]
    require(
        "/" not in r["run_id"] and "/" not in r["task_id"]
        and re.fullmatch(identity + r"(?:0|[1-9][0-9]*)", r["workflow_id"]),
        "invalid attempt workflow identity",
    )
    indices = "[01]" if role in ("worker", "checker") else "0"
    require(
        re.fullmatch(re.escape(f"{r['workflow_id']}/{role}") + indices, r["step_id"]),
        "invalid attempt step identity",
    )
    expected_retry = (
        f"{r['workflow_id']}/worker0" if role == "worker"
        and r["step_id"] == f"{r['workflow_id']}/worker1" else None
    )
    require(r["semantic_retry_of"] == expected_retry, "invalid attempt semantic retry")

    # Identity invariants
    require(
        r["attempt_id"]
        == f"{r['step_id']}/a{int(r['attempt_index'])}",
        "attempt_id does not match step_id and index",
    )

    prefix = r["run_id"] + "/"

    require(
        r["attempt_id"].startswith(prefix),
        "attempt_id does not belong to run_id",
    )

    require(
        r["attempt_id"].startswith(prefix)
        and r["fault_key"] == r["attempt_id"][len(prefix):],
        "fault_key does not match attempt identity",
    )

    require(
        r["attempt_index"] <= 1,
        "maximum two attempts per logical step",
    )

    require(
        (r["retry_reason"] == "none")
        == (r["attempt_index"] == 0),
        "retry_reason inconsistent with attempt_index",
    )

    if r["policy"] == "single":
        require(
            r["attempt_index"] == 0,
            "single policy cannot fall back",
        )

    # Execution outcome invariants
    error_kind = r["error_kind"]
    http_status = r["http_status"]
    require(
        r["cancelled_by_client"] == (error_kind in WATCHDOG_ERRORS),
        "cancelled_by_client disagrees with error_kind",
    )
    if r["status"] == "http_error":
        require(
            http_status is not None and http_status >= 400
            and error_kind == f"http_{int(http_status)}",
            "http_error requires matching http_status and error_kind (400–599)",
        )
    else:
        require(
            http_status is None or http_status < 400,
            "HTTP error http_status requires http_error status",
        )
    if r["endpoint"] == "cloud" and r["attempt_index"] == 1:
        require(r["ttft_deadline_s"] is None, "cloud fallback must have null ttft_deadline_s")

    if r["status"] == "ok":
        require(
            r["content_complete"],
            "successful attempt has incomplete content",
        )
        require(
            r["error_kind"] is None,
            "successful attempt has an error_kind",
        )
        require(
            r["finish_reason"] is not None,
            "successful attempt has no finish_reason",
        )
        require(
            r["t_first_token"] is not None,
            "successful attempt has no first token",
        )
    else:
        require(
            not r["content_complete"],
            "failed attempt marked content_complete",
        )
        if r["status"] != "http_error":
            require(
                error_kind in ERROR_KINDS[r["status"]],
                "error_kind disagrees with attempt status",
            )

    # Timing invariants
    require(
        r["t_end"] is not None,
        "finalized attempt has no t_end",
    )

    require(
        r["total_s"] is not None,
        "finalized attempt has no duration",
    )

    timestamps = [
        r[key] for key in (
            "t_start",
            "t_headers",
            "t_first_token",
            "t_last_token",
            "t_end",
        )
        if r[key] is not None
    ]

    require(
        all(
            b + TIME_TOLERANCE >= a
            for a, b in zip(
                timestamps, timestamps[1:]
            )
        ),
        "attempt timestamps are out of order",
    )

    if r["t_end"] is not None and r["total_s"] is not None:
        require(
            close_time(
                r["total_s"],
                r["t_end"] - r["t_start"],
            ),
            "total_s inconsistent with timestamps",
        )

    if r["error_kind"] == "step_deadline":
        require(
            r["step_deadline_s"] is not None,
            "attempt step_deadline lacks a step budget",
        )

    require(
        (r["ttft_s"] is None)
        == (r["t_first_token"] is None)
        == (r["n_chunks"] == 0),
        "TTFT, first-token timestamp and chunks disagree",
    )

    require(
        (r["t_first_token"] is None)
        == (r["t_last_token"] is None),
        "first and last content timestamps disagree",
    )

    if r["ttft_s"] is not None and r["t_first_token"] is not None:
        require(
            close_time(
                r["ttft_s"],
                r["t_first_token"] - r["t_start"],
            ),
            "ttft_s inconsistent with timestamps",
        )

    require(
        (r["tpot_s"] is None)
        == (r["tpot_basis"] is None),
        "TPOT value and measurement basis disagree",
    )

    if r["tpot_s"] is not None and r["t_first_token"] is None:
        errors.append("TPOT requires content timestamps")

    if (
        r["tpot_s"] is not None
        and r["t_first_token"] is not None
        and r["t_last_token"] is not None
    ):
        n = (
            r["completion_tokens_reported"]
            if r["tpot_basis"] == "reported_tokens"
            else r["n_chunks"]
        )

        require(
            n is not None and n > 1,
            "TPOT requires at least two tokens or chunks",
        )

        if n is not None and n > 1:
            expected = (
                r["t_last_token"]
                - r["t_first_token"]
            ) / (n - 1)

            require(
                close_time(r["tpot_s"], expected),
                "tpot_s inconsistent with its basis",
            )

    # Content integrity
    try:
        digest = hashlib.sha256(r["content"].encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        digest = None

    require(
        r["content_sha256"] == digest,
        "content_sha256 mismatch",
    )

    require(
        (r["n_chunks"] == 0)
        == (r["content"] == ""),
        "received content inconsistent with chunk count",
    )

    # Token provenance
    reported = any(
        r[key] is not None for key in (
            "prompt_tokens_reported",
            "completion_tokens_reported",
            "prompt_tokens_cached_reported",
        )
    )

    computed = any(
        r[key] is not None for key in (
            "prompt_tokens_computed",
            "completion_tokens_computed",
        )
    )

    source = (
        "both" if reported and computed
        else "reported" if reported
        else "computed" if computed
        else "none"
    )

    require(
        r["token_source"] == source
        or (source == "none" and r["token_source"] is None),
        "token_source inconsistent with available counts",
    )

    if computed:
        require(
            r["tokenizer_id"] is not None,
            "computed token counts have no tokenizer_id",
        )

    cached = r["prompt_tokens_cached_reported"]
    prompt = r["prompt_tokens_reported"]

    if cached is not None and prompt is not None:
        require(
            cached <= prompt,
            "cached tokens exceed reported prompt tokens",
        )

    return errors


def validate_fault(r):
    errors = []

    if r["fault_exposed"] is True and not r["fault_event_ids"]:
        errors.append(
            "confirmed fault exposure has no supporting events"
        )

    return errors


def validate_grade(r):
    errors = []

    if r["parse_status"] == "ok":
        if r["extracted_answer"] is None:
            errors.append(
                "parsed grade has no extracted answer"
            )
        else:
            expected = Decimal(r["expected_answer"])
            extracted = Decimal(r["extracted_answer"])

            if r["is_correct"] != (expected == extracted):
                errors.append(
                    "correctness disagrees with numerical answers"
                )

    elif r["parse_status"] == "unparseable":
        if (
            r["extracted_answer"] is not None
            or r["is_correct"] is not False
        ):
            errors.append(
                "invalid unparseable grade"
            )

    elif r["parse_status"] == "not_evaluated":
        if (
            r["extracted_answer"] is not None
            or r["is_correct"] is not None
        ):
            errors.append(
                "unevaluated grade contains a result"
            )

    return errors


def validate_workflow(r):
    errors = []

    def check_duration(record, label):
        if exceeds_budget(record["t_start"], record["t_end"]):
            errors.append(
                f"{label}: end precedes start"
            )

        if not close_time(
            record["total_s"],
            record["t_end"] - record["t_start"],
        ):
            errors.append(
                f"{label}: duration disagrees with timestamps"
            )

    check_duration(r, "workflow")

    budget = r["workflow_deadline_s"]
    measured = None if budget is None else r["total_s"] <= budget
    if r["deadline_met"] is not measured:
        errors.append("deadline_met disagrees with observed duration and budget")

    for step in r["steps"]:
        check_duration(step, step["step_id"])

    if r["status"] == "completed":
        if r["failure_reason"] is not None:
            errors.append(
                "completed workflow has failure_reason"
            )
    elif r["failure_reason"] is None:
        errors.append(
            "failed workflow has no failure_reason"
        )

    if (
        (r["final_answer"] is None)
        != (r["final_answer_step_id"] is None)
    ):
        errors.append(
            "final answer and originating step disagree"
        )

    return errors


SEMANTIC_VALIDATORS = {
    "attempt": validate_attempt,
    "fault": validate_fault,
    "workflow": validate_workflow,
    "grade": validate_grade,
}


def validate_record(kind, record):
    """Return all detected errors for one record."""

    try:
        if not finite_numbers(record):
            return ["record contains NaN or infinity or an out-of-range number"]

        structural = list(get_validator(kind).iter_errors(record))
    except RecursionError:
        return ["record is nested too deeply"]

    if structural:
        return [
            f"{'.'.join(map(str, e.absolute_path)) or '<record>'}: "
            f"{e.message}"
            for e in structural
        ]

    return SEMANTIC_VALIDATORS[kind](record)
