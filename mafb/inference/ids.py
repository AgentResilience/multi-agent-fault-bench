"""Deterministic IDs and seeded fault decisions (interface doc sections 3 and 6.3).

    workflow_id = "<run_id>/<task_id>/r<rep>"
    step_id     = "<workflow_id>/<role><k>"        k = semantic retries of this role so far
    attempt_id  = "<step_id>/a<i>"                 i = 0, 1, ... within the step
    fault_key   = attempt_id without "<run_id>/"   same on every machine and every run
"""
from __future__ import annotations

import hashlib
import json


def workflow_id(run_id: str, task_id: str, rep: int) -> str:
    for part in (run_id, task_id):
        if "/" in part:
            raise ValueError(f"'/' is not allowed in IDs: {part!r}")
    return f"{run_id}/{task_id}/r{rep}"


def step_id(workflow_id: str, role: str, k: int = 0) -> str:
    return f"{workflow_id}/{role}{k}"


def attempt_id(step_id: str, index: int) -> str:
    return f"{step_id}/a{index}"


def fault_key(attempt_id: str, run_id: str) -> str:
    prefix = run_id + "/"
    if not attempt_id.startswith(prefix):
        raise ValueError(f"attempt_id {attempt_id!r} does not start with run_id {run_id!r}")
    return attempt_id[len(prefix):]


def fault_fires(seed: int, rule_id: str, fault_key: str, p: float) -> bool:
    """Seeded, order-independent decision: SHA-256(seed, rule_id, fault_key) < p."""
    h = hashlib.sha256(f"{seed}|{rule_id}|{fault_key}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64          # uniform in [0, 1)
    return u < p


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def prompt_sha256(messages: list) -> str:
    return sha256_text(json.dumps(messages, sort_keys=True, ensure_ascii=False))
