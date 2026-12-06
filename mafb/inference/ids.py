"""Deterministic IDs and seeded fault decisions (interface doc sections 3 and 6.3).

    workflow_id = "<run_id>/<task_id>/r<rep>"
    step_id     = "<workflow_id>/<role><k>"        k = semantic retries of this role so far
    attempt_id  = "<step_id>/a<i>"                 i = 0, 1, ... within the step
    fault_key   = attempt_id without "<run_id>/"   same on every machine and every run
"""
from __future__ import annotations

import hashlib
import json
import math
import re


def _part(name: str, value) -> str:
    if not isinstance(value, str) or not value or "/" in value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without '/' or surrounding "
                         f"spaces, got {value!r}")
    return value


def _count(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    return value


def workflow_id(run_id: str, task_id: str, rep: int) -> str:
    return f"{_part('run_id', run_id)}/{_part('task_id', task_id)}/r{_count('rep', rep)}"


def step_id(workflow_id: str, role: str, k: int = 0) -> str:
    if not re.fullmatch(r"[a-z_]+", role or ""):
        raise ValueError(f"role must be lowercase letters (no digits or '/'), got {role!r}")
    return f"{workflow_id}/{role}{_count('k', k)}"


def attempt_id(step_id: str, index: int) -> str:
    return f"{step_id}/a{_count('index', index)}"


def fault_key(attempt_id: str, run_id: str) -> str:
    prefix = run_id + "/"
    if not attempt_id.startswith(prefix):
        raise ValueError(f"attempt_id {attempt_id!r} does not start with run_id {run_id!r}")
    return attempt_id[len(prefix):]


def fault_fires(seed: int, rule_id: str, fault_key: str, p: float) -> bool:
    """Seeded, order-independent decision: SHA-256(seed, rule_id, fault_key) < p."""
    if (isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
            or not 0.0 <= p <= 1.0):
        raise ValueError(f"p must be a probability in [0, 1], got {p!r}")
    h = hashlib.sha256(f"{seed}|{rule_id}|{fault_key}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64          # uniform in [0, 1)
    return u < p


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def prompt_sha256(messages: list) -> str:
    return sha256_text(json.dumps(messages, sort_keys=True, ensure_ascii=False))
