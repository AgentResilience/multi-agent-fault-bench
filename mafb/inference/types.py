"""Shared types for the runner <-> inference boundary.

Source of truth for the interface: "Inference Interface and Measurement" design doc, section 3.
Source of truth for record fields: "Attempt Log" design doc, section 3.
Fault fields (reached_server, fault_event_ids, ...) are NOT here: they live in
attempt_faults.jsonl, written after the run by analyze_faults.py (Attempt Log section 3.1).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import List, Literal, Optional, Protocol, Union

SCHEMA_VERSION = "0.2"      # must match the Attempt Log doc, section 3

ROLES = ("planner", "worker", "checker", "single")
Role = Literal["planner", "worker", "checker", "single"]
Status = Literal["ok", "aborted", "transport_error", "http_error", "protocol_error"]
FailureReason = Literal["all_attempts_failed", "deadline_exhausted"]


@dataclass(frozen=True)
class Endpoint:
    name: str              # "edge_cpu" | "edge_gpu" | "cloud"
    url: str               # through the fault proxy, never direct
    model: str             # e.g. "qwen2.5:1.5b"

    def __post_init__(self):
        for f in ("name", "url", "model"):
            v = getattr(self, f)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"Endpoint.{f} must be a non-empty string, got {v!r}")


@dataclass(frozen=True)
class StepContext:
    """Filled in by the workflow runner. Build IDs with mafb.inference.ids."""
    run_id: str
    workflow_id: str       # ids.workflow_id(run_id, task_id, rep)
    task_id: str
    step_id: str           # ids.step_id(workflow_id, role, k); k counts semantic retries
    role: Role
    semantic_retry_of: Optional[str] = None

    def __post_init__(self):
        # Catches runner bugs at the call site instead of in the validator afterwards.
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {self.role!r}")
        wf = re.fullmatch(re.escape(self.run_id) + "/" + re.escape(self.task_id) + r"/r\d+",
                          self.workflow_id)
        if not wf:
            raise ValueError(f"workflow_id {self.workflow_id!r} does not match "
                             f"'<run_id>/<task_id>/r<rep>' for run {self.run_id!r}, "
                             f"task {self.task_id!r} (use ids.workflow_id)")
        if not re.fullmatch(re.escape(self.workflow_id) + "/" + self.role + r"\d+",
                            self.step_id):
            raise ValueError(f"step_id {self.step_id!r} does not match "
                             f"'<workflow_id>/{self.role}<k>' (use ids.step_id)")
        if self.semantic_retry_of is not None:
            if (not self.semantic_retry_of.startswith(self.workflow_id + "/")
                    or self.semantic_retry_of == self.step_id):
                raise ValueError(f"semantic_retry_of {self.semantic_retry_of!r} must be an "
                                 f"earlier step_id of workflow {self.workflow_id!r}")


@dataclass(frozen=True)
class Limits:
    ttft_deadline_s: Optional[float] = 2.0   # no first token by then: abort (edge only)
    stream_idle_s: Optional[float] = 10.0    # max gap between content events
    read_timeout_s: float = 120.0            # transport limit, last resort
    connect_timeout_s: float = 5.0
    step_deadline_s: Optional[float] = None  # budget for the whole step, incl. fallback
    # Defaults are placeholders until calibrated on the live baseline.

    def __post_init__(self):
        for f in ("ttft_deadline_s", "stream_idle_s", "read_timeout_s", "connect_timeout_s",
                  "step_deadline_s"):
            v = getattr(self, f)
            if v is None and f not in ("read_timeout_s", "connect_timeout_s"):
                continue
            if (isinstance(v, bool) or not isinstance(v, (int, float))
                    or not math.isfinite(v) or v <= 0):
                raise ValueError(f"Limits.{f} must be a finite number > 0"
                                 f"{'' if f in ('read_timeout_s', 'connect_timeout_s') else ' or None'}"
                                 f", got {v!r}")


@dataclass(frozen=True)
class Single:
    endpoint: Endpoint


@dataclass(frozen=True)
class EdgeFirst:
    edge: Endpoint
    cloud: Endpoint        # at most one fallback per step

    def __post_init__(self):
        if self.edge.name == self.cloud.name:
            raise ValueError(f"EdgeFirst needs two different endpoints, got "
                             f"{self.edge.name!r} twice")


Policy = Union[Single, EdgeFirst]   # v1: the same policy for every role


@dataclass
class AttemptRecord:
    """One line of attempts.jsonl. Unknown values are None, never 0."""
    # meta and IDs
    schema_version: str
    run_id: str
    workflow_id: str
    task_id: str
    step_id: str
    role: str
    semantic_retry_of: Optional[str]
    attempt_index: int
    attempt_id: str
    fault_key: str
    # routing
    policy: str                      # "single" | "edge_first"
    endpoint: str
    model: str
    retry_reason: str                # "none" | "endpoint_fallback"
    # limits in force
    ttft_deadline_s: Optional[float]
    stream_idle_s: Optional[float]
    read_timeout_s: float
    connect_timeout_s: float
    step_deadline_s: Optional[float]
    # request
    max_tokens: int
    temperature: float
    prompt_sha256: str
    # timing (epoch seconds; durations in seconds)
    t_start: float
    t_headers: Optional[float] = None
    t_first_token: Optional[float] = None
    t_last_token: Optional[float] = None
    t_end: Optional[float] = None
    ttft_s: Optional[float] = None
    total_s: Optional[float] = None
    tpot_s: Optional[float] = None
    tpot_basis: Optional[str] = None  # "reported_tokens" | "chunks"
    # outcome
    status: Status = "ok"
    error_kind: Optional[str] = None
    error_class: Optional[str] = None
    error_msg: Optional[str] = None
    http_status: Optional[int] = None
    cancelled_by_client: bool = False
    finish_reason: Optional[str] = None
    # content
    content: str = ""
    content_complete: bool = False
    content_sha256: str = ""
    n_chunks: int = 0                # parsed SSE content events, not TCP reads
    # tokens (computed = client-observable estimates)
    prompt_tokens_reported: Optional[int] = None
    prompt_tokens_cached_reported: Optional[int] = None
    completion_tokens_reported: Optional[int] = None
    prompt_tokens_computed: Optional[int] = None
    completion_tokens_computed: Optional[int] = None
    token_source: Optional[str] = None   # "reported" | "computed" | "both" | "none"
    tokenizer_id: Optional[str] = None
    # bytes
    req_bytes: int = 0
    resp_bytes: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StepResult:
    status: Literal["ok", "failed"]
    content: Optional[str]           # text of the successful attempt; None if failed
    served_by: Optional[str]         # endpoint name of the successful attempt
    failure_reason: Optional[FailureReason] = None
    attempts: List[AttemptRecord] = field(default_factory=list)


class InferenceClient(Protocol):
    def complete(self, messages: List[dict], ctx: StepContext, policy: Policy,
                 limits: Limits, max_tokens: int = 256,
                 temperature: float = 0.0) -> StepResult: ...
