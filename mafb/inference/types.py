"""Shared types for the runner <-> inference boundary.

Source of truth for the interface: "Inference Interface and Measurement" design doc, section 3.
Source of truth for record fields: "Attempt Log" design doc, section 3.
Fault fields (reached_server, fault_event_ids, ...) are NOT here: they live in
attempt_faults.jsonl, written after the run by analyze_faults.py (Attempt Log section 3.1).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Literal, Optional, Protocol, Union

SCHEMA_VERSION = "0.3"

Role = Literal["planner", "worker", "checker", "single"]
Status = Literal["ok", "aborted", "transport_error", "http_error", "protocol_error"]
FailureReason = Literal["all_attempts_failed", "deadline_exhausted"]


@dataclass(frozen=True)
class Endpoint:
    name: str              # "edge_cpu" | "edge_gpu" | "cloud"
    url: str               # through the fault proxy, never direct
    model: str             # e.g. "qwen2.5:1.5b"


@dataclass(frozen=True)
class StepContext:
    """Filled in by the workflow runner. Build IDs with mafb.inference.ids."""
    run_id: str
    workflow_id: str       # ids.workflow_id(run_id, task_id, rep)
    task_id: str
    step_id: str           # ids.step_id(workflow_id, role, k); k counts semantic retries
    role: Role
    semantic_retry_of: Optional[str] = None


@dataclass(frozen=True)
class Limits:
    ttft_deadline_s: Optional[float] = 2.0   # no first token by then: abort (edge only)
    stream_idle_s: Optional[float] = 10.0    # max gap between content events
    read_timeout_s: float = 120.0            # transport limit, last resort
    connect_timeout_s: float = 5.0
    step_deadline_s: Optional[float] = None  # budget for the whole step, incl. fallback
    # Defaults are placeholders until calibrated on the live baseline.


@dataclass(frozen=True)
class Single:
    endpoint: Endpoint


@dataclass(frozen=True)
class EdgeFirst:
    edge: Endpoint
    cloud: Endpoint        # at most one fallback per step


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
