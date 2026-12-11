"""Inference layer: shared types, IDs, the attempt log writer, the mock and the real client.

The workflow runner imports only from here:

    from mafb.inference import (Endpoint, StepContext, Limits, Single, EdgeFirst,
                                StepResult, AttemptRecord, InferenceClient,
                                MockInferenceClient, OpenAIStreamClient,
                                AttemptLogWriter, clock, ids)

clock holds the process's one timestamp anchor (section 4.1): use clock.perf() for
timing and clock.to_epoch() / clock.now() for every epoch timestamp written.
"""
from . import clock, ids
from .types import (SCHEMA_VERSION, AttemptRecord, EdgeFirst, Endpoint,
                    InferenceClient, Limits, Single, StepContext, StepResult)
from .log import AttemptLogWriter
from .mock import MockInferenceClient
from .client import OpenAIStreamClient, TokenCounter

__all__ = ["SCHEMA_VERSION", "AttemptRecord", "EdgeFirst", "Endpoint", "InferenceClient",
           "Limits", "Single", "StepContext", "StepResult", "AttemptLogWriter",
           "MockInferenceClient", "OpenAIStreamClient", "TokenCounter", "clock", "ids"]
