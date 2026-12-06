"""Inference layer: shared types, IDs, the attempt log writer and the mock client.

The workflow runner imports only from here:

    from mafb.inference import (Endpoint, StepContext, Limits, Single, EdgeFirst,
                                StepResult, AttemptRecord, InferenceClient,
                                MockInferenceClient, AttemptLogWriter, ids)
"""
from . import ids
from .types import (SCHEMA_VERSION, AttemptRecord, EdgeFirst, Endpoint,
                    InferenceClient, Limits, Single, StepContext, StepResult)
from .log import AttemptLogWriter
from .mock import MockInferenceClient

__all__ = ["SCHEMA_VERSION", "AttemptRecord", "EdgeFirst", "Endpoint", "InferenceClient",
           "Limits", "Single", "StepContext", "StepResult", "AttemptLogWriter",
           "MockInferenceClient", "ids"]
