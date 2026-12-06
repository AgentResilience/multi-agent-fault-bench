"""Append-only, thread-safe writer for attempts.jsonl."""
from __future__ import annotations

import json
import os
import threading

from .types import AttemptRecord


class AttemptLogWriter:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._f = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, rec: AttemptRecord) -> None:
        # allow_nan=False: NaN/inf are not valid JSON, so fail loudly instead of writing them
        line = json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=False)
        with self._lock:
            if self._f.closed:
                raise ValueError(f"attempt log {self.path!r} is already closed")
            self._f.write(line + "\n")
            self._f.flush()            # a crash loses at most the attempt in progress

    def close(self) -> None:           # safe to call more than once
        with self._lock:
            if not self._f.closed:
                self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
