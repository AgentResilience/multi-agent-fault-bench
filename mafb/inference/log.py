"""Append-only, thread-safe writer for attempts.jsonl."""
from __future__ import annotations

import json
import os
import threading

from .types import AttemptRecord


class AttemptLogWriter:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, rec: AttemptRecord) -> None:
        line = json.dumps(rec.to_dict(), ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()            # a crash loses at most the attempt in progress

    def close(self) -> None:
        with self._lock:
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
