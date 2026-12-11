"""One timestamp anchor per process (Interface doc section 4.1).

time.time() is read once, when this module is first imported, together with
time.perf_counter(). Every epoch timestamp written by the inference client, the mock and
the workflow runner is that wall time plus a perf_counter difference:

    to_epoch(p) = WALL_ANCHOR + (p - PERF_ANCHOR)

Why one anchor for everything: records are checked against each other (an attempt must
lie inside its step, attempts of a step must not overlap). If each component read
time.time() on its own, a wall-clock jump during a run (WSL time sync, the laptop waking
from sleep, an NTP step) would shift some timestamps and not others, and a valid run
would fail validation. perf_counter never jumps, so with one anchor all timestamps of a
process stay on one consistent timeline. The cost is that a process's timestamps do not
follow a wall-clock correction made after it started, which is fine for runs of hours.

Use perf() for measuring and deadlines, and to_epoch() only when writing a timestamp:

    from mafb.inference import clock
    t0 = clock.perf()
    ...
    record["t_start"] = clock.to_epoch(t0)
"""

import time

WALL_ANCHOR = time.time()                # the one wall-clock read of the process
PERF_ANCHOR = time.perf_counter()


def perf() -> float:
    """Seconds on the perf_counter clock; use for durations and deadlines."""
    return time.perf_counter()


def to_epoch(perf_time: float) -> float:
    """Epoch seconds for a perf_counter reading, on the process's one timeline."""
    return WALL_ANCHOR + (perf_time - PERF_ANCHOR)


def now() -> float:
    """The current time as epoch seconds, on the process's one timeline."""
    return to_epoch(time.perf_counter())
