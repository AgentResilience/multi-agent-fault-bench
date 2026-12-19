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

One anchor for several processes: a run has more than one process on the same machine
(the client or runner, the fault proxies, process_stop.py), and each would otherwise take
its own anchor when it starts. A wall-clock jump between those starts (WSL has been seen
to step by over a second within a minute) shifts one process's timeline against another,
which matters wherever times are compared across processes, as in the process-stop join.
perf_counter is the same system-wide clock in every process on the machine (CLOCK_MONOTONIC
on Linux and WSL, QueryPerformanceCounter on Windows), so processes can share the anchor:
if the MAFB_CLOCK_ANCHOR environment variable is set ("<wall>:<perf>", as printed by
`python -m mafb.clock_anchor`), it is used instead of a new reading. run_all.py passes its
anchor to the proxies it starts; for processes started by hand, export it once in the
shell first. It is refused if it cannot come from this machine and boot.

Use perf() for measuring and deadlines, and to_epoch() only when writing a timestamp:

    from mafb.inference import clock
    t0 = clock.perf()
    ...
    record["t_start"] = clock.to_epoch(t0)
"""

import math
import os
import time

ENV = "MAFB_CLOCK_ANCHOR"
MAX_DRIFT_S = 600       # a shared anchor further than this from the wall clock is refused


def _read_anchor():
    shared = os.environ.get(ENV, "").strip()
    if not shared:
        return time.time(), time.perf_counter(), False   # the one wall-clock read
    try:
        wall, perf_time = (float(x) for x in shared.split(":"))
    except ValueError:
        raise RuntimeError(f"{ENV}={shared!r}: expected '<wall>:<perf>' as printed by "
                           "python -m mafb.clock_anchor") from None
    if not (math.isfinite(wall) and math.isfinite(perf_time)):
        raise RuntimeError(f"{ENV}={shared!r}: not finite numbers")
    now_perf, now_wall = time.perf_counter(), time.time()
    if perf_time > now_perf or abs(wall + (now_perf - perf_time) - now_wall) > MAX_DRIFT_S:
        raise RuntimeError(f"{ENV} does not come from this machine and boot; unset it or "
                           "export a new one (python -m mafb.clock_anchor)")
    return wall, perf_time, True


WALL_ANCHOR, PERF_ANCHOR, SHARED = _read_anchor()


def perf() -> float:
    """Seconds on the perf_counter clock; use for durations and deadlines."""
    return time.perf_counter()


def to_epoch(perf_time: float) -> float:
    """Epoch seconds for a perf_counter reading, on the process's one timeline."""
    return WALL_ANCHOR + (perf_time - PERF_ANCHOR)


def now() -> float:
    """The current time as epoch seconds, on the process's one timeline."""
    return to_epoch(time.perf_counter())


def anchor_string() -> str:
    """This process's anchor, in the MAFB_CLOCK_ANCHOR format, to pass to other processes."""
    return f"{WALL_ANCHOR!r}:{PERF_ANCHOR!r}"


def anchor_offset(anchor: str) -> float:
    """wall - perf of an anchor string: two processes share a timeline iff these match."""
    wall, perf_time = (float(x) for x in anchor.split(":"))
    return wall - perf_time
