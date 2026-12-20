"""Post-run fault evidence: join proxy and process-stop logs onto attempts.

Writes attempt_faults.jsonl (Attempt Log section 3.1; schemas/attempt_faults.schema.json),
one row per attempt, without touching attempts.jsonl.

Proxy events are joined by the attempt_id the proxy read from X-Attempt-ID (Interface
doc 6.1), never by time. An event that has only a fault key (its connection was cut
before the X-Attempt-ID line arrived) is joined through the fault key, which is unique
within a run, but only if it lies within the attempt's own time span (give or take
PROVENANCE_TOLERANCE_S): fault keys repeat across runs, so an event from another run
must not be taken for this one. Events that cannot be attributed are counted, not
guessed.

Process-stop events (Interface doc 6.4) cannot carry an attempt ID, so they are joined
by time: an attempt on the stopped endpoint is exposed if it overlaps the window from
process_stop to the verified recovery (model_loaded, else server_ready). Launching the
start command is not recovery: without a verified recovery the window stays open until
the next stop (or for good). Because this compares times across processes, the join
refuses to run unless every log shares one clock anchor (MAFB_CLOCK_ANCHOR) and the
proxy's times agree with the attempts', and unless each process-stop log was written
for the endpoint it is given for.

Per attempt:
  reached_server   true if the complete request went upstream (request_complete), false
                   if the proxy's record of the connection is complete (conn_end) and
                   the request went up partly or not at all, null if that is unknown
                   (no proxy saw the attempt, a truncated log, or a request whose length
                   the proxy could not tell)
  fault_event_ids  fault events tagged with the attempt, plus overlapping process-stop
                   windows (their process_stop event IDs)
  fault_rule_ids   event-aligned rules that fired for the attempt
  fault_exposed    true if a fault reached the attempt; false only if the evidence is
                   complete (the connection's conn_end, and an outcome for every reset
                   or stall rule that fired) and shows none; null otherwise

A rule_fired event is the proxy's decision. For reset_after_events and
stall_after_events the attempt is exposed only if the cut was applied
(conn_reset_by_rule / conn_stalled_by_rule); rule_not_applied (with its reason) means
it was not, and a missing outcome leaves the attempt unknown. Constant impairments from
the fault config (delay, jitter, bandwidth, traces) are a property of the condition,
not events, and do not set fault_exposed.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

# Proxy events that are a fault reaching the attempt.
EXPOSING_EVENTS = {
    "refused_in_outage",          # wall-clock reset window: new connection refused
    "conn_reset_by_outage",       # wall-clock reset window or blackhole_end=reset
    "held_in_outage",             # new connection held at the blackhole gate
    "conn_frozen_by_outage",      # open connection frozen at the blackhole gate
    "client_left_while_held",
    "conn_reset_by_rule",
    "conn_stalled_by_rule",
    "upstream_connect_failed",    # the server was not reachable (e.g. process stopped)
    "conn_reset_by_proxy_stop",   # still held or stalled when the proxy was stopped
}
IMMEDIATE_ACTIONS = {"refuse", "blackhole", "delay_first_byte_ms"}   # firing is the fault
CUT_ACTIONS = {"reset_after_events", "stall_after_events"}          # need an outcome
CUT_OUTCOMES = {"conn_reset_by_rule", "conn_stalled_by_rule", "rule_not_applied"}
PROCESS_WINDOW_END = ("model_loaded", "server_ready")               # verified recovery
PROVENANCE_TOLERANCE_S = 5.0
MAX_ANCHOR_GAP_S = 0.001
MAX_PROXY_SKEW_S = 0.05
REQUIRED_COLUMNS = {"epoch_s", "event", "detail", "event_id", "attempt_id", "fault_key"}


class JoinError(ValueError):
    pass


def read_events(path, notes=None):
    """Rows of a proxy or process-stop event log.

    A last line without its line ending (the writer was killed mid-row) is dropped, and
    a note is added to notes if given; any other damage is a JoinError."""
    with open(path, newline="", encoding="utf-8") as f:
        text = f.read()
    reader = csv.DictReader(text.splitlines(keepends=True))
    columns = set(reader.fieldnames or ())
    if not columns:
        raise JoinError(f"{path}: empty file, not an event log")
    missing = REQUIRED_COLUMNS - columns
    if missing:
        raise JoinError(f"{path}: not a fault event log (no {', '.join(sorted(missing))} "
                        "column); was it written by an older faultproxy.py?")
    rows = list(reader)
    if rows and not text.endswith(("\n", "\r")):
        rows.pop()
        if notes is not None:
            notes.append(f"{path}: dropped an incomplete last line (the writer was stopped "
                         "mid-row)")
    for n, row in enumerate(rows, 2):
        if None in row.values() or None in row:
            raise JoinError(f"{path}, line {n}: wrong number of columns")
    return rows


def _detail(row):
    try:
        detail = json.loads(row["detail"] or "{}")
    except ValueError:
        detail = None
    if not isinstance(detail, dict):
        raise JoinError(f"event {row['event_id']}: unreadable {row['event']} detail")
    return detail


def process_windows(rows):
    """[(event_id, start, end)] for each process_stop in a process-stop log, in order.

    A window ends at the verified recovery: model_loaded, else server_ready. Without
    one (the start failed, the server never answered, or the log ends) it stays open
    until the next process_stop, or for good. A stop that failed opens no window."""
    windows, current = [], None

    def close(fallback):
        ends = current["ends"]
        end = next((ends[e] for e in PROCESS_WINDOW_END if e in ends), fallback)
        windows.append((current["id"], current["start"], end))

    for row in rows:
        if row["event"] == "process_stop":
            if current is not None:
                close(float(row["epoch_s"]))
            current = {"id": row["event_id"], "start": float(row["epoch_s"]), "ends": {}}
        elif current is not None and row["event"] == "process_stop_failed":
            current = None                        # the server was never stopped
        elif current is not None and row["event"] in PROCESS_WINDOW_END:
            current["ends"].setdefault(row["event"], float(row["epoch_s"]))
    if current is not None:
        close(math.inf)
    return windows


def _anchor_offset(rows, start_event):
    for row in rows:
        if row["event"] == start_event:
            anchor = _detail(row).get("clock_anchor")
            if not anchor:
                return None
            try:
                wall, perf_time = (float(x) for x in anchor.split(":"))
            except ValueError:
                raise JoinError(f"event {row['event_id']}: unreadable clock_anchor") from None
            return wall - perf_time
    return None


def clock_check(attempts, proxy_logs, process_logs=()):
    """How well the logs share the attempts' timeline, for the process-stop time join.

    anchor_gap_s: the largest difference between the clock anchors the logs recorded
    (0 when they share MAFB_CLOCK_ANCHOR; None if any log recorded none). proxy_skew_s:
    how far, at most, a request_forwarded event falls outside its attempt's
    [t_start, t_end] (None without such events): a few milliseconds of scheduling are
    normal, more means the client is on another timeline."""
    offsets = ([_anchor_offset(rows, "proxy_start") for rows in proxy_logs]
               + [_anchor_offset(rows, "script_start") for rows in process_logs])
    by_id = {a["attempt_id"]: a for a in attempts}
    skews = []
    for rows in proxy_logs:
        for row in rows:
            a = by_id.get(row["attempt_id"])
            if row["event"] == "request_forwarded" and a is not None:
                t = float(row["epoch_s"])
                skews.append(max(a["t_start"] - t, t - a["t_end"], 0.0))
    gap = None if not offsets or None in offsets else max(offsets) - min(offsets)
    return {"anchor_gap_s": gap, "proxy_skew_s": max(skews) if skews else None}


def check_process_logs(attempts, proxy_logs, process_logs):
    """Refuse a time join that could attribute stops wrongly (JoinError)."""
    endpoints = sorted({a["endpoint"] for a in attempts})
    for endpoint, rows in process_logs.items():
        if attempts and endpoint not in endpoints:
            raise JoinError(f"process-stop log for endpoint {endpoint!r}, but the attempts use "
                            f"{', '.join(endpoints)}")
        start = next((r for r in rows if r["event"] == "script_start"), None)
        if start is None:
            raise JoinError(f"process-stop log for {endpoint!r} has no script_start event")
        written_for = _detail(start).get("endpoint")
        if written_for != endpoint:
            raise JoinError(f"process-stop log given for {endpoint!r} was written for "
                            f"{written_for!r}")
    if not process_logs:
        return
    check = clock_check(attempts, proxy_logs, list(process_logs.values()))
    gap, skew = check["anchor_gap_s"], check["proxy_skew_s"]
    if gap is None:
        raise JoinError("a proxy or process-stop log recorded no clock anchor, so the "
                        "process-stop times cannot be aligned with the attempts")
    if gap > MAX_ANCHOR_GAP_S:
        raise JoinError(f"the proxy and process-stop logs are on different clocks (they "
                        f"differ by {gap:.3f} s); export MAFB_CLOCK_ANCHOR before starting "
                        "the run (python -m mafb.clock_anchor)")
    if skew is None:
        raise JoinError("no request reached a proxy, so the attempts' clock cannot be "
                        "checked against the process-stop log")
    if skew > MAX_PROXY_SKEW_S:
        raise JoinError(f"proxy times fall up to {skew:.3f} s outside their attempts: the "
                        "client is not on the run's clock anchor")


def join(attempts, proxy_logs, process_logs=None, report=None):
    """attempt_faults rows, in attempt order.

    attempts: attempt records (dicts). proxy_logs: lists of event rows, one per proxy.
    process_logs: {endpoint name: list of event rows} from process_stop.py; they are
    checked with check_process_logs() first. report, if given, receives
    "unattributed": the number of fault events no attempt could be identified for."""
    attempts = list(attempts)
    process_logs = process_logs or {}
    ids_ = [a["attempt_id"] for a in attempts]
    if len(set(ids_)) != len(ids_):
        dup = next(i for i in ids_ if ids_.count(i) > 1)
        raise JoinError(f"attempt {dup} appears more than once in attempts.jsonl")
    by_id = {a["attempt_id"]: a for a in attempts}
    by_key = {a["fault_key"]: a for a in attempts}
    if len(by_key) != len(attempts):
        raise JoinError("two attempts share a fault key; is attempts.jsonl from one run?")
    check_process_logs(attempts, proxy_logs, process_logs)

    by_attempt, seen_ids, unattributed = {}, set(), 0
    for rows in proxy_logs:
        for row in rows:
            eid = row["event_id"]
            if eid in seen_ids:
                raise JoinError(f"event_id {eid} appears twice; give each proxy its own --name")
            seen_ids.add(eid)
            aid = row["attempt_id"]
            if aid:
                if aid not in by_id:
                    raise JoinError(f"proxy events for attempt {aid}, which is not in "
                                    "attempts.jsonl; are the logs from another run?")
            elif row["fault_key"]:
                a = by_key.get(row["fault_key"])
                t = float(row["epoch_s"])
                if (a is not None and a["t_start"] - PROVENANCE_TOLERANCE_S <= t
                        <= a["t_end"] + PROVENANCE_TOLERANCE_S):
                    aid = a["attempt_id"]
            if aid:
                by_attempt.setdefault(aid, []).append(row)
            elif row["event"] in EXPOSING_EVENTS:
                unattributed += 1
    windows = {}
    for endpoint, rows in process_logs.items():
        for row in rows:
            if row["event_id"] in seen_ids:
                raise JoinError(f"event_id {row['event_id']} appears twice")
            seen_ids.add(row["event_id"])
        windows[endpoint] = process_windows(rows)
    if report is not None:
        report["unattributed"] = unattributed

    out = []
    for a in attempts:
        aid, events = a["attempt_id"], by_attempt.get(a["attempt_id"], [])
        for row in events:
            # A partial head may carry the attempt ID without the fault key yet.
            if row["fault_key"] and row["fault_key"] != a["fault_key"]:
                raise JoinError(f"{aid}: proxy fault_key {row['fault_key']!r} does not match "
                                f"the attempt's {a['fault_key']!r}")
        kinds = {row["event"] for row in events}
        event_ids, rule_ids, exposed, outcome_missing = [], [], False, False
        for row in events:
            kind = row["event"]
            if kind == "rule_fired":
                event_ids.append(row["event_id"])
                if row["rule_id"] not in rule_ids:
                    rule_ids.append(row["rule_id"])
                action = _detail(row).get("action")
                exposed |= action in IMMEDIATE_ACTIONS
                outcome_missing |= action in CUT_ACTIONS and not kinds & CUT_OUTCOMES
            elif kind == "rule_not_applied":
                event_ids.append(row["event_id"])  # evidence, but no fault reached it
            elif kind in EXPOSING_EVENTS:
                event_ids.append(row["event_id"])
                exposed = True
        for eid, start, end in windows.get(a["endpoint"], []):
            if a["t_start"] < end and start < a["t_end"]:
                event_ids.append(eid)
                exposed = True
        ends = [row for row in events if row["event"] == "conn_end"]
        if "request_complete" in kinds:
            reached = True
        elif ends:
            reached = {"complete": True, "partial": False, "none": False}.get(
                _detail(ends[-1]).get("request"))
        else:
            reached = None
        out.append({
            "attempt_id": aid,
            "fault_key": a["fault_key"],
            "reached_server": reached,
            "fault_event_ids": event_ids,
            "fault_rule_ids": rule_ids,
            "fault_exposed": True if exposed else (
                False if ends and not outcome_missing else None),
        })
    return out


def write_attempt_faults(run_dir, proxy_paths, process_paths=None, force=False, notes=None,
                         report=None):
    """Join a run's logs, write <run_dir>/attempt_faults.jsonl and update the manifest's
    record_counts if there is a manifest. Returns the rows.

    Everything is read and checked (including the clock and provenance checks) before
    anything is written, so a failure leaves the run directory as it was."""
    run_dir = Path(run_dir)
    target = run_dir / "attempt_faults.jsonl"
    if target.exists() and not force:
        raise JoinError(f"{target} exists; pass force=True (--force) to replace it")
    attempts = []
    with open(run_dir / "attempts.jsonl", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    attempts.append(json.loads(line))
                except ValueError:
                    raise JoinError(f"attempts.jsonl, line {n}: not valid JSON") from None
    manifest, data = run_dir / "manifest.json", None
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except ValueError:
            raise JoinError(f"{manifest}: not valid JSON") from None
    rows = join(attempts, [read_events(p, notes) for p in proxy_paths],
                {ep: read_events(p, notes) for ep, p in (process_paths or {}).items()},
                report)
    _atomic_write(target, "".join(json.dumps(r) + "\n" for r in rows))
    if isinstance(data, dict) and isinstance(data.get("record_counts"), dict):
        data["record_counts"]["attempt_faults.jsonl"] = len(rows)
        _atomic_write(manifest, json.dumps(data, indent=2) + "\n")
    return rows


def _atomic_write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
