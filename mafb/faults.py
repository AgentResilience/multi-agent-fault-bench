"""Post-run fault evidence: join proxy and process-stop logs onto attempts.

Writes attempt_faults.jsonl (Attempt Log section 3.1; schemas/attempt_faults.schema.json),
one row per attempt, without touching attempts.jsonl. Proxy events are joined by the
attempt_id the proxy read from X-Attempt-ID (Interface doc 6.1), never by time.
Process-stop events (Interface doc 6.4) cannot carry an attempt ID, so they are joined
by time: an attempt on the stopped endpoint is exposed if it overlaps the window from
process_stop to model_loaded (or to server_ready, process_start or the end of the log,
whichever is the first one recorded). Their times must come from the same clock as the
attempts, so run process_stop.py on the client's machine or a clock-synced one.

Per attempt:
  reached_server   true if the proxy forwarded the request upstream (request_forwarded)
                   and did not drop the rest of it (request_dropped_client_left: the
                   server got an incomplete request it cannot answer), false if the proxy
                   saw the attempt but never forwarded all of it, null if no proxy log
                   saw the attempt
  fault_event_ids  fault events tagged with the attempt, plus overlapping process-stop
                   windows (their process_stop event IDs)
  fault_rule_ids   event-aligned rules that fired for the attempt
  fault_exposed    true if a fault actually touched the attempt, false if a proxy saw it
                   and nothing did, null if there is no evidence either way

A rule_fired event is the proxy's decision. For reset_after_events and
stall_after_events, the attempt is exposed only if the cut was applied
(conn_reset_by_rule / conn_stalled_by_rule); otherwise the proxy logs rule_not_applied
with the reason (e.g. fewer than n content events, or the client had already left).
Events of a connection cut before its X-Attempt-ID line arrived are still joined when
its X-Fault-Key line did (tag_source "partial"). Events with neither ("unavailable")
cannot be attributed; unattributed_fault_events() counts them so a report can say so. Constant impairments from the fault config (delay, jitter, bandwidth,
traces) are a property of the condition, not events, and do not set fault_exposed.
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
# Rule actions whose firing is itself the fault (no later cut event).
IMMEDIATE_ACTIONS = {"refuse", "blackhole", "delay_first_byte_ms"}
PROCESS_WINDOW_END = ("model_loaded", "server_ready", "process_start")


class JoinError(ValueError):
    pass


REQUIRED_COLUMNS = {"epoch_s", "event", "detail", "event_id", "attempt_id", "fault_key"}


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


def process_windows(rows):
    """[(event_id, start, end)] for each process_stop in a process-stop log, in order.

    A window ends at model_loaded, else server_ready, else process_start, else the next
    process_stop (or never, for the last one). A stop that failed (process_stop_failed)
    opens no window; after server_not_ready the window stays open until the next stop."""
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
        elif current is not None and row["event"] == "server_not_ready":
            current["ends"].clear()               # still down: the window stays open
            current["not_ready"] = True
        elif (current is not None and row["event"] in PROCESS_WINDOW_END
              and not current.get("not_ready")):
            current["ends"].setdefault(row["event"], float(row["epoch_s"]))
    if current is not None:
        close(math.inf)
    return windows


def join(attempts, proxy_logs, process_logs=None):
    """attempt_faults rows, in attempt order.

    attempts: attempt records (dicts). proxy_logs: lists of event rows, one per proxy.
    process_logs: {endpoint name: list of event rows} from process_stop.py."""
    attempts = list(attempts)
    ids_ = [a["attempt_id"] for a in attempts]
    if len(set(ids_)) != len(ids_):
        dup = next(i for i in ids_ if ids_.count(i) > 1)
        raise JoinError(f"attempt {dup} appears more than once in attempts.jsonl")
    # A fault key is the attempt ID without the run ID, so within one run it also
    # identifies the attempt when only the X-Fault-Key line arrived.
    by_key = {a["fault_key"]: a["attempt_id"] for a in attempts}
    if len(by_key) != len(attempts):
        raise JoinError("two attempts share a fault key; is attempts.jsonl from one run?")
    by_attempt, seen_ids = {}, set()
    for rows in proxy_logs:
        for row in rows:
            eid = row["event_id"]
            if eid in seen_ids:
                raise JoinError(f"event_id {eid} appears twice; give each proxy its own --name")
            seen_ids.add(eid)
            aid = row["attempt_id"]
            if not aid and row["fault_key"]:
                aid = by_key.get(row["fault_key"])
                if aid is None:
                    raise JoinError(f"proxy events for fault key {row['fault_key']} match no "
                                    "attempt in attempts.jsonl; are the logs from another run?")
            if aid:
                by_attempt.setdefault(aid, []).append(row)
    windows = {}
    endpoints = sorted({a["endpoint"] for a in attempts})
    for endpoint, rows in (process_logs or {}).items():
        if attempts and endpoint not in endpoints:
            raise JoinError(f"process-stop log for endpoint {endpoint!r}, but the attempts use "
                            f"{', '.join(endpoints)}")
        for row in rows:
            if row["event_id"] in seen_ids:
                raise JoinError(f"event_id {row['event_id']} appears twice")
            seen_ids.add(row["event_id"])
        windows[endpoint] = process_windows(rows)

    known = {a["attempt_id"] for a in attempts}
    strays = sorted(set(by_attempt) - known)
    if strays:
        raise JoinError(f"proxy events for attempts not in attempts.jsonl, e.g. {strays[0]}; "
                        "are the logs from another run?")

    out = []
    for a in attempts:
        aid, events = a["attempt_id"], by_attempt.get(a["attempt_id"], [])
        for row in events:
            # A partial head may carry the attempt ID without the fault key yet.
            if row["fault_key"] and row["fault_key"] != a["fault_key"]:
                raise JoinError(f"{aid}: proxy fault_key {row['fault_key']!r} does not match "
                                f"the attempt's {a['fault_key']!r}")
        event_ids, rule_ids, exposed = [], [], False
        for row in events:
            kind = row["event"]
            if kind == "rule_not_applied":
                event_ids.append(row["event_id"])  # evidence, but no fault reached it
            elif kind == "rule_fired":
                event_ids.append(row["event_id"])
                if row["rule_id"] not in rule_ids:
                    rule_ids.append(row["rule_id"])
                try:
                    action = json.loads(row["detail"] or "{}").get("action")
                except (ValueError, AttributeError):
                    raise JoinError(f"event {row['event_id']}: unreadable rule_fired detail") from None
                exposed |= action in IMMEDIATE_ACTIONS
            elif kind in EXPOSING_EVENTS:
                event_ids.append(row["event_id"])
                exposed = True
        t_start, t_end = a["t_start"], a["t_end"]
        for eid, start, end in windows.get(a["endpoint"], []):
            if t_start < end and start < t_end:
                event_ids.append(eid)
                exposed = True
        seen = bool(events)
        out.append({
            "attempt_id": aid,
            "fault_key": a["fault_key"],
            "reached_server": (
                any(r["event"] == "request_forwarded" for r in events)
                and not any(r["event"] == "request_dropped_client_left" for r in events)
                if seen else None),
            "fault_event_ids": event_ids,
            "fault_rule_ids": rule_ids,
            "fault_exposed": True if exposed else (False if seen else None),
        })
    return out


def unattributed_fault_events(proxy_logs):
    """Fault events on connections whose attempt could not be identified."""
    return sum(1 for rows in proxy_logs for r in rows
               if r["event"] in EXPOSING_EVENTS and not r["attempt_id"] and not r["fault_key"])


def clock_check(attempts, proxy_logs, process_logs=()):
    """How well the logs share the attempts' timeline, for the process-stop time join.

    anchor_gap_s: the largest difference between the clock anchors the proxy and
    process-stop logs recorded (0 when they all share MAFB_CLOCK_ANCHOR; None if no log
    recorded one). proxy_skew_s: how far, at most, a request_forwarded event falls
    outside its attempt's [t_start, t_end] (None without such events); small values
    (scheduling, milliseconds) are normal, larger ones mean the client's timeline
    differs from the proxy's."""
    offsets = []
    for rows in [*proxy_logs, *process_logs]:
        for row in rows:
            if row["event"] in ("proxy_start", "script_start") and row.get("detail"):
                anchor = json.loads(row["detail"]).get("clock_anchor")
                if anchor:
                    wall, perf_time = (float(x) for x in anchor.split(":"))
                    offsets.append(wall - perf_time)
                break
    by_id = {a["attempt_id"]: a for a in attempts}
    skews = []
    for rows in proxy_logs:
        for row in rows:
            a = by_id.get(row["attempt_id"])
            if row["event"] == "request_forwarded" and a is not None:
                t = float(row["epoch_s"])
                skews.append(max(a["t_start"] - t, t - a["t_end"], 0.0))
    return {"anchor_gap_s": max(offsets) - min(offsets) if offsets else None,
            "proxy_skew_s": max(skews) if skews else None}


def write_attempt_faults(run_dir, proxy_paths, process_paths=None, force=False, notes=None):
    """Join a run's logs, write <run_dir>/attempt_faults.jsonl and update the manifest's
    record_counts if there is a manifest. Returns the rows.

    Everything is read and checked before anything is written, so a failure leaves the
    run directory as it was."""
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
                {ep: read_events(p, notes) for ep, p in (process_paths or {}).items()})
    _atomic_write(target, "".join(json.dumps(r) + "\n" for r in rows))
    if isinstance(data, dict) and isinstance(data.get("record_counts"), dict):
        data["record_counts"]["attempt_faults.jsonl"] = len(rows)
        _atomic_write(manifest, json.dumps(data, indent=2) + "\n")
    return rows


def _atomic_write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
