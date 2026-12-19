"""
Line up fault events (proxy logs) with request logs and report, per outage:

  failed        requests overlapping the outage that failed
  fell_back     requests overlapping the outage served by the cloud after an edge failure
  no_service_s  outage start -> first successful first token after it
                (how long a user saw nothing; ~ deadline for a good fallback)
  recovery_s    outage end -> first successful first token after it
                (how quickly service resumed once the fault cleared)

Reads results/manifest.jsonl written by run_all.py.

With --join, writes the per-attempt fault evidence of a workflow run instead:
attempt_faults.jsonl in the run directory, joined by attempt ID from the proxy logs
(and by time from process-stop logs); see mafb/faults.py. The manifest's record_counts
is updated, and attempts.jsonl is never modified.

Usage:
    python analyze_faults.py                     # all experiments with outages
    python analyze_faults.py --out fault_summary
    python analyze_faults.py --join RUN_DIR --proxy-log edge.csv --proxy-log cloud.csv \
        [--process-log edge_cpu=process_stop_edge.csv]
"""
import argparse
import json
import os

from mafb.faults import (JoinError, clock_check, read_events, unattributed_fault_events,
                         write_attempt_faults)


def outages_from(log_path):
    import pandas as pd                    # only the summary needs pandas, not --join
    if not log_path or not os.path.exists(log_path):
        return []
    ev = pd.read_csv(log_path)
    starts = ev[ev["event"] == "outage_start"]["epoch_s"].tolist()
    ends = ev[ev["event"] == "outage_end"]["epoch_s"].tolist()
    return list(zip(starts, ends[:len(starts)]))


def analyse(entry):
    import numpy as np
    import pandas as pd
    req = pd.read_csv(entry["requests_csv"])
    req["ok"] = (req["status"] == 200) & req["ttft_s"].notna()
    req["first_token_epoch"] = req["t_start_epoch"] + req["ttft_s"]
    rows = []
    for where, log in entry["proxy_logs"].items():
        for k, (s, e) in enumerate(outages_from(log)):
            overlap = req[(req["t_start_epoch"] < e) & (req["t_end_epoch"] > s)]
            good = req[req["ok"]]
            after_s = good[good["first_token_epoch"] >= s]["first_token_epoch"]
            after_e = good[good["first_token_epoch"] >= e]["first_token_epoch"]
            rows.append({
                "condition": entry["condition"], "strategy": entry["strategy"],
                "fault_on": where, "outage": k + 1, "duration_s": e - s,
                "requests_overlapping": len(overlap),
                "failed": int((~overlap["ok"]).sum()),
                "fell_back": int(overlap.get("fell_back", pd.Series(dtype=bool))
                                 .astype(str).str.lower().eq("true").sum()),
                "no_service_s": (after_s.min() - s) if len(after_s) else np.nan,
                "recovery_s": (after_e.min() - e) if len(after_e) else np.nan,
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="fault_summary")
    ap.add_argument("--join", metavar="RUN_DIR",
                    help="write RUN_DIR/attempt_faults.jsonl from the proxy logs")
    ap.add_argument("--proxy-log", action="append", default=[],
                    help="a proxy event log of the run (repeat for each proxy)")
    ap.add_argument("--process-log", action="append", default=[], metavar="ENDPOINT=PATH",
                    help="a process_stop.py log and the endpoint it stopped (repeatable)")
    ap.add_argument("--force", action="store_true", help="replace attempt_faults.jsonl")
    args = ap.parse_args()

    if args.join:
        return join_run(ap, args)

    import pandas as pd
    manifest = os.path.join(args.results, "manifest.jsonl")
    if not os.path.exists(manifest):
        raise SystemExit(f"{manifest} not found; run experiments with run_all.py")
    entries = [json.loads(l) for l in open(manifest) if l.strip()]
    rows = []
    for e in entries:
        if e.get("requests_csv") and os.path.exists(e["requests_csv"]):
            rows += analyse(e)
    if not rows:
        raise SystemExit("No outages found in the proxy logs.")
    per_outage = pd.DataFrame(rows)
    per_outage.to_csv(args.out + "_per_outage.csv", index=False)

    summary = per_outage.groupby(["condition", "strategy", "fault_on"]).agg(
        outages=("outage", "count"),
        failed_total=("failed", "sum"),
        fell_back_total=("fell_back", "sum"),
        no_service_p50=("no_service_s", "median"),
        no_service_max=("no_service_s", "max"),
        recovery_p50=("recovery_s", "median"),
        recovery_max=("recovery_s", "max"),
    ).reset_index()
    summary.to_csv(args.out + ".csv", index=False)
    with open(args.out + ".md", "w") as f:
        f.write("| Condition | Fault on | Outages | Failed | Fell back | No service p50 (s) | "
                "No service max | Recovery p50 (s) | Recovery max |\n|---|---|---|---|---|---|---|---|---|\n")
        for r in summary.itertuples():
            f.write(f"| {r.condition} | {r.fault_on} | {r.outages} | {r.failed_total} | "
                    f"{r.fell_back_total} | {r.no_service_p50:.2f} | {r.no_service_max:.2f} | "
                    f"{r.recovery_p50:.2f} | {r.recovery_max:.2f} |\n")
    pd.set_option("display.width", 200)
    print(summary.round(2).to_string(index=False))
    print(f"\nSaved {args.out}.csv, {args.out}.md, {args.out}_per_outage.csv")


def join_run(ap, args):
    if not args.proxy_log:
        ap.error("--join needs at least one --proxy-log")
    process = {}
    for item in args.process_log:
        endpoint, sep, path = item.partition("=")
        if not sep or not endpoint or not path:
            ap.error(f"--process-log takes ENDPOINT=PATH, got {item!r}")
        if endpoint in process:
            ap.error(f"two --process-log entries for {endpoint}")
        process[endpoint] = path
    notes = []
    try:
        rows = write_attempt_faults(args.join, args.proxy_log, process, force=args.force,
                                    notes=notes)
    except (JoinError, OSError, ValueError, KeyError) as e:
        raise SystemExit(f"join failed: {e}")
    for note in notes:
        print(f"note: {note}")
    exposed = sum(r["fault_exposed"] is True for r in rows)
    unknown = sum(r["fault_exposed"] is None for r in rows)
    held_back = sum(r["reached_server"] is False for r in rows)
    print(f"{len(rows)} attempts: {exposed} exposed to a fault, {unknown} without proxy "
          f"evidence, {held_back} never reached the server")
    proxy_logs = [read_events(p, []) for p in args.proxy_log]
    lost = unattributed_fault_events(proxy_logs)
    if lost:
        print(f"warning: {lost} fault events hit connections whose attempt is unknown "
              "(cut before any tag line arrived)")
    if process:
        with open(os.path.join(args.join, "attempts.jsonl"), encoding="utf-8") as f:
            attempts = [json.loads(line) for line in f if line.strip()]
        check = clock_check(attempts, proxy_logs,
                            [read_events(p, []) for p in process.values()])
        gap, skew = check["anchor_gap_s"], check["proxy_skew_s"]
        if gap is None or gap > 0.001:
            print("warning: the proxy and process-stop logs do not share one clock anchor"
                  + (f" (they differ by {gap:.3f} s)" if gap is not None else "")
                  + "; process-stop windows may be shifted. Export MAFB_CLOCK_ANCHOR "
                  "before starting the run (python -m mafb.clock_anchor).")
        if skew is not None and skew > 0.05:
            print(f"warning: proxy times fall up to {skew:.3f} s outside their attempts; "
                  "the client may not share the run's clock anchor.")
    print(f"Saved {os.path.join(args.join, 'attempt_faults.jsonl')}")


if __name__ == "__main__":
    main()
