"""mafb.faults and analyze_faults.py --join: attempt_faults.jsonl from the proxy logs.

Unit tests build small logs by hand; the integration test runs the workflow runner with
the real client through two fault proxies and checks that the joined run validates.
"""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_inference_types import check_invariants  # noqa: F401  (puts the repo on sys.path)

from fake_openai_server import FakeOpenAIServer
from mafb import faults
from mafb.inference import SCHEMA_VERSION, EdgeFirst, Endpoint, Limits, OpenAIStreamClient, ids
from mafb.tasks import Task
from mafb.validate import validate_record, validate_run_directory
from mafb.workflow import run_batch
from test_faultproxy import RunningProxy

ROOT = Path(__file__).resolve().parent.parent
AID = "run/t1/r0/worker0/a0"
KEY = "t1/r0/worker0/a0"


def attempt(aid=AID, endpoint="edge_cpu", t_start=100.0, t_end=101.0):
    return {"attempt_id": aid, "fault_key": aid.split("/", 1)[1], "endpoint": endpoint,
            "t_start": t_start, "t_end": t_end}


ANCHOR = "1000.0:0.0"          # a shared clock anchor, as MAFB_CLOCK_ANCHOR would give


class Log:
    """Proxy-style event rows with unique IDs."""

    def __init__(self, name="edge", anchor=ANCHOR):
        self.name, self.rows = name, []
        if anchor is not None:
            self.add("proxy_start", detail=json.dumps({"name": name, "clock_anchor": anchor}),
                     t=90.0)

    def add(self, event, aid="", detail="", rule_id="", t=100.5, key=None):
        self.rows.append({"epoch_s": str(t), "event": event, "detail": detail, "conn": "0",
                          "event_id": f"{self.name}:{len(self.rows) + 1}", "attempt_id": aid,
                          "fault_key": (aid.split("/", 1)[1] if aid else "") if key is None
                          else key, "rule_id": rule_id})
        return self.rows[-1]["event_id"]

    def end(self, aid=AID, request="complete"):
        """conn_end: the connection's record is complete."""
        return self.add("conn_end", aid, json.dumps({"request": request}), t=100.9)

    def clean(self, aid=AID):
        for e in ("conn_open", "request_forwarded", "request_complete", "conn_close"):
            self.add(e, aid)
        self.end(aid)
        return self


class StopLog(Log):
    """process_stop.py-style rows."""

    def __init__(self, endpoint="edge_cpu", anchor=ANCHOR):
        super().__init__("stop", anchor=None)
        self.add("script_start", detail=json.dumps({"endpoint": endpoint,
                                                     "clock_anchor": anchor}), t=95.0)


def fired(log, action, rule="r1", aid=AID, **param):
    return log.add("rule_fired", aid, json.dumps({"action": action, "p": 1, **param}), rule)


class TestJoin(unittest.TestCase):

    def one(self, proxy_rows, process=None, a=None):
        row, = faults.join([a or attempt()], [proxy_rows], process)
        self.assertEqual(validate_record("fault", row), [])
        return row

    def test_no_proxy_evidence_is_unknown(self):
        row = self.one([])
        self.assertEqual((row["reached_server"], row["fault_exposed"]), (None, None))
        self.assertEqual((row["fault_event_ids"], row["fault_rule_ids"]), ([], []))
        self.assertEqual(row["fault_key"], KEY)

    def test_clean_attempt(self):
        row = self.one(Log().clean().rows)
        self.assertEqual((row["reached_server"], row["fault_exposed"]), (True, False))
        self.assertEqual(row["fault_event_ids"], [])

    def test_reached_server_needs_the_complete_request(self):
        # request_forwarded only says the first bytes went up.
        for request, reached in (("partial", False), ("none", False), ("unknown", None)):
            with self.subTest(request=request):
                log = Log()
                log.add("conn_open", AID)
                log.add("request_forwarded", AID)
                log.add("conn_reset_by_outage", AID)
                log.end(request=request)
                row = self.one(log.rows)
                self.assertEqual((row["reached_server"], row["fault_exposed"]), (reached, True))

    def test_truncated_evidence_stays_unknown(self):
        # No conn_end: the log stopped before the connection's record was complete.
        log = Log()
        for e in ("conn_open", "request_forwarded"):
            log.add(e, AID)
        row = self.one(log.rows)
        self.assertEqual((row["reached_server"], row["fault_exposed"]), (None, None))
        # ...but evidence of a fault is still evidence.
        log.add("conn_reset_by_outage", AID)
        self.assertEqual(self.one(log.rows)["fault_exposed"], True)

    def test_immediate_rules(self):
        for action, param, reached in (("refuse", {}, False), ("blackhole", {}, False),
                                       ("delay_first_byte_ms", {"ms": 500}, True)):
            with self.subTest(action=action):
                log = Log()
                eid = fired(log, action, **param)
                if reached:
                    log.clean()
                else:
                    log.end(request="none")
                row = self.one(log.rows)
                self.assertEqual((row["reached_server"], row["fault_exposed"]), (reached, True))
                self.assertEqual((row["fault_event_ids"], row["fault_rule_ids"]), ([eid], ["r1"]))

    def test_cut_rules_need_their_outcome(self):
        for action, cut in (("reset_after_events", "conn_reset_by_rule"),
                            ("stall_after_events", "conn_stalled_by_rule")):
            with self.subTest(action=action):
                fired_only = Log()
                eid = fired(fired_only, action, n=20)
                fired_only.clean()
                row = self.one(fired_only.rows)               # outcome line missing
                self.assertEqual((row["fault_exposed"], row["fault_rule_ids"]), (None, ["r1"]))
                skipped = Log()
                eid = fired(skipped, action, n=20)
                skip = skipped.add("rule_not_applied", AID, '{"reason": "stream_ended"}')
                skipped.clean()
                row = self.one(skipped.rows)
                self.assertEqual((row["fault_exposed"], row["fault_event_ids"]),
                                 (False, [eid, skip]))
                applied = Log()
                eid = fired(applied, action, n=20)
                cut_id = applied.add(cut, AID)
                applied.clean()
                row = self.one(applied.rows)
                self.assertEqual((row["fault_exposed"], row["fault_event_ids"]),
                                 (True, [eid, cut_id]))

    def test_wall_clock_events(self):
        for events, request in ((["refused_in_outage"], "none"),
                                (["held_in_outage", "client_left_while_held"], "none"),
                                (["upstream_connect_failed"], "none"),
                                (["conn_open", "request_forwarded", "request_complete",
                                  "conn_frozen_by_outage"], "complete"),
                                (["conn_open", "request_forwarded", "conn_reset_by_outage"],
                                 "partial")):
            with self.subTest(events=events):
                log = Log()
                for e in events:
                    log.add(e, AID)
                log.end(request=request)
                row = self.one(log.rows)
                self.assertEqual((row["reached_server"], row["fault_exposed"]),
                                 (request == "complete", True))
                self.assertTrue(row["fault_event_ids"])

    def test_fault_key_only_events(self):
        # Only the X-Fault-Key line had arrived: joined within the attempt's time span...
        log = Log()
        log.add("refused_in_outage", key=KEY)
        log.add("conn_end", detail='{"request": "none"}', key=KEY)
        row = self.one(log.rows)
        self.assertEqual((row["fault_exposed"], row["reached_server"]), (True, False))
        # ...but fault keys repeat across runs: one from far outside it is not this run's.
        foreign = Log()
        foreign.add("refused_in_outage", key=KEY, t=5000.0)
        report = {}
        row, = faults.join([attempt()], [foreign.rows], report=report)
        self.assertEqual((row["fault_exposed"], report["unattributed"]), (None, 1))

    def test_untagged_and_global_events_are_ignored(self):
        log = Log()
        log.add("outage_start", detail='{"start_s": 1}')
        log.add("conn_open")                     # an untagged connection
        log.clean()
        self.assertEqual(self.one(log.rows)["fault_exposed"], False)

    def test_process_windows(self):
        stop = StopLog()
        s0 = stop.add("process_stop", t=100.0)
        stop.add("process_start", t=101.0)
        stop.add("server_ready", t=101.5)
        stop.add("model_loaded", t=103.0)
        s1 = stop.add("process_stop", t=200.0)
        stop.add("process_start", t=201.0)       # launched, never verified
        s2 = stop.add("process_stop", t=300.0)
        stop.add("process_start", t=301.0)
        stop.add("server_ready", t=302.0)        # no model polling: ends at server_ready
        self.assertEqual(faults.process_windows(stop.rows),
                         [(s0, 100.0, 103.0), (s1, 200.0, 300.0), (s2, 300.0, 302.0)])
        cases = [((99.0, 100.0), []),            # ends as the stop begins: not touched
                 ((99.0, 100.1), [s0]),
                 ((102.9, 104.0), [s0]),         # cold start: before the model was back
                 ((103.0, 104.0), []),
                 ((250.0, 251.0), [s1]),         # an unverified restart keeps it open
                 ((302.0, 303.0), [])]
        for (t0, t1), want in cases:
            with self.subTest(span=(t0, t1)):
                proxy = Log()
                proxy.add("request_forwarded", AID, t=t0)
                proxy.add("conn_end", AID, '{"request": "unknown"}', t=t1)
                row = self.one(proxy.rows, {"edge_cpu": stop.rows},
                               attempt(t_start=t0, t_end=t1))
                self.assertEqual([e for e in row["fault_event_ids"]
                                  if e.startswith("stop")], want)
                self.assertEqual(row["fault_exposed"], True if want else False)

    def test_process_logs_must_be_attributable(self):
        proxy = Log().clean()
        ok = StopLog()
        ok.add("process_stop", t=100.2)
        ok.add("server_ready", t=100.4)
        self.one(proxy.rows, {"edge_cpu": ok.rows})
        cases = [
            ({"cloud": ok.rows}, attempt(endpoint="cloud"), "written for 'edge_cpu'"),
            ({"edge_cpu": StopLog(anchor="1001.4:0.0").rows}, None, "differ by 1.400 s"),
            ({"edge_cpu": StopLog(anchor=None).rows}, None, "recorded no clock anchor"),
            ({"edge_cpu": ok.rows[1:]}, None, "no script_start"),
        ]
        for process, a, why in cases:
            with self.subTest(why=why), self.assertRaisesRegex(faults.JoinError, why):
                faults.join([a or attempt()], [proxy.rows], process)
        late = Log()                             # the client is on another timeline
        late.add("request_forwarded", AID, t=103.0)
        late.end()
        with self.assertRaisesRegex(faults.JoinError, "outside their attempts"):
            faults.join([attempt()], [late.rows], {"edge_cpu": ok.rows})

    def test_inconsistent_logs_are_refused(self):
        log = Log().clean()
        with self.assertRaisesRegex(faults.JoinError, "twice"):
            faults.join([attempt()], [log.rows, log.rows])
        stray = Log().clean("run/t9/r0/worker0/a0")
        with self.assertRaisesRegex(faults.JoinError, "not in attempts"):
            faults.join([attempt()], [stray.rows])
        bad = Log().clean()
        bad.rows[1]["fault_key"] = "t2/r0/worker0/a0"
        with self.assertRaisesRegex(faults.JoinError, "fault_key"):
            faults.join([attempt()], [bad.rows])
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old.csv"
            old.write_text("epoch_s,elapsed_s,event,conn,detail\n1,0,proxy_start,-1,\n")
            with self.assertRaisesRegex(faults.JoinError, "event_id"):
                faults.read_events(old)


class TestDamagedAndInconsistentInput(unittest.TestCase):
    """The join refuses or repairs explicitly; it never guesses silently."""

    HEADER = "epoch_s,elapsed_s,event,conn,detail,event_id,attempt_id,fault_key,rule_id,tag_source\r\n"

    def log_file(self, text):
        path = Path(self.tmp.name) / f"log{len(list(Path(self.tmp.name).iterdir()))}.csv"
        path.write_text(text, newline="")
        return path

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_incomplete_last_line_is_dropped_with_a_note(self):
        path = self.log_file(self.HEADER + "1.0,0,proxy_start,-1,,edge:1,,,,\r\n"
                             "1.1,0.1,conn_open,0,,edge:2,run/t1/r0/worker0/a0,t1/r0/wor")
        notes = []
        rows = faults.read_events(path, notes)
        self.assertEqual([r["event_id"] for r in rows], ["edge:1"])
        self.assertIn("incomplete last line", notes[0])

    def test_damage_elsewhere_is_refused(self):
        cases = [("", "empty file"),
                 ("run,i,status\r\n0,0,200\r\n", "not a fault event log"),
                 (self.HEADER + "1.0,0,conn_open,0\r\n1.1,0,conn_close,0,,e:2,,,,\r\n",
                  "line 2: wrong number of columns")]
        for text, why in cases:
            with self.subTest(why=why), self.assertRaisesRegex(faults.JoinError, why):
                faults.read_events(self.log_file(text))

    def test_inconsistent_runs_are_refused(self):
        with self.assertRaisesRegex(faults.JoinError, "more than once"):
            faults.join([attempt(), attempt()], [[]])
        other = attempt("run2/t1/r0/worker0/a0")
        with self.assertRaisesRegex(faults.JoinError, "share a fault key"):
            faults.join([attempt(), other], [[]])
        stop = Log("stop")
        stop.add("process_stop", t=100.0)
        with self.assertRaisesRegex(faults.JoinError, "attempts use edge_cpu"):
            faults.join([attempt()], [[]], {"edge": stop.rows})        # a typo'd endpoint
        bad = Log()
        bad.add("rule_fired", AID, "{oops", "r1")
        with self.assertRaisesRegex(faults.JoinError, "unreadable rule_fired detail"):
            faults.join([attempt()], [bad.rows])

    def test_failed_or_unready_restarts(self):
        failed = Log("stop")
        failed.add("process_stop", t=100.0)
        failed.add("process_stop_failed", t=100.01)
        failed.add("script_end", t=100.02)
        self.assertEqual(faults.process_windows(failed.rows), [])   # nothing was stopped
        down = Log("stop")
        s0 = down.add("process_stop", t=100.0)
        down.add("process_start", t=101.0)
        down.add("server_not_ready", t=221.0)
        s1 = down.add("process_stop", t=300.0)
        down.add("process_start", t=301.0)
        down.add("server_ready", t=302.0)
        self.assertEqual(faults.process_windows(down.rows),
                         [(s0, 100.0, 300.0), (s1, 300.0, 302.0)])  # down until the next stop
        crashed = Log("stop")                    # the start command exited with an error
        s0 = crashed.add("process_stop", t=100.0)
        crashed.add("process_start", t=101.0)
        crashed.add("process_start_failed", t=101.2)
        crashed.add("script_end", t=101.3)
        self.assertEqual(faults.process_windows(crashed.rows), [(s0, 100.0, float("inf"))])

    def test_a_failed_join_leaves_the_run_directory_untouched(self):
        root = Path(self.tmp.name)
        (root / "attempts.jsonl").write_text(json.dumps(attempt()) + "\n")
        (root / "manifest.json").write_text("{not json")
        proxy = self.log_file(self.HEADER)
        with self.assertRaisesRegex(faults.JoinError, "manifest.json: not valid JSON"):
            faults.write_attempt_faults(root, [proxy])
        self.assertFalse((root / "attempt_faults.jsonl").exists())
        (root / "manifest.json").unlink()
        (root / "attempts.jsonl").write_text(json.dumps(attempt()) + "\n{cut off")
        with self.assertRaisesRegex(faults.JoinError, "line 2: not valid JSON"):
            faults.write_attempt_faults(root, [proxy])
        self.assertFalse((root / "attempt_faults.jsonl").exists())


# ---------------------------------------------------------------------- integration
GT = "ref\n#### 18"
SCRIPTS = {
    "*/planner*": {"chunks": ["1. Add", " 12 and 6."]},
    "*/worker*": {"chunks": ["12 + 6 = 18\n", "FINAL_ANSWER: 18"]},
    "*/checker*": {"chunks": ["Correct.", "\n", "VERDICT: ACCEPT"]},
}
RULES = [
    {"id": "r1", "match": {"role": "worker", "attempt": 0}, "action": "refuse", "p": 0.5},
    {"id": "r2", "match": {"role": "checker"}, "action": "reset_after_events", "n": 1, "p": 0.5},
    {"id": "r3", "match": {"role": "planner"}, "action": "delay_first_byte_ms", "ms": 300,
     "p": 0.5},
    {"id": "r4", "match": {"role": "checker"}, "action": "reset_after_events", "n": 50, "p": 0.5},
]


def write_manifest(root, rows, n):
    manifest = {
        "schema_version": SCHEMA_VERSION, "run_id": "run", "started_utc": "2026-12-14T00:00:00Z",
        "ended_utc": "2026-12-14T00:01:00Z", "code_commit": "a" * 40, "code_dirty": False,
        "config_sha256": ids.sha256_text("c"), "fault_config_sha256": ids.sha256_text("f"),
        "seed": 3, "fault_protocol": "event_aligned", "prompt_version": "0.2.0",
        "task_set_sha256": ids.sha256_text("t"),
        "endpoints": {a["endpoint"]: {"model": a["model"], "model_digest": ids.sha256_text("m"),
                                      "backend_version": "test", "hardware_tier": a["endpoint"]}
                      for a in rows["attempts.jsonl"]},
        "expected_workflow_count": n, "record_counts": {f: len(v) for f, v in rows.items()}}
    (root / "manifest.json").write_text(json.dumps(manifest))


def run_through_proxies(root, edge_cfg, n=10, limits=Limits(ttft_deadline_s=0.2),
                        scripts=SCRIPTS):
    """A finalized run through an edge and a cloud proxy; returns the two log paths."""
    with FakeOpenAIServer(scripts) as srv, RunningProxy(srv.port, edge_cfg, 3, "edge") as ep, \
            RunningProxy(srv.port, None, name="cloud") as cp:
        client = OpenAIStreamClient(log_path=str(root / "attempts.jsonl"))
        tasks = [Task(f"t{i}", "Calculate 12 + 6.") for i in range(n)]
        run_batch(lambda: client, tasks, {t.task_id: GT for t in tasks}, root, "run",
                  EdgeFirst(Endpoint("edge_cpu", ep.url, "m"), Endpoint("cloud", cp.url, "m")),
                  concurrency=3, limits=limits, workflow_deadline_s=20)
        client.close()
        logs = []
        for proxy, name in ((ep, "edge"), (cp, "cloud")):
            logs.append((proxy, root / f"proxy-{name}.csv"))
    files = ("attempts.jsonl", "workflows.jsonl", "grades.jsonl")
    rows = {f: [json.loads(line) for line in (root / f).read_text().splitlines()] for f in files}
    write_manifest(root, rows, n)
    paths = []
    for proxy, path in logs:                  # the proxies' logs, kept after they stopped
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(proxy.events()[0]))
            w.writeheader()
            w.writerows(proxy.events())
        paths.append(path)
    return rows, paths


class TestJoinedRun(unittest.TestCase):

    def test_rules_join_and_the_run_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, paths = run_through_proxies(root, {"rules": RULES})
            self.assertTrue(validate_run_directory(root) == [])
            out = subprocess.run([sys.executable, str(ROOT / "analyze_faults.py"), "--join",
                                  str(root), *sum((["--proxy-log", str(p)] for p in paths), [])],
                                 capture_output=True, text=True, cwd=tmp)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(validate_run_directory(root, require_faults=True), [])
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["record_counts"]["attempt_faults.jsonl"],
                             len(rows["attempts.jsonl"]))
            joined = {r["attempt_id"]: r for r in
                      map(json.loads, (root / "attempt_faults.jsonl").read_text().splitlines())}
            again = subprocess.run([sys.executable, str(ROOT / "analyze_faults.py"), "--join",
                                    str(root), "--proxy-log", str(paths[0])],
                                   capture_output=True, text=True, cwd=tmp)
            self.assertNotEqual(again.returncode, 0)          # no silent overwrite
            self.assertIn("exists", again.stderr)

        attempts = {a["attempt_id"]: a for a in rows["attempts.jsonl"]}
        self.assertEqual(set(joined), set(attempts))
        seen = set()
        for aid, row in joined.items():
            a = attempts[aid]
            self.assertIsNotNone(row["reached_server"])       # every attempt went via a proxy
            rules = row["fault_rule_ids"]
            seen.update(rules)
            if "r1" in rules:
                self.assertEqual((a["error_kind"], row["reached_server"], row["fault_exposed"]),
                                 ("conn_reset", False, True))
            elif "r2" in rules:
                self.assertEqual((a["status"], row["fault_exposed"]), ("transport_error", True))
            elif "r3" in rules:
                self.assertEqual((a["error_kind"], row["fault_exposed"]), ("ttft_deadline", True))
            elif "r4" in rules:                                # fired, but never cut
                self.assertEqual((a["status"], row["fault_exposed"]), ("ok", False))
            else:
                self.assertEqual((a["status"], row["fault_exposed"], row["fault_event_ids"]),
                                 ("ok", False, []))
        self.assertEqual(seen, {"r1", "r2", "r3", "r4"})

    def test_blackhole_window_exposes_frozen_and_held_attempts(self):
        cfg = {"outages": [{"start_s": 0.2, "duration_s": 0.5}], "outage_mode": "blackhole"}
        slow = {k: {**v, "gap": 0.05} for k, v in SCRIPTS.items()}     # ~1 s per workflow
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, paths = run_through_proxies(root, cfg, n=6, scripts=slow,
                                              limits=Limits(ttft_deadline_s=None,
                                                            stream_idle_s=None))
            faults.write_attempt_faults(root, paths)
            self.assertEqual(validate_run_directory(root, require_faults=True), [])
            joined = [json.loads(x) for x in
                      (root / "attempt_faults.jsonl").read_text().splitlines()]
            events = {e["event"] for p in paths for e in faults.read_events(p)}
        attempts = {a["attempt_id"]: a for a in rows["attempts.jsonl"]}
        exposed = [r for r in joined if r["fault_exposed"]]
        self.assertTrue(exposed)
        self.assertIn("conn_frozen_by_outage", events)
        for r in exposed:                       # held or frozen, then resumed and served
            self.assertEqual(attempts[r["attempt_id"]]["status"], "ok")
            self.assertTrue(r["reached_server"])
        for r in joined:
            a = attempts[r["attempt_id"]]
            if not r["fault_exposed"]:
                self.assertEqual(a["status"], "ok")


if __name__ == "__main__":
    unittest.main()
