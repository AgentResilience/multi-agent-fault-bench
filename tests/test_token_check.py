"""Tests for mafb.token_check: the tokenizer check and the token accounting."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from mafb import token_check as tc


def att(aid, status="ok", policy="edge_first", endpoint="edge_cpu", rp=None, rc=None,
        cp=None, cc=None, chunks=0, tok="Qwen/Q@" + "9" * 40):
    return {"attempt_id": aid, "status": status, "policy": policy, "endpoint": endpoint,
            "model": "qwen2.5:1.5b", "tokenizer_id": tok if cp is not None else None,
            "prompt_tokens_reported": rp, "completion_tokens_reported": rc,
            "prompt_tokens_computed": cp, "completion_tokens_computed": cc,
            "n_chunks": chunks}


def fault(aid, reached):
    return {"attempt_id": aid, "reached_server": reached}


class TestTokenizerCheck(unittest.TestCase):

    def test_differences_are_computed_minus_reported_per_group(self):
        rows = tc.tokenizer_check([
            att("a", rp=40, rc=10, cp=40, cc=9, chunks=10),
            att("b", rp=40, rc=20, cp=41, cc=19, chunks=20),
            att("c", status="failed", rp=None, rc=None, cp=40, cc=3, chunks=3),  # not ok
            att("d", endpoint="cloud", rp=30, rc=5, cp=30, cc=5, chunks=6),
            att("e", rp=40, rc=7, chunks=7),                    # no computed counts
        ])
        by = {(r["endpoint"], r["tokenizer_id"]): r for r in rows}
        edge = by[("edge_cpu", "Qwen/Q@" + "9" * 40)]
        self.assertEqual(edge["prompt"], {"n": 2, "exact": .5, "mean_diff": .5,
                                          "min_diff": 0, "max_diff": 1})
        self.assertEqual(edge["completion"]["mean_diff"], -1)
        self.assertEqual(edge["chunks_vs_reported"]["n"], 2)
        untok = by[("edge_cpu", None)]
        self.assertEqual(untok["prompt"]["n"], 0)
        self.assertEqual(untok["chunks_vs_reported"]["exact"], 1)
        self.assertEqual(by[("cloud", "Qwen/Q@" + "9" * 40)]["chunks_vs_reported"]["max_diff"], 1)

    def test_no_successful_attempts(self):
        self.assertEqual(tc.tokenizer_check([att("a", status="failed", cp=1, cc=0)]), [])


class TestAccounting(unittest.TestCase):

    def test_classify(self):
        self.assertEqual(tc.classify(att("a", rp=10, rc=2, cp=11, cc=2), None),
                         ("reported", 10, 2))
        self.assertEqual(tc.classify(att("a", cp=11, cc=2), True), ("computed", 11, 2))
        self.assertEqual(tc.classify(att("a", rp=10, cp=11, cc=2), True), ("computed", 10, 2))
        self.assertEqual(tc.classify(att("a", cp=11, cc=2), False), ("zero", 0, 0))
        self.assertEqual(tc.classify(att("a"), None), ("unknown", None, None))
        self.assertEqual(tc.classify(att("a"), False), ("zero", 0, 0))
        # the client never connected: nothing was sent, even without fault evidence
        for kind in ("conn_refused", "connect_timeout"):
            self.assertEqual(tc.classify({**att("a", status="transport_error", cp=40, cc=0),
                                          "error_kind": kind}, None), ("zero", 0, 0))
        self.assertEqual(tc.classify({**att("a", status="transport_error", cp=40, cc=0),
                                      "error_kind": "conn_reset"}, None)[0], "computed")

    def test_successful_only_against_all_attempts(self):
        attempts = [
            att("w/a0", status="failed", cp=40, cc=7),         # cut stream, reached
            att("w/a1", rp=40, rc=12, cp=40, cc=12),           # fallback succeeded
            att("x/a0", status="failed", cp=40, cc=0),         # refused by the proxy
            att("y/a0", status="failed"),                      # no tokenizer
            att("z/a0", status="failed", cp=40, cc=0),         # no fault row
            att("s/a0", policy="single", rp=30, rc=5, cp=30, cc=5),
            att("s/a1", policy="single", status="ok", cp=30, cc=5),   # ok without usage
        ]
        faults = [fault("w/a0", True), fault("w/a1", True), fault("x/a0", False),
                  fault("y/a0", None), fault("s/a0", True), fault("s/a1", True)]
        acc = {p["policy"]: p for p in tc.accounting(attempts, faults)}
        ef = acc["edge_first"]
        self.assertEqual((ef["attempts"], ef["successful"]), (5, 1))
        self.assertEqual(ef["by_basis"], {"computed": 2, "reported": 1, "zero": 1, "unknown": 1})
        self.assertEqual(ef["successful_only"], {"prompt": 40, "completion": 12,
                                                 "missing_reports": 0})
        self.assertEqual(ef["all_attempts"], {"prompt": 120, "completion": 19,
                                              "unknown_attempts": 1})
        self.assertEqual(ef["reach_unknown_estimates"], 1)            # z/a0
        single = acc["single"]
        self.assertEqual(single["successful_only"]["missing_reports"], 1)
        self.assertEqual(single["all_attempts"]["prompt"], 60)

    def test_without_fault_evidence_nothing_is_known_zero(self):
        acc = tc.accounting([att("x/a0", status="failed", cp=40, cc=0)], None)
        self.assertEqual(acc[0]["by_basis"], {"computed": 1})
        self.assertEqual(acc[0]["reach_unknown_estimates"], 1)


class TestReportAndCli(unittest.TestCase):

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.attempts = [att("w/a0", status="failed", cp=40, cc=7),
                         att("w/a1", rp=40, rc=12, cp=41, cc=12, chunks=12)]
        self.write("attempts.jsonl", self.attempts)

    def write(self, name, rows):
        (self.root / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_notes(self):
        rep = tc.report(self.root, validate=False)
        self.assertIn("no attempt_faults.jsonl", rep["notes"][0])
        self.write("attempt_faults.jsonl", [fault("w/a0", True)])
        rep = tc.report(self.root, validate=False)
        self.assertIn("1 attempt(s) have no fault row", rep["notes"][0])
        self.write("attempts.jsonl", [att("a", rp=1, rc=1)])
        self.write("attempt_faults.jsonl", [fault("a", True)])
        self.assertIn("no computed counts", tc.report(self.root, validate=False)["notes"][0])

    def test_invalid_records_are_refused_unless_skipped(self):
        with self.assertRaisesRegex(tc.InvalidRun, "do not validate"):
            tc.report(self.root)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tc.main([str(self.root)]), 1)
            self.assertEqual(tc.main([str(self.root), "--skip-validation"]), 0)
        self.assertIn("do not validate", err.getvalue())

    def test_cli_text_and_json(self):
        self.write("attempt_faults.jsonl", [fault("w/a0", True), fault("w/a1", True)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(tc.main([str(self.root), "--skip-validation"]), 0)
        text = out.getvalue()
        self.assertIn("prompt      n=1 exact=0.0% mean=+1.00 range=[+1, +1]", text)
        self.assertIn("successful only  40 + 12", text)
        self.assertIn("all attempts     80 + 19", text)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(tc.main([str(self.root), "--json", "--skip-validation"]), 0)
        self.assertEqual(json.loads(out.getvalue())["accounting"][0]["attempts"], 2)

    def test_cli_errors(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(tc.main([str(self.root / "missing")]), 1)
            (self.root / "attempts.jsonl").write_text("{broken\n")
            self.assertEqual(tc.main([str(self.root), "--skip-validation"]), 1)
        self.assertEqual(err.getvalue().count("error:"), 2)


class TestOnARealRun(unittest.TestCase):
    """A valid mock run with a cut stream, a refused connection and a fallback."""

    def test_valid_run(self):
        from mafb.inference import EdgeFirst, Endpoint, MockInferenceClient
        from mafb.tasks import Task
        from mafb.workflow import run_batch
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        client = MockInferenceClient(
            answers={"*": "Calculation: 2 + 3 = 5\nFINAL_ANSWER: 5\n"},
            faults={"*/t1/*/a0": "stream_cut", "*/t2/*/a0": "conn_refused"},
            start_time=2 ** 30, log_path=str(root / "attempts.jsonl"))
        try:
            run_batch(lambda: client, [Task("t1", "Add 2 to 3."), Task("t2", "Add 2 to 3.")],
                      {"t1": "x\n#### 5", "t2": "x\n#### 5"}, root, "run",
                      EdgeFirst(Endpoint("edge_cpu", "http://e.invalid", "mock"),
                                Endpoint("cloud", "http://c.invalid", "mock")), single=True)
        finally:
            client.close()
        rep = tc.report(root)                    # validates first
        (acc,) = rep["accounting"]
        self.assertEqual(acc["attempts"], 4)
        self.assertEqual(acc["by_basis"].get("zero"), 1)          # conn_refused
        self.assertEqual(acc["successful"], 2)
        self.assertGreater(acc["all_attempts"]["prompt"], acc["successful_only"]["prompt"])


if __name__ == "__main__":
    unittest.main()
