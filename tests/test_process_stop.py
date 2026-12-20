"""faults/process_stop.py: a real server stop and restart, and its join onto attempts.

The end-to-end test stops a stand-in Ollama process (tests/fake_ollama.py) while the
real client sends requests through the fault proxy, then joins the logs.
"""

import contextlib
import csv
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from test_inference_types import check_invariants  # noqa: F401  (puts the repo on sys.path)

from mafb import faults
from mafb.inference import (Endpoint, Limits, OpenAIStreamClient, Single, StepContext, clock,
                            ids)
from mafb.validate import validate_record
from test_faultproxy import RunningProxy

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "faults" / "process_stop.py"
FAKE = ROOT / "tests" / "fake_ollama.py"
sys.path.insert(0, str(SCRIPT.parent))
import process_stop  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(port, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if process_stop.server_ready(f"http://127.0.0.1:{port}"):
            return True
        time.sleep(0.05)
    return False


class TestSchedule(unittest.TestCase):

    def test_seeded_and_checked(self):
        self.assertEqual(process_stop.schedule(60, 180, 3, 20), [60.0, 240.0, 420.0])
        a = process_stop.schedule(60, 180, 5, 20, jitter_s=10, seed=1)
        self.assertEqual(a, process_stop.schedule(60, 180, 5, 20, jitter_s=10, seed=1))
        self.assertNotEqual(a, process_stop.schedule(60, 180, 5, 20, jitter_s=10, seed=2))
        for t, base in zip(a, (60, 240, 420, 600, 780)):
            self.assertLessEqual(abs(t - base), 10)
        for bad in ((60, 20, 2, 20), (60, 40, 2, 20, 10), (60, 180, 0, 20), (-1, 180, 1, 20),
                    (60, 180, 1, 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                process_stop.schedule(*bad)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                              text=True, timeout=30)

    def test_argument_errors(self):
        url = ["--url", "http://127.0.0.1:9"]
        base = ["--first-s", "1", "--down-s", "1", "--endpoint", "e", "--log", "x.csv"]
        for extra in (["--method", "command", *url],
                      ["--method", "kill", "--stop-cmd", "true", *url],
                      ["--method", "kill"],                       # no --url: unverifiable
                      ["--method", "kill", "--count", "2", "--every-s", "1", *url]):
            with self.subTest(extra=extra):
                self.assertEqual(self.cli(*base, *extra).returncode, 2)
        missing_dir = self.cli("--method", "command", "--stop-cmd", "true", "--start-cmd", "true",
                               *url, *base[:6], "--log", "/no/such/folder/x.csv")
        self.assertEqual(missing_dir.returncode, 2)
        self.assertIn("does not exist", missing_dir.stderr)
        self.assertNotIn("Traceback", missing_dir.stderr)

    def test_dry_run_reports_failed_checks(self):
        out = self.cli("--method", "command", "--stop-cmd", "true", "--start-cmd",
                       "no-such-binary serve", "--first-s", "1", "--down-s", "1",
                       "--url", f"http://127.0.0.1:{free_port()}", "--endpoint", "e", "--log", "x.csv",
                       "--dry-run")
        self.assertEqual(out.returncode, 2)
        self.assertIn("checks: FAILED", out.stdout)
        self.assertIn("'no-such-binary' not found", out.stderr)
        self.assertIn("does not answer", out.stderr)

    def test_windows_command_lines_keep_backslashes(self):
        with mock.patch.object(process_stop.os, "name", "nt"):
            self.assertEqual(process_stop.split_cmd(r"C:\Users\Veni\ollama.exe serve"),
                             [r"C:\Users\Veni\ollama.exe", "serve"])
            self.assertEqual(process_stop.split_cmd(r'"C:\Program Files\Ollama\ollama.exe" serve'),
                             [r"C:\Program Files\Ollama\ollama.exe", "serve"])
            self.assertEqual(process_stop.split_cmd("taskkill /F /IM ollama.exe"),
                             ["taskkill", "/F", "/IM", "ollama.exe"])


class TestStopAndJoin(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.port, self.pidfile = free_port(), self.dir / "server.pid"
        self.start_cmd = (f"{sys.executable} {FAKE} --port {self.port} "
                          f"--pidfile {self.pidfile} --load-s 0.3")
        self.stop_cmd = f"sh -c 'kill -9 $(cat {self.pidfile})'"
        self.launched = []
        self.first = subprocess.Popen(self.start_cmd.split(), start_new_session=True)
        self.assertTrue(wait_up(self.port))

    def tearDown(self):
        try:
            subprocess.run(self.stop_cmd, shell=True, capture_output=True, timeout=10)
            for proc in [self.first, *self.launched]:
                proc.kill()                         # usually already stopped by the test
                proc.wait(10)
        finally:
            self.tmp.cleanup()

    def stopper(self, log, *extra, share_anchor=True):
        env = {k: v for k, v in os.environ.items() if k != clock.ENV}
        if share_anchor:                          # as after eval "$(python -m mafb.clock_anchor)"
            env[clock.ENV] = clock.anchor_string()
        return subprocess.Popen(
            [sys.executable, str(SCRIPT), "--method", "command", "--stop-cmd", self.stop_cmd,
             "--start-cmd", self.start_cmd, "--endpoint", "edge_cpu", "--log", str(log),
             "--name", "stop", "--url", f"http://127.0.0.1:{self.port}", *extra],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def test_stop_restart_and_join(self):
        log = self.dir / "stop.csv"
        old_pid = self.pidfile.read_text()
        with RunningProxy(self.port, name="edge") as proxy:
            stopper = self.stopper(log, "--first-s", "0.8", "--down-s", "0.6", "--model", "m",
                                   "--model-wait-s", "10")
            client = OpenAIStreamClient(log_path=str(self.dir / "attempts.jsonl"))
            policy = Single(Endpoint("edge_cpu", proxy.url, "m"))
            t_end, k = time.monotonic() + 3.5, 0
            while time.monotonic() < t_end:
                wf = ids.workflow_id("run", f"t{k}", 0)
                ctx = StepContext("run", wf, f"t{k}", ids.step_id(wf, "worker", 0), "worker")
                client.complete([{"role": "user", "content": "hi"}], ctx, policy,
                                Limits(ttft_deadline_s=None, read_timeout_s=3))
                k += 1
                time.sleep(0.05)
            client.close()
            _, err = stopper.communicate(timeout=20)
            self.assertEqual(stopper.returncode, 0, err)
        proxy_log = self.dir / "proxy.csv"
        with open(proxy_log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(proxy.events()[0]))
            w.writeheader()
            w.writerows(proxy.events())

        events = faults.read_events(log)
        self.assertEqual([e["event"] for e in events],
                         ["script_start", "process_stop", "process_start", "server_ready",
                          "model_loaded", "script_end"])
        at = {e["event"]: float(e["epoch_s"]) for e in events}
        self.assertGreaterEqual(at["process_start"] - at["process_stop"], 0.6)
        self.assertNotEqual(self.pidfile.read_text(), old_pid)        # really restarted

        rows = faults.write_attempt_faults(self.dir, [proxy_log], {"edge_cpu": log})
        check = faults.clock_check(
            [json.loads(x) for x in (self.dir / "attempts.jsonl").read_text().splitlines()],
            [faults.read_events(proxy_log)], [events])
        self.assertEqual(check["anchor_gap_s"], 0.0)          # one timeline for all three
        self.assertLess(check["proxy_skew_s"], 0.05)
        attempts = {json.loads(x)["attempt_id"]: json.loads(x)
                    for x in (self.dir / "attempts.jsonl").read_text().splitlines()}
        stop_id = events[1]["event_id"]
        down = [r for r in rows if r["reached_server"] is False]
        self.assertTrue(down, "some attempts were sent while the server was down")
        for r in rows:
            self.assertEqual(validate_record("fault", r), [])
            a = attempts[r["attempt_id"]]
            overlaps = a["t_start"] < at["model_loaded"] and at["process_stop"] < a["t_end"]
            self.assertEqual(stop_id in r["fault_event_ids"], overlaps, r)
            self.assertEqual(r["fault_exposed"], overlaps or bool(r["fault_event_ids"]))
            if r["reached_server"] is False:
                self.assertEqual(a["status"], "transport_error")
                self.assertTrue(r["fault_exposed"])
            if a["t_start"] > at["model_loaded"]:
                self.assertEqual((a["status"], r["fault_exposed"]), ("ok", False))
        self.assertTrue(any(attempts[r["attempt_id"]]["status"] == "ok" and r["fault_exposed"]
                            for r in rows), "a cold start after the restart counts as exposed")

    def test_model_loaded_is_passive(self):
        # With no client traffic after the restart, the model is never reloaded, so the
        # script must not log model_loaded (it only watches /api/ps).
        log = self.dir / "stop.csv"
        stopper = self.stopper(log, "--first-s", "0.1", "--down-s", "0.2", "--model", "m",
                               "--model-wait-s", "1.0")
        _, err = stopper.communicate(timeout=20)
        self.assertEqual(stopper.returncode, 0, err)
        kinds = [e["event"] for e in faults.read_events(log)]
        self.assertEqual(kinds, ["script_start", "process_stop", "process_start", "server_ready",
                                 "script_end"])

    def test_dry_run(self):
        out = subprocess.run(
            [sys.executable, str(SCRIPT), "--method", "command", "--stop-cmd", self.stop_cmd,
             "--start-cmd", self.start_cmd, "--url", f"http://127.0.0.1:{self.port}",
             "--model", "m", "--first-s", "5", "--every-s", "60", "--down-s", "10",
             "--count", "2", "--endpoint", "edge_cpu", "--log", "x.csv", "--dry-run"],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("stop 1: at 65.000 s", out.stdout)
        self.assertIn("checks: ok", out.stdout)
        self.assertTrue(process_stop.server_ready(f"http://127.0.0.1:{self.port}"))

    def test_interrupt_while_down_restarts_the_server(self):
        log = self.dir / "stop.csv"
        stopper = self.stopper(log, "--first-s", "0.2", "--down-s", "30")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if log.exists() and "process_stop" in log.read_text():
                break
            time.sleep(0.05)
        time.sleep(0.3)
        self.assertFalse(process_stop.server_ready(f"http://127.0.0.1:{self.port}"))
        stopper.send_signal(signal.SIGTERM)
        stopper.communicate(timeout=20)
        self.assertEqual(stopper.returncode, 130)
        self.assertTrue(process_stop.server_ready(f"http://127.0.0.1:{self.port}"))
        events = faults.read_events(log)
        self.assertEqual([e["event"] for e in events][-3:],
                         ["process_start", "server_ready", "script_end"])   # verified
        self.assertIn("script interrupted", events[-2]["detail"])

    def test_join_refuses_logs_on_different_clocks(self):
        log = self.dir / "stop.csv"
        env = {k: v for k, v in os.environ.items() if k != clock.ENV}
        env[clock.ENV] = f"{clock.WALL_ANCHOR + 2.5}:{clock.PERF_ANCHOR}"   # a jumped clock
        stopper = subprocess.run(
            [sys.executable, str(SCRIPT), "--method", "command", "--stop-cmd", "true",
             "--start-cmd", "true", "--url", f"http://127.0.0.1:{self.port}",
             "--endpoint", "edge_cpu", "--log", str(log),
             "--first-s", "0", "--down-s", "0.05"], capture_output=True, text=True,
            timeout=20, env=env)
        self.assertEqual(stopper.returncode, 0, stopper.stderr)
        with RunningProxy(self.port, name="edge") as proxy:
            client = OpenAIStreamClient(log_path=str(self.dir / "attempts.jsonl"))
            client.complete([{"role": "user", "content": "hi"}],
                            StepContext("run", "run/t0/r0", "t0", "run/t0/r0/worker0", "worker"),
                            Single(Endpoint("edge_cpu", proxy.url, "m")),
                            Limits(ttft_deadline_s=None))
            client.close()
        proxy_log = self.dir / "proxy.csv"
        with open(proxy_log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(proxy.events()[0]))
            w.writeheader()
            w.writerows(proxy.events())
        out = subprocess.run([sys.executable, str(ROOT / "analyze_faults.py"), "--join",
                              str(self.dir), "--proxy-log", str(proxy_log), "--process-log",
                              f"edge_cpu={log}"], capture_output=True, text=True, timeout=30)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("differ by 2.500 s", out.stderr)
        self.assertIn("nothing was written", out.stderr)
        self.assertFalse((self.dir / "attempt_faults.jsonl").exists())

    def run_in_process(self, *args):
        """process_stop.main() in this process; returns (exit message, logged events)."""
        log = self.dir / "inproc.csv"
        argv = ["--method", "command", *args, "--endpoint", "edge_cpu", "--log", str(log),
                "--first-s", "0", "--down-s", "0.1", "--url", f"http://127.0.0.1:{self.port}"]
        real_start = process_stop.start

        def start(cmd):                     # keep the servers it launches, to reap them
            proc = real_start(cmd)
            self.launched.append(proc)
            return proc

        with self.assertRaises(SystemExit) as ended, \
                mock.patch.object(process_stop, "start", side_effect=start) \
                if not isinstance(process_stop.start, mock.Mock) else contextlib.nullcontext():
            process_stop.main(argv)
        return str(ended.exception.code), faults.read_events(log)

    def test_never_stops_a_server_it_cannot_start_again(self):
        url = f"http://127.0.0.1:{self.port}"
        cases = [(["--start-cmd", "no-such-binary serve", "--url", url],
                  "'no-such-binary' not found"),
                 (["--start-cmd", self.start_cmd, "--url", f"http://127.0.0.1:{free_port()}"],
                  "does not answer"),
                 (["--start-cmd", self.start_cmd, "--url", url, "--model", "qwen2.5"],
                  "'qwen2.5' is not installed there; installed: m")]
        for extra, why in cases:
            with self.subTest(why=why):
                log = self.dir / "refused.csv"
                out = subprocess.run(
                    [sys.executable, str(SCRIPT), "--method", "command", "--stop-cmd",
                     self.stop_cmd, *extra, "--endpoint", "e", "--log", str(log),
                     "--first-s", "0", "--down-s", "0.1"],
                    capture_output=True, text=True, timeout=30)
                self.assertEqual(out.returncode, 2)
                self.assertIn(why, out.stderr)
                self.assertIn("nothing was stopped", out.stderr)
                self.assertFalse(log.exists())
                self.assertTrue(process_stop.server_ready(url))      # still running

    def test_stop_command_timeout_records_no_outage(self):
        with mock.patch.object(process_stop, "STOP_TIMEOUT_S", 0.3):
            message, events = self.run_in_process("--stop-cmd", "sleep 3",
                                                  "--start-cmd", self.start_cmd)
        self.assertIn("did not finish", message)
        self.assertEqual([e["event"] for e in events],
                         ["script_start", "process_stop", "process_stop_failed",
                          "process_start", "server_ready", "script_end"])
        self.assertIn("recovery", events[3]["detail"])
        self.assertEqual(faults.process_windows(events), [])      # no outage claimed
        self.assertTrue(process_stop.server_ready(f"http://127.0.0.1:{self.port}"))

    def test_start_that_cannot_launch_is_loud(self):
        with mock.patch.object(process_stop, "start", side_effect=OSError("exec failed")):
            message, events = self.run_in_process("--stop-cmd", self.stop_cmd,
                                                  "--start-cmd", self.start_cmd)
        self.assertIn("THE SERVER IS STOPPED", message)
        self.assertEqual([e["event"] for e in events],
                         ["script_start", "process_stop", "process_start_failed", "script_end"])
        self.restart_for_teardown()

    def test_start_command_that_exits_with_an_error_is_no_recovery(self):
        message, events = self.run_in_process("--stop-cmd", self.stop_cmd,
                                              "--start-cmd", "sh -c 'exit 3'")
        self.assertIn("THE SERVER IS STOPPED", message)
        self.assertEqual([e["event"] for e in events],
                         ["script_start", "process_stop", "process_start",
                          "process_start_failed", "script_end"])
        self.assertEqual(json.loads(events[3]["detail"])["rc"], 3)
        (_, _, end), = faults.process_windows(events)
        self.assertEqual(end, float("inf"))                  # still down as far as we know
        self.restart_for_teardown()

    def test_server_that_never_answers_is_no_recovery(self):
        message, events = self.run_in_process("--stop-cmd", self.stop_cmd, "--start-cmd",
                                              "sleep 30", "--ready-timeout-s", "0.5")
        self.assertIn("DID NOT COME BACK", message)
        self.assertEqual([e["event"] for e in events],
                         ["script_start", "process_stop", "process_start", "server_not_ready",
                          "script_end"])
        (_, _, end), = faults.process_windows(events)
        self.assertEqual(end, float("inf"))
        self.restart_for_teardown()

    def restart_for_teardown(self):
        self.launched.append(subprocess.Popen(self.start_cmd.split(), start_new_session=True))
        self.assertTrue(wait_up(self.port))

    def test_failed_stop_aborts_without_a_second_server(self):
        log = self.dir / "stop.csv"
        stopper = subprocess.run(
            [sys.executable, str(SCRIPT), "--method", "command", "--stop-cmd", "false",
             "--start-cmd", self.start_cmd, "--url", f"http://127.0.0.1:{self.port}",
             "--endpoint", "edge_cpu", "--log", str(log),
             "--first-s", "0", "--down-s", "0.1"], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(stopper.returncode, 0)
        kinds = [e["event"] for e in faults.read_events(log)]
        self.assertEqual(kinds, ["script_start", "process_stop", "process_stop_failed",
                                 "script_end"])


if __name__ == "__main__":
    unittest.main()
