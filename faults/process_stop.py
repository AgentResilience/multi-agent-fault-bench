"""
Stop and restart the inference server on a seeded schedule: a real server failure
(Interface doc 6.4), unlike the proxy's network faults.

A stopped server also loses its loaded model, so recovery includes reloading it. Each
stop is logged with the same columns as faultproxy.py:

  process_stop    the stop command is issued (start of the outage window)
  process_start   the start command was launched (not yet a recovery)
  server_ready    the API answers again at --url: the verified recovery
  model_loaded    the model is loaded again (--model; polled passively through /api/ps,
                  so the load is triggered by real client traffic, not by this script)
  and on failure: process_stop_failed, process_start_failed, server_not_ready

analyze_faults.py --join treats each process_stop -> model_loaded window (or ->
server_ready) as exposure for attempts on --endpoint that overlap it; without a
verified recovery the window stays open. The join compares times, so run this script
on the client's machine, from a shell where the run's clock anchor is exported
(eval "$(python -m mafb.clock_anchor)" before starting anything); the join refuses
logs whose anchors differ.

Before stopping anything it checks that both commands exist (and that sudo -n works if
used), that --url answers and that --model is installed there, so it never stops a
server it cannot start again; --dry-run runs the same checks. If interrupted (Ctrl-C,
SIGTERM) while the server is stopped, it starts it again before exiting. If the stop
command fails or times out, no outage is recorded (process_stop_failed) and the script
ends. If the start command cannot be launched or exits with an error, or the server
does not answer within --ready-timeout-s, it logs process_start_failed or
server_not_ready, says loudly that the server is down and exits with an error: only
server_ready counts as recovery. Exit codes: 0 done, 1 failed, 2 refused to start,
130 interrupted (after restarting the server).

Methods:
  systemctl   sudo -n systemctl stop|start ollama        (Linux; needs passwordless sudo)
  kill        pkill -KILL -x ollama / ollama serve       (Linux and WSL: a crash). Not
              for an Ollama run by systemd, which would restart it on its own schedule;
              use systemctl there.
  command     --stop-cmd and --start-cmd, e.g. on Windows:
              --stop-cmd "taskkill /F /IM ollama.exe" --start-cmd "ollama serve"
The stop command must finish; the start command is launched in the background.

Usage (check with --dry-run first):
    python faults/process_stop.py --method kill --first-s 60 --every-s 180 --down-s 20 \
        --count 3 --seed 0 --url http://127.0.0.1:11434 --model qwen2.5:1.5b \
        --endpoint edge_cpu --log results/process_stop_edge.csv
"""
import argparse
import csv
import json
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mafb.inference import clock  # noqa: E402

LOG_FIELDS = ["epoch_s", "elapsed_s", "event", "conn", "detail",
              "event_id", "attempt_id", "fault_key", "rule_id"]
METHODS = {
    "systemctl": ("sudo -n systemctl stop ollama", "sudo -n systemctl start ollama"),
    "kill": ("pkill -KILL -x ollama", "ollama serve"),
}
STOP_TIMEOUT_S = 30
READY_TIMEOUT_S = 120
POLL_S = 0.05
# The server is local or behind a tunnel: never send these checks through HTTP_PROXY.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def schedule(first_s, every_s, count, down_s, jitter_s=0.0, seed=0):
    """Stop times in seconds from the start, seeded; raises ValueError if windows overlap."""
    if count < 1 or first_s < 0 or down_s <= 0 or jitter_s < 0:
        raise ValueError("need count >= 1, first_s >= 0, down_s > 0 and jitter_s >= 0")
    if count > 1 and every_s <= down_s + 2 * jitter_s:
        raise ValueError("every_s must exceed down_s + 2 * jitter_s so stops do not overlap")
    rng = random.Random(seed)
    return [max(0.0, first_s + k * every_s + rng.uniform(-jitter_s, jitter_s))
            for k in range(count)]


class EventLog:
    def __init__(self, path, name):
        self.name, self.seq, self.perf0 = name, 0, clock.perf()
        self.file = open(path, "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(LOG_FIELDS)

    def event(self, kind, **detail):
        self.seq += 1
        self.csv.writerow([f"{clock.now():.6f}", f"{clock.perf() - self.perf0:.6f}", kind, -1,
                           json.dumps(detail) if detail else "", f"{self.name}:{self.seq}",
                           "", "", ""])
        self.file.flush()

    def close(self):
        self.file.close()


def get_json(url, timeout=1.0):
    with _OPENER.open(url, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def server_ready(base_url):
    try:
        get_json(base_url.rstrip("/") + "/api/version")
        return True
    except (OSError, ValueError):
        return False


def model_loaded(base_url, model):
    try:
        models = (get_json(base_url.rstrip("/") + "/api/ps") or {}).get("models") or []
    except (OSError, ValueError, AttributeError):
        return False
    return any(isinstance(m, dict) and model in (m.get("name"), m.get("model")) for m in models)


def installed_models(base_url):
    """Model names the server has installed (/api/tags), or None if it cannot say."""
    try:
        models = (get_json(base_url.rstrip("/") + "/api/tags") or {}).get("models")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(models, list):
        return None
    return sorted({m.get(k) for m in models if isinstance(m, dict) for k in ("name", "model")
                   if isinstance(m.get(k), str)})


def split_cmd(cmd):
    """A command line as an argv list. On Windows, backslashes in paths are kept."""
    if os.name == "nt":
        return [t[1:-1] if len(t) > 1 and t[0] == t[-1] == '"' else t
                for t in shlex.split(cmd, posix=False)]
    return shlex.split(cmd)


def preflight(stop_cmd, start_cmd, url=None, model=None):
    """Problems that would otherwise show up only after the server was stopped.

    The script refuses to start if any is found, so it can never stop a server it
    cannot start again."""
    problems = []
    for label, cmd in (("stop", stop_cmd), ("start", start_cmd)):
        try:
            argv = split_cmd(cmd)
        except ValueError as e:
            problems.append(f"{label} command {cmd!r}: {e}")
            continue
        if not argv:
            problems.append(f"{label} command is empty")
            continue
        if shutil.which(argv[0]) is None:
            problems.append(f"{label} command: {argv[0]!r} not found")
        elif argv[:2] == ["sudo", "-n"] and subprocess.run(
                ["sudo", "-n", "true"], capture_output=True).returncode != 0:
            problems.append(f"{label} command needs passwordless sudo, which is not set up")
    if url:
        if not server_ready(url):
            problems.append(f"--url {url}: the server does not answer /api/version; it must "
                            "be running before this starts")
        elif model:
            names = installed_models(url)
            if names is None:
                problems.append(f"--url {url}: could not list the installed models (/api/tags)")
            elif model not in names:
                problems.append(f"--model {model!r} is not installed there; installed: "
                                f"{', '.join(names) or 'none'}")
    return problems


def wait_for(check, until_perf):
    while clock.perf() < until_perf:
        if check():
            return True
        time.sleep(POLL_S)
    return False


def run(args, log):
    stop_cmd, start_cmd = (METHODS[args.method] if args.method != "command"
                           else (args.stop_cmd, args.start_cmd))
    times = schedule(args.first_s, args.every_s, args.count, args.down_s, args.jitter_s,
                     args.seed)
    log.event("script_start", method=args.method, stop_cmd=stop_cmd, start_cmd=start_cmd,
              schedule_s=[round(t, 3) for t in times], down_s=args.down_s,
              endpoint=args.endpoint, seed=args.seed, clock_anchor=clock.anchor_string(),
              shared_anchor=clock.SHARED)
    t0, stopped = clock.perf(), False
    try:
        for k, at in enumerate(times):
            delay = t0 + at - clock.perf()
            if delay > 0:
                time.sleep(delay)
            log.event("process_stop", k=k, endpoint=args.endpoint)
            stopped = True
            begun = clock.perf()
            try:
                done = subprocess.run(split_cmd(stop_cmd), capture_output=True, text=True,
                                      timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                # Whether the server stopped is unknown: record no outage, start it (a
                # second start of a running server does nothing), check it answers and
                # end the run.
                log.event("process_stop_failed", k=k, reason=f"timeout after {STOP_TIMEOUT_S} s")
                stopped = False
                restart(start_cmd, log, k, args.url, args.ready_timeout_s,
                        reason="recovery after a stop timeout")
                raise SystemExit(f"stop command did not finish within {STOP_TIMEOUT_S} s")
            if done.returncode != 0:
                stopped = False                   # nothing was stopped, so nothing to restart
                log.event("process_stop_failed", k=k, rc=done.returncode,
                          stderr=done.stderr.strip()[:300])
                raise SystemExit(f"stop command failed ({done.returncode}): {done.stderr.strip()}")
            remaining = begun + args.down_s - clock.perf()
            if remaining > 0:
                time.sleep(remaining)
            stopped = False                       # restart() never returns otherwise
            restart(start_cmd, log, k, args.url, args.ready_timeout_s)
            next_stop = t0 + times[k + 1] if k + 1 < len(times) else None
            if args.model:
                until = next_stop or clock.perf() + args.model_wait_s
                if wait_for(lambda: model_loaded(args.url, args.model), until):
                    log.event("model_loaded", k=k, model=args.model)
    finally:
        try:
            if stopped:                           # never leave the server down
                restart(start_cmd, log, -1, args.url, min(args.ready_timeout_s, 30),
                        reason="script interrupted")
        finally:
            log.event("script_end")


def start(cmd):
    """Launch the start command in the background, detached from this script."""
    if os.name == "nt":
        detach = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
                  | subprocess.DETACHED_PROCESS}
    else:
        detach = {"start_new_session": True}
    return subprocess.Popen(split_cmd(cmd), stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **detach)


def restart(cmd, log, k, url, timeout_s, reason=None):
    """Start the server and verify the recovery: it must answer at url again.

    Logs process_start (the command was launched), then server_ready (verified). If the
    command cannot be launched or exits with an error before the server answers, logs
    process_start_failed; if the server does not answer within timeout_s, logs
    server_not_ready. Both end the script with a loud message and a non-zero exit code:
    a launched command is not a recovered server."""
    extra = {"reason": reason} if reason else {}
    try:
        proc = start(cmd)
    except (OSError, ValueError) as e:
        log.event("process_start_failed", k=k, error=str(e)[:300], **extra)
        raise SystemExit(f"THE SERVER IS STOPPED: the start command failed ({e}). "
                         "Start it by hand.") from None
    log.event("process_start", k=k, pid=proc.pid, **extra)
    end = clock.perf() + timeout_s
    while clock.perf() < end:
        if server_ready(url):
            log.event("server_ready", k=k, **extra)
            return
        rc = proc.poll()
        if rc not in (None, 0):                   # 0: e.g. systemctl start, already done
            log.event("process_start_failed", k=k, rc=rc, **extra)
            raise SystemExit(f"THE SERVER IS STOPPED: the start command exited with {rc}. "
                             "Start it by hand.")
        time.sleep(POLL_S)
    log.event("server_not_ready", k=k, waited_s=timeout_s, **extra)
    raise SystemExit(f"THE SERVER DID NOT COME BACK within {timeout_s:g} s of the start "
                     "command. Check it by hand.")


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip())
    ap.add_argument("--method", choices=[*METHODS, "command"], required=True)
    ap.add_argument("--stop-cmd")
    ap.add_argument("--start-cmd")
    ap.add_argument("--first-s", type=float, required=True, help="first stop, seconds from start")
    ap.add_argument("--every-s", type=float, default=0.0, help="seconds between stops")
    ap.add_argument("--down-s", type=float, required=True, help="seconds the server stays down")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--jitter-s", type=float, default=0.0,
                    help="seeded random shift of each stop, +/- this many seconds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--url", required=True,
                    help="server base URL, e.g. http://127.0.0.1:11434; recovery is only "
                    "counted once the server answers there again (server_ready)")
    ap.add_argument("--ready-timeout-s", type=float, default=READY_TIMEOUT_S,
                    help="how long a restarted server may take to answer before the script "
                    "gives up with an error")
    ap.add_argument("--model", help="model to wait for in /api/ps (model_loaded); needs --url")
    ap.add_argument("--model-wait-s", type=float, default=600,
                    help="after the last stop, how long to wait for model_loaded")
    ap.add_argument("--endpoint", required=True,
                    help="endpoint name in the attempt log, e.g. edge_cpu (used by the join)")
    ap.add_argument("--log", required=True)
    ap.add_argument("--name", default="process", help="prefix of event IDs")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args(argv)
    if args.method == "command" and not (args.stop_cmd and args.start_cmd):
        ap.error("--method command needs --stop-cmd and --start-cmd")
    if args.method != "command" and (args.stop_cmd or args.start_cmd):
        ap.error("--stop-cmd/--start-cmd are only for --method command")
    log_dir = os.path.dirname(os.path.abspath(args.log))
    if not os.path.isdir(log_dir):
        ap.error(f"--log: folder {log_dir} does not exist")
    try:
        times = schedule(args.first_s, args.every_s, args.count, args.down_s, args.jitter_s,
                         args.seed)
    except ValueError as e:
        ap.error(str(e))
    stop_cmd, start_cmd = (METHODS[args.method] if args.method != "command"
                           else (args.stop_cmd, args.start_cmd))
    problems = preflight(stop_cmd, start_cmd, args.url, args.model)
    if args.dry_run:
        print(f"stop:  {stop_cmd}\nstart: {start_cmd}")
        for k, at in enumerate(times):
            print(f"stop {k}: at {at:.3f} s, down for {args.down_s:g} s")
        print("checks: " + ("ok" if not problems else "FAILED"))
    if problems:
        ap.error("nothing was stopped, because:\n  " + "\n  ".join(problems))
    if args.dry_run:
        return 0
    log = EventLog(args.log, args.name)
    signal.signal(signal.SIGTERM, _interrupt)     # SIGTERM also restarts a stopped server
    try:
        run(args, log)
    except KeyboardInterrupt:
        return 130                                # interrupted; the server was restarted
    finally:
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
