# Workflow runner draft

`mafb.workflow.run_workflow` runs one question through a supplied
`InferenceClient`. Use `single=True` for the single-agent baseline. The
multi-agent path runs planner, worker and checker, followed by one worker and
checker correction if the first checker rejects. An invalid verdict terminates
the path. Two rejections complete execution with a rejection. The latest
successful worker response remains the candidate if a later step fails.

Configure prompts with `Prompts` and per-role generation with a mapping of
role names to `Generation`. The multi-agent defaults preserve the prototype
v0.2.0 prompt wording and strict line-based parsers. The baseline reuses the
worker instructions with a fixed direction to solve directly. The final
response, execution outcome, checker verdict, completion reason and independent
numerical grade are separate fields across the linked records.

Workflow budgets cover prompt construction and dispatch. The client receives
the remaining budget capped by the step limit. The runner cannot interrupt a
synchronous call. A measured overrun retains the observed attempt and candidate
and ends the workflow. Use a clock that shares the attempt telemetry epoch.
Deterministic clients can advance a shared per-workflow clock.

`run_batch` takes a client factory, tasks, separate answers, an output directory,
a run ID and an inference policy. It bounds simultaneous workflows by
`concurrency`, uses one client per workflow and writes finalized records in
input order. Configure the factory's clients to use a shared, concurrency-safe
attempt sink. The experiment owner owns the sink lifecycle and manifest.
The runner creates exclusive workflow and grade logs and flushes each row. If
execution is interrupted between the two writes, directory validation detects
the incomplete pair. Use a fresh output directory for a retry.

## Dataset preparation

```sh
python -m mafb.tasks /path/to/gsm8k_test.jsonl /path/to/new-workload-dir
```

Preparation checks the pinned source SHA-256 and row count, selects disjoint
subsets by SHA-256 rank with seed 42, and emits question and reference files
plus a manifest. The previously recorded checksums are in
[gsm8k-dataset-manifest.json](gsm8k-dataset-manifest.json). Load question files
with `mafb.tasks.load_tasks` and reference files with `load_answers`. Only
the question and preceding model responses enter the prompt builders.

The historical v0.2.0 prompt probe supplied evidence of alternate marker
formatting and a checker accepting a wrong candidate. Its direct HTTP calls
remain in the prototype. The runner tests these failure classes through
scripted inference and retains length-limited responses with their finish
reason. Any change to prompt wording, parsing or generation defaults should
be evaluated separately on pilot inputs. This draft ran no model probes or
reserved-subset evaluations.

The PR1 mock revision still reconstructs multiline text and uses a simulated
clock local to each call. Runner integration waits for the shared inference
client to preserve line breaks, respect deadlines and agree on a clock.
Confirm with the schema reviewers how partial workflows, deadline outcomes and
final rejected candidates are interpreted before starting experiments.
