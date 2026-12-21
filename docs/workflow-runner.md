# Workflow runner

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
synchronous call. A step overrun beyond the 1 µs timing tolerance or a
measured workflow overrun retains the observed attempt, elapsed time and
candidate and ends the workflow with `deadline_exceeded`. For real execution
the default clock uses `perf_counter` elapsed time and the process's one
epoch anchor in `mafb.inference.clock`, shared with the inference client, so a
wall-clock jump during a run cannot misalign steps and attempts. With `MockInferenceClient`, the runner reads `now(workflow_id)`
and uses `advance(workflow_id, seconds)` to charge the deterministic prompt
time configured by `simulated_prompt_s`, which defaults to zero. An injected
clock must share the attempt telemetry timeline. An exhausted budget before
dispatch produces a failed step with no attempt.

`run_batch` takes a client factory, tasks, separate answers, an output directory,
a run ID and an inference policy. It bounds simultaneous workflows by
`concurrency`, calls the client factory for each workflow, and writes finalized
records in input order. A shared mock client provides independent clocks
and a concurrency-safe attempt sink. The experiment owner manages the sink and
manifest. Record the expected workflow count from the submitted workload before
execution. After all logs are closed, record actual row counts by filename and
the verified model digest and hardware tier for each endpoint used. If fault
evidence is added later, record its row count in the manifest too. The manifest
format is defined in the [record validator contract](../schemas/README.md).
`python -m mafb.manifest start` and `finalize` write it: see `mafb/manifest.py`.
For computed token counts, pass `HFTokenCounter` from `mafb.tokenizer` as the
real client's `token_counter`; `python -m mafb.token_check` reports how closely
computed and reported counts agree.
The runner creates exclusive workflow and grade logs and flushes each row.
When a client raises, the runner stops submitting jobs as soon as it observes
the error, writes finalized results from jobs already in flight, and propagates
the error. Directory validation detects an incomplete pair if execution is
interrupted between the two writes. Use a fresh output directory for a retry.

The return value reports completed accuracy over completed workflows and
salvaged-answer accuracy over noncompleted workflows with a retained candidate.
The primary reliability measure divides correct completions within the workflow
deadline by all submitted workflows. A batch without a workflow deadline
returns a null reliability rate. A second rejection counts as completed and
the independent numerical grade determines whether the answer was correct.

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

The merged mock preserves multiline answers and uses independent workflow
clocks. It compares deadlines as offsets from the attempt start and adds the
epoch only when writing records, so outcomes do not depend on the start time,
even for sub-microsecond budget separations.
