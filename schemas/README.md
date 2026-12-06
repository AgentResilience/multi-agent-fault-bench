# Experimental records

The Draft 2020-12 schemas define version 0.3. Attempts, workflows and grades carry
the version declared by the inference interface. Fault rows inherit the run's
version. Schema changes should update the changelog, compatibility tests and the
shared version when breaking existing readers.

Each schema's `required` list defines the keys that must be present. Nullable
fields must still be present when required.

| File | Unit | Nullable fields and interpretation |
| --- | --- | --- |
| attempts.jsonl | One physical inference request | Retry link, optional deadlines, unobserved timing and token fields, unavailable HTTP status and outcome details. Finalized rows require end time and duration. |
| workflows.jsonl | One finalized task repetition | Deadline and measured deadline result, failure reason, checker verdict, final candidate and its step. Each logical step identifies its attempts and carries nullable retry, deadline, failure and serving metadata. |
| grades.jsonl | One independent numerical grade per workflow | Extracted answer is null when unparseable or unevaluated. Correctness is false when unparseable and null when there is no candidate. The expected value is required as a decimal string. |
| attempt_faults.jsonl | One post-run evidence row per attempt when generated | Server reach and exposure may be unknown. Empty event and rule arrays alone do not establish absence of exposure. |

Reported token counts come from server usage. Computed counts require a named
tokenizer. SSE content chunks are a separate observation and can be used as an
explicit TPOT basis. Missing counts stay null, while zero is an observed count.

Workflow steps are causal within their own workflow, and independent workflows
may overlap. A checker rejection permits one correction. A second rejection
completes the execution path and remains a rejection. An invalid checker response
fails execution while allowing a numerical grade on the latest successful worker
output. A length-limited response keeps its finish reason and follows the same
strict output parser. These interpretations should be confirmed in joint review.

## Validation

```sh
python -m mafb.validate path/to/run
python -m mafb.validate path/to/run --records-only
python -m mafb.validate path/to/run --require-faults
python -m unittest discover -s tests -p 'test_*.py'
```

Exit 0 means the requested checks passed. Exit 1 reports bad input or record
invariants. Exit 2 reports CLI usage errors. Measured deadline overruns are
retained and reported as warnings on otherwise valid runs. The workflow's
`deadline_met` reflects measured elapsed time when a workflow budget exists.
A logical step can exhaust its own deadline while the workflow budget remains.

Use `validate_record(kind, row)` for structural and local semantic checks and
`validate_run_records(attempts, workflows, grades, faults=None)` for joined
records. Both return error lists. `validate_run_directory` also enforces strict
UTF-8 JSON input with unique object keys and preliminary manifest checks by
default. A missing fault file means evidence is unavailable. If present, it must
cover every attempt. `--require-faults` requires that file.

A valid fault record looks like this:

```json
{"attempt_id":"pilot1/gsm8k-0007/r0/single0/a0","fault_key":"gsm8k-0007/r0/single0/a0","reached_server":null,"fault_event_ids":[],"fault_rule_ids":[],"fault_exposed":null}
```

Changing `fault_exposed` to true in that record is invalid without supporting
events. Changing the fault key fails joined validation. See
`tests/test_workflow_integration.py` for complete run examples, including
a valid numerical grade with an invalid checker verdict.

The manifest currently checks version, run identity and a nonblank
`ended_utc` string. Coordinate timestamp format, configuration, code revision,
model digests, hardware/software metadata, workload identity, seeds, fault
configuration and final counts with the manifest writer before enforcing a
complete contract. The legacy harness manifest is a separate format.
Validation verifies content hashes and grade provenance. Prompt hashes,
ground-truth dataset provenance and proxy event attribution require external
evidence.
