# Experimental records

The Draft 2020-12 schemas define version 0.2. Attempts, workflows and grades carry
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

Attempt outcome fields must agree:

| `status` | `error_kind` | `cancelled_by_client` |
| --- | --- | --- |
| `ok` | null | false |
| `aborted` | `ttft_deadline`, `stream_idle`, `step_deadline` | true |
| `aborted` | `read_timeout` | false |
| `transport_error` | `connect_timeout`, `conn_refused`, `conn_reset`, `stream_cut`, `stream_incomplete` | false |
| `http_error` | `http_<code>`, matching the recorded `http_status` in 400–599 | false |
| `protocol_error` | `bad_json` | false |

An HTTP status in 400–599 requires `http_error`. A cloud fallback records
`ttft_deadline_s` as null.

Workflow steps are causal within their own workflow, and independent workflows
may overlap. A checker rejection permits one correction. A second rejection
completes the execution path and remains a rejection. An invalid checker response
fails execution while allowing a numerical grade on the latest successful worker
output. A length-limited response keeps its finish reason and follows the same
strict output parser.

## Validation

```sh
python -m mafb.validate path/to/run
python -m mafb.validate path/to/run --records-only
python -m mafb.validate path/to/run --require-faults
python -m unittest discover -s tests -p 'test_*.py'
```

Exit 0 means the requested checks passed. Exit 1 reports bad input or record
invariants. Exit 2 reports CLI usage errors. The CLI warns on measured workflow
overruns and step overruns beyond the 1 µs timing tolerance. Overruns that
require `deadline_exceeded` retain their recorded elapsed time, attempts and
candidate.
The workflow's `deadline_met` compares recorded elapsed time with the workflow
budget. A logical step can exhaust its own deadline while the workflow budget
remains. An exhausted workflow or logical step can record a zero budget and
an empty attempt list. Limits on dispatched attempts are strictly positive
when present.

Use `validate_record(kind, row)` for structural and local semantic checks and
`validate_run_records(attempts, workflows, grades, faults=None)` for joined
records. Both return error lists. `validate_run_directory` also enforces strict
UTF-8 JSON input with unique object keys and finalized manifest checks by
default. A missing fault file means evidence is unavailable. If present, it must
cover every attempt. `--require-faults` requires that file.

A valid fault record looks like this:

```json
{"attempt_id":"pilot1/gsm8k-0007/r0/single0/a0","fault_key":"gsm8k-0007/r0/single0/a0","reached_server":null,"fault_event_ids":[],"fault_rule_ids":[],"fault_exposed":null}
```

Changing `fault_exposed` to true in that record is invalid without supporting
events. Changing the fault key fails joined validation. A false
`reached_server` conflicts with observed model content, a model finish reason
or server-reported token usage. HTTP headers or status alone may come from an
intermediary. See
`tests/test_workflow_integration.py` for complete run examples, including
a valid numerical grade with an invalid checker verdict.

### Finalized manifest

The CLI checks these fields by default. Use `--records-only` to validate the
JSONL files without a manifest.

| Field | Validation |
| --- | --- |
| `schema_version`, `run_id` | Match the current schema and recorded run identity. |
| `started_utc`, `ended_utc` | ISO 8601 UTC timestamps in chronological order. |
| `code_commit`, `code_dirty` | Full 40-digit hexadecimal Git commit ID and a JSON boolean. |
| `config_sha256`, `fault_config_sha256`, `task_set_sha256` | 64 hexadecimal digits each. |
| `seed` | JSON integer. |
| `fault_protocol`, `prompt_version` | Nonempty strings. |
| `expected_workflow_count` | Positive integer from the submitted workload, matching the number of workflow rows. |
| `record_counts` | Exact row counts keyed by JSONL filename, including the fault file when present. |
| `endpoints` | Metadata for each observed endpoint. Each entry requires nonempty `model`, `backend_version` and `hardware_tier`, and a 64-digit hexadecimal `model_digest` with an optional `sha256:` prefix. The model must match all recorded attempts for the endpoint. |

Informational fields may include `url`, `task_set`, `quantization`,
`num_parallel`, `keep_alive`, `os`, `driver`, `machine_owner`, `client_host`,
`python`, `requests_version`, `power_state` and `notes`. Manifests written by
`python -m mafb.manifest` also record `code_status`, `model_recheck`,
`tokenizer`, `tokenizer_recheck`, `clock_anchor`, `clock_anchor_shared` and each
endpoint's `ollama_url`.

Hash checks validate the recorded format. Confirming the actual Git checkout,
configuration, model or dataset requires the corresponding artifacts.
