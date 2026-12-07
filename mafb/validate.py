"""Validate persisted MAFB runs and expose the validation API."""

from __future__ import annotations

import json
import re
import warnings
from datetime import datetime, timedelta
from pathlib import Path

from ._record_validation import finite_numbers, validate_record
from ._run_validation import overran, validate_run_records


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def unique_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def parse_json(text):
    try:
        value = json.loads(
            text,
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
        if not finite_numbers(value):
            raise ValueError("JSON contains a non-finite or out-of-range number")
    except RecursionError as exc:
        raise ValueError("JSON is nested too deeply") from exc
    return value


def read_jsonl(path):
    records = []
    errors = []

    try:
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                try:
                    record = parse_json(line)

                    if not isinstance(record, dict):
                        raise ValueError(
                            "Expected a JSON object"
                        )

                    records.append(record)

                except ValueError as exc:
                    errors.append(
                        f"{path.name}:{line_number}: {exc}"
                    )

    except (OSError, UnicodeError) as exc:
        errors.append(f"{path.name}: {exc}")

    return records, errors


def validate_manifest(manifest, records, counts):
    from .inference import SCHEMA_VERSION

    errors = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id or "/" in run_id:
        errors.append("missing or invalid run_id")
    else:
        for kind, rows in records.items():
            if any(row.get("run_id") != run_id for row in rows):
                errors.append(f"{kind} run_id mismatch")

    timestamps = {}
    for key in ("started_utc", "ended_utc"):
        try:
            value = manifest.get(key)
            if not isinstance(value, str) or "T" not in value:
                raise ValueError
            stamp = datetime.fromisoformat(value)
            if stamp.utcoffset() != timedelta(0):
                raise ValueError
            timestamps[key] = stamp
        except ValueError:
            errors.append(f"invalid {key} UTC timestamp" + (": run has not been finalized" if key == "ended_utc" else ""))
    if timestamps.keys() == {"started_utc", "ended_utc"} and timestamps["ended_utc"] < timestamps["started_utc"]:
        errors.append("ended_utc precedes started_utc")

    for key, pattern in (
        ("code_commit", r"[a-fA-F0-9]{40}"),
        ("config_sha256", r"[a-fA-F0-9]{64}"),
        ("fault_config_sha256", r"[a-fA-F0-9]{64}"),
        ("task_set_sha256", r"[a-fA-F0-9]{64}"),
    ):
        value = manifest.get(key)
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            errors.append(f"missing or invalid {key}")
    if type(manifest.get("code_dirty")) is not bool:
        errors.append("code_dirty must be a boolean")
    if type(manifest.get("seed")) is not int:
        errors.append("seed must be an integer")
    for key in ("fault_protocol", "prompt_version"):
        value = manifest.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key} must be a nonempty string")

    expected = manifest.get("expected_workflow_count")
    if type(expected) is not int or expected < 1:
        errors.append("expected_workflow_count must be a positive integer")
    elif expected != counts["workflows.jsonl"]:
        errors.append(f"expected_workflow_count is {expected}, found {counts['workflows.jsonl']} workflows")

    declared_counts = manifest.get("record_counts")
    if not isinstance(declared_counts, dict):
        errors.append("missing or invalid record_counts")
    else:
        for filename, count in counts.items():
            declared = declared_counts.get(filename)
            if type(declared) is not int or declared != count:
                errors.append(f"record_counts for {filename} must equal {count}")
        if "attempt_faults.jsonl" in declared_counts and "attempt_faults.jsonl" not in counts:
            errors.append("record_counts declares a missing attempt_faults.jsonl")

    endpoints = manifest.get("endpoints")
    if not isinstance(endpoints, dict):
        return errors + ["missing or invalid endpoints"]
    observed = {}
    for row in records["attempts"]:
        name, model = row.get("endpoint"), row.get("model")
        if isinstance(name, str) and isinstance(model, str):
            observed.setdefault(name, set()).add(model)
    for name in sorted(observed.keys() | endpoints.keys()):
        metadata = endpoints.get(name)
        if not isinstance(metadata, dict):
            errors.append(f"missing or invalid metadata for endpoint {name}")
            continue
        digest = metadata.get("model_digest")
        if not isinstance(digest, str) or not re.fullmatch(r"(?:sha256:)?[a-fA-F0-9]{64}", digest):
            errors.append(f"endpoint {name} has an invalid model_digest")
        for key in ("model", "backend_version", "hardware_tier"):
            value = metadata.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"endpoint {name} has an invalid {key}")
        model = metadata.get("model")
        if isinstance(model, str) and name in observed and observed[name] != {model}:
            errors.append(f"endpoint {name} model disagrees with recorded attempts")
    return errors


def validate_run_directory(
    run_dir,
    require_faults=False,
    records_only=False,
    *,
    report_overruns=False,
):
    """Validate persisted records in a finalized run."""

    root = Path(run_dir)
    errors = []

    if not root.is_dir():
        return [f"Run directory does not exist: {root}"]

    files = {
        "attempts": "attempts.jsonl",
        "workflows": "workflows.jsonl",
        "grades": "grades.jsonl",
    }

    records = {}

    for kind, filename in files.items():
        records[kind], problems = read_jsonl(
            root / filename
        )
        errors.extend(problems)

    fault_path = root / "attempt_faults.jsonl"
    faults = None

    if fault_path.exists() or require_faults:
        faults, problems = read_jsonl(fault_path)
        errors.extend(problems)

    if errors:
        return errors

    if not records["workflows"]:
        errors.append("Run contains no finalized workflows")

    errors.extend(
        validate_run_records(
            records["attempts"],
            records["workflows"],
            records["grades"],
            faults,
        )
    )

    if not records_only:
        path = root / "manifest.json"

        try:
            manifest = parse_json(
                path.read_text(encoding="utf-8")
            )

            if not isinstance(manifest, dict):
                raise ValueError(
                    "Expected a JSON object"
                )

            counts = {filename: len(records[kind]) for kind, filename in files.items()}
            if faults is not None:
                counts[fault_path.name] = len(faults)
            errors.extend(f"manifest.json: {error}" for error in validate_manifest(manifest, records, counts))

        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"manifest.json: {exc}")

    if report_overruns and not errors:
        for workflow in records["workflows"]:
            records_with_budgets = [
                (workflow, "workflow_id", "workflow_deadline_s"),
                *((step, "step_id", "step_deadline_s") for step in workflow["steps"]),
            ]
            for record, identity, limit in records_with_budgets:
                budget = record[limit]
                exceeded = (
                    workflow["deadline_met"] is False if record is workflow
                    else overran(record, limit)
                )
                if exceeded:
                    warnings.warn(
                        f"{record[identity]} exceeded {limit} by "
                        f"{record['total_s'] - budget:.9g}s",
                        stacklevel=2,
                    )
    return errors


def main(argv=None):
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Validate MAFB experimental run records and finalized run metadata"
    )

    parser.add_argument(
        "run_dir",
        type=Path,
        help="Path to the experimental run directory",
    )

    parser.add_argument(
        "--require-faults",
        action="store_true",
        help="Require complete post-run fault evidence",
    )

    parser.add_argument(
        "--records-only",
        action="store_true",
        help="Skip manifest validation",
    )

    args = parser.parse_args(argv)

    errors = validate_run_directory(
        args.run_dir,
        require_faults=args.require_faults,
        records_only=args.records_only,
        report_overruns=True,
    )

    if errors:
        print(
            f"FAIL: {len(errors)} validation error(s)",
            file=sys.stderr,
        )

        for error in errors:
            print(f"  - {error}", file=sys.stderr)

        return 1

    print(f"PASS: {args.run_dir}")
    print("Record schemas and run invariants satisfied")

    if args.records_only:
        print("Manifest validation skipped")
    else:
        print("Manifest checks satisfied")

    if not (args.run_dir / "attempt_faults.jsonl").exists():
        print("Fault evidence not yet available")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
