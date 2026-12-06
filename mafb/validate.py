"""Validate persisted MAFB runs and expose the validation API."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from ._record_validation import finite_numbers, validate_record
from ._run_validation import validate_run_records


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
    value = json.loads(
        text,
        parse_constant=reject_constant,
        object_pairs_hook=unique_object,
    )
    if not finite_numbers(value):
        raise ValueError("JSON contains a non-finite number")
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

    # Preliminary manifest checks. The complete manifest
    # contract will be finalized with its writer.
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

            from mafb.inference import SCHEMA_VERSION

            if manifest.get("schema_version") != SCHEMA_VERSION:
                errors.append(
                    "manifest.json: schema_version mismatch"
                )

            run_id = manifest.get("run_id")

            if not isinstance(run_id, str) or not run_id:
                errors.append(
                    "manifest.json: missing or invalid run_id"
                )
            else:
                for kind, rows in records.items():
                    if any(
                        row.get("run_id") != run_id
                        for row in rows
                    ):
                        errors.append(
                            f"manifest.json: {kind} run_id mismatch"
                        )

            if not isinstance(manifest.get("ended_utc"), str) or not manifest["ended_utc"].strip():
                errors.append(
                    "manifest.json: run has not been finalized"
                )

        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"manifest.json: {exc}")

    if report_overruns and not errors:
        from ._record_validation import TIME_TOLERANCE

        for workflow in records["workflows"]:
            records_with_budgets = [
                (workflow, "workflow_id", "workflow_deadline_s"),
                *((step, "step_id", "step_deadline_s") for step in workflow["steps"]),
            ]
            for record, identity, limit in records_with_budgets:
                budget = record[limit]
                if budget is not None and record["total_s"] - budget > TIME_TOLERANCE:
                    warnings.warn(
                        f"{record[identity]} exceeded {limit} by "
                        f"{record['total_s'] - budget:.6f}s",
                        stacklevel=2,
                    )
    return errors


def main(argv=None):
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Validate MAFB experimental run records"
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
        help="Skip preliminary manifest validation",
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
        print("Preliminary manifest checks satisfied")

    if not (args.run_dir / "attempt_faults.jsonl").exists():
        print("Fault evidence not yet available")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
