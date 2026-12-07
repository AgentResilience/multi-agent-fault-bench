"""Integration tests for the run-directory validator."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mafb.inference import SCHEMA_VERSION
from mafb.validate import validate_run_directory

from test_run_validation import make_run


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


class TestValidateCLI(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        attempts, workflows, grades, faults = make_run(True)

        files = {
            "attempts.jsonl": attempts,
            "workflows.jsonl": workflows,
            "grades.jsonl": grades,
            "attempt_faults.jsonl": faults,
        }

        for name, records in files.items():
            write_jsonl(self.root / name, records)

        self.manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": workflows[0]["run_id"],
            "started_utc": "2026-12-06T04:00:00Z",
            "ended_utc": "2026-12-06T04:01:00Z",
            "code_commit": "b" * 40,
            "code_dirty": False,
            "config_sha256": "c" * 64,
            "fault_config_sha256": "d" * 64,
            "seed": 7,
            "fault_protocol": "pilot-v1",
            "prompt_version": "v1",
            "task_set_sha256": "e" * 64,
            "expected_workflow_count": 1,
            "record_counts": {name: len(rows) for name, rows in files.items()},
            "endpoints": {
                row["endpoint"]: {
                    "model": row["model"],
                    "model_digest": "sha256:" + "a" * 64,
                    "backend_version": "1.0",
                    "hardware_tier": row["endpoint"],
                }
                for row in attempts
            },
        }

        self.write_manifest()

    def write_manifest(self):
        (self.root / "manifest.json").write_text(
            json.dumps(self.manifest),
            encoding="utf-8",
        )

    def cli(self, *flags):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "mafb.validate",
                str(self.root),
                *flags,
            ],
            capture_output=True,
            text=True,
        )

    def test_valid_directory(self):
        self.assertEqual(
            validate_run_directory(self.root),
            [],
        )

    def test_required_manifest_metadata(self):
        for metadata, invalid in (
            (self.manifest, {
                "code_commit": "b" * 39, "code_dirty": 0, "config_sha256": "g" * 64,
                "fault_config_sha256": "d" * 63, "seed": True, "fault_protocol": 1,
                "prompt_version": " ", "task_set_sha256": "e" * 65,
                "expected_workflow_count": True, "record_counts": [],
            }),
            (self.manifest["endpoints"]["cloud"], {
                "model": 1, "model_digest": "a" * 63, "backend_version": "",
                "hardware_tier": None,
            }),
        ):
            for key, bad_value in invalid.items():
                original = metadata.pop(key)
                with self.subTest(missing=key):
                    self.write_manifest()
                    self.assertIn(key, "\n".join(validate_run_directory(self.root)))
                with self.subTest(key=key, value=bad_value):
                    metadata[key] = bad_value
                    self.write_manifest()
                    self.assertIn(key, "\n".join(validate_run_directory(self.root)))
                metadata[key] = original

    def test_manifest_model_must_match_attempts(self):
        self.manifest["endpoints"]["cloud"]["model"] = "different"
        self.write_manifest()
        self.assertIn("model disagrees", "\n".join(validate_run_directory(self.root)))

    def test_informational_manifest_metadata_is_unconstrained(self):
        self.manifest.update(notes={"pilot": "first"}, task_set=None, python=3.12)
        self.manifest["endpoints"]["cloud"].update(url=None, keep_alive=0, quantization=None)
        self.write_manifest()
        self.assertEqual(validate_run_directory(self.root), [])

    def test_valid_cli(self):
        result = self.cli("--require-faults")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS", result.stdout)

    def test_missing_required_file(self):
        (self.root / "grades.jsonl").unlink()

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn("grades.jsonl", result.stderr)

    def test_malformed_json(self):
        path = self.root / "attempts.jsonl"

        with path.open("a") as f:
            f.write("{invalid json}\n")

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn("attempts.jsonl:3", result.stderr)

    def test_non_object_json(self):
        (self.root / "grades.jsonl").write_text(
            "[]\n"
        )

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn("Expected a JSON object", result.stderr)

    def test_duplicate_json_key(self):
        path = self.root / "grades.jsonl"

        path.write_text(
            '{"task_id":"a","task_id":"b"}\n'
        )

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn("Duplicate JSON key", result.stderr)

    def test_nonfinite_json(self):
        path = self.root / "grades.jsonl"

        path.write_text('{"value":NaN}\n')

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn("Invalid JSON constant", result.stderr)

    def test_missing_optional_fault_file(self):
        (self.root / "attempt_faults.jsonl").unlink()
        del self.manifest["record_counts"]["attempt_faults.jsonl"]
        self.write_manifest()

        self.assertEqual(self.cli().returncode, 0)

    def test_missing_required_fault_file(self):
        (self.root / "attempt_faults.jsonl").unlink()

        result = self.cli("--require-faults")

        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "attempt_faults.jsonl",
            result.stderr,
        )

    def test_missing_manifest(self):
        (self.root / "manifest.json").unlink()

        self.assertEqual(self.cli().returncode, 1)

    def test_records_only(self):
        (self.root / "manifest.json").unlink()

        self.assertEqual(
            self.cli("--records-only").returncode,
            0,
        )

    def test_manifest_run_id_mismatch(self):
        self.manifest["run_id"] = "wrong-run"
        self.write_manifest()

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn("run_id mismatch", result.stderr)

    def test_manifest_schema_version_mismatch(self):
        self.manifest["schema_version"] = "0.0"
        self.write_manifest()

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "schema_version mismatch",
            result.stderr,
        )

    def test_unfinished_run(self):
        self.manifest["ended_utc"] = None
        self.write_manifest()

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "not been finalized",
            result.stderr,
        )

    def test_manifest_detects_missing_workflow_and_malformed_metadata(self):
        self.manifest["expected_workflow_count"] = 2
        self.manifest["record_counts"]["grades.jsonl"] = 2
        self.manifest["ended_utc"] = "not a timestamp"
        del self.manifest["endpoints"]["cloud"]
        self.manifest["endpoints"]["edge_cpu"]["model_digest"] = ""
        self.write_manifest()
        errors = "\n".join(validate_run_directory(self.root))
        for message in ("expected_workflow_count", "record_counts", "ended_utc", "cloud", "model_digest"):
            self.assertIn(message, errors)

    def test_deeply_nested_input_has_clean_diagnostic(self):
        (self.root / "grades.jsonl").write_text('{"value":' + "[" * 2000 + "0" + "]" * 2000 + '}\n')
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("grades.jsonl:1:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_empty_run(self):
        for name in (
            "attempts.jsonl",
            "workflows.jsonl",
            "grades.jsonl",
            "attempt_faults.jsonl",
        ):
            (self.root / name).write_text("")

        result = self.cli()

        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "no finalized workflows",
            result.stderr,
        )


if __name__ == "__main__":
    unittest.main()
