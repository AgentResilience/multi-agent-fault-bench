"""Structural validation of experimental records."""

import json
import unittest
from dataclasses import fields
from pathlib import Path

from jsonschema import Draft202012Validator

from mafb.inference import (
    SCHEMA_VERSION,
    AttemptRecord,
    Endpoint,
    StepContext,
    Single,
    EdgeFirst,
    Limits,
    MockInferenceClient,
    ids,
)

ROOT = Path(__file__).resolve().parents[1]


def load_schema(name):
    return json.loads(
        (ROOT / "schemas" / name).read_text(
            encoding="utf-8"
        )
    )


ATTEMPT_SCHEMA = load_schema("attempt.schema.json")
FAULT_SCHEMA = load_schema("attempt_faults.schema.json")

ATTEMPT_VALIDATOR = Draft202012Validator(ATTEMPT_SCHEMA)
FAULT_VALIDATOR = Draft202012Validator(FAULT_SCHEMA)


def make_context():
    wid = ids.workflow_id(
        "schema-test", "gsm8k-0007", 0
    )
    return StepContext(
        run_id="schema-test",
        workflow_id=wid,
        task_id="gsm8k-0007",
        step_id=ids.step_id(wid, "worker"),
        role="worker",
    )


def make_attempts(fault=None, *, limits=Limits()):
    client = MockInferenceClient(
        answers={"*": "FINAL_ANSWER: 18"},
        faults={"*/a0": fault} if fault else {},
    )

    edge = Endpoint(
        "edge_cpu",
        "http://localhost:18081",
        "mock",
    )
    cloud = Endpoint(
        "cloud",
        "http://localhost:18082",
        "mock",
    )

    policy = (
        EdgeFirst(edge, cloud)
        if fault else Single(edge)
    )

    result = client.complete(
        [{"role": "user", "content": "Solve 12 + 6"}],
        make_context(),
        policy,
        limits,
    )

    return [r.to_dict() for r in result.attempts]


class TestAttemptSchema(unittest.TestCase):

    def setUp(self):
        self.record = make_attempts()[0]

    def test_schema_is_valid(self):
        Draft202012Validator.check_schema(
            ATTEMPT_SCHEMA
        )

    def test_fields_match_dataclass(self):
        expected = {
            f.name for f in fields(AttemptRecord)
        }
        actual = set(ATTEMPT_SCHEMA["properties"])

        self.assertEqual(expected, actual)

    def test_schema_version_matches(self):
        self.assertEqual(
            ATTEMPT_SCHEMA["properties"]
            ["schema_version"]["const"],
            SCHEMA_VERSION,
        )

    def test_all_record_schema_versions(self):
        for name in ("attempt", "workflow", "grade"):
            with self.subTest(name=name):
                schema = load_schema(f"{name}.schema.json")
                Draft202012Validator.check_schema(schema)
                self.assertEqual(schema["properties"]["schema_version"]["const"], SCHEMA_VERSION)

    def test_successful_attempt(self):
        ATTEMPT_VALIDATOR.validate(self.record)

    def test_dispatched_attempt_limits_match_positive_limits_contract(self):
        for field in ("ttft_deadline_s", "stream_idle_s", "step_deadline_s",
                      "read_timeout_s", "connect_timeout_s"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    Limits(**{field: 0})
                self.assertFalse(ATTEMPT_VALIDATOR.is_valid(dict(self.record, **{field: 0})))

    def test_fallback_attempts(self):
        records = make_attempts("conn_reset")
        self.assertEqual(len(records), 2)

        for record in records:
            ATTEMPT_VALIDATOR.validate(record)

    def test_partial_stream_attempt(self):
        records = make_attempts("stream_cut")
        self.assertEqual(len(records), 2)

        for record in records:
            ATTEMPT_VALIDATOR.validate(record)

    def test_missing_required_field(self):
        del self.record["completion_tokens_reported"]

        self.assertFalse(
            ATTEMPT_VALIDATOR.is_valid(self.record)
        )

    def test_unknown_field(self):
        self.record["fault_exposed"] = True

        self.assertFalse(
            ATTEMPT_VALIDATOR.is_valid(self.record)
        )

    def test_negative_token_count(self):
        self.record["completion_tokens_reported"] = -1

        self.assertFalse(
            ATTEMPT_VALIDATOR.is_valid(self.record)
        )

    def test_boolean_is_not_token_count(self):
        self.record["completion_tokens_reported"] = True

        self.assertFalse(
            ATTEMPT_VALIDATOR.is_valid(self.record)
        )

    def test_unknown_token_count_allowed(self):
        self.record["completion_tokens_reported"] = None

        self.assertTrue(
            ATTEMPT_VALIDATOR.is_valid(self.record)
        )

    def test_invalid_hash(self):
        self.record["content_sha256"] = "not-a-hash"

        self.assertFalse(
            ATTEMPT_VALIDATOR.is_valid(self.record)
        )

    def test_invalid_status(self):
        self.record["status"] = "something_else"

        self.assertFalse(
            ATTEMPT_VALIDATOR.is_valid(self.record)
        )


class TestFaultSchema(unittest.TestCase):

    def setUp(self):
        attempt = make_attempts()[0]

        self.record = {
            "attempt_id": attempt["attempt_id"],
            "fault_key": attempt["fault_key"],
            "reached_server": None,
            "fault_event_ids": [],
            "fault_rule_ids": [],
            "fault_exposed": None,
        }

    def test_schema_is_valid(self):
        Draft202012Validator.check_schema(
            FAULT_SCHEMA
        )

    def test_unknown_exposure_is_valid(self):
        FAULT_VALIDATOR.validate(self.record)

    def test_confirmed_exposure_is_valid(self):
        self.record["fault_exposed"] = True
        self.record["fault_event_ids"] = ["event-001"]

        FAULT_VALIDATOR.validate(self.record)

    def test_invalid_exposure_type(self):
        self.record["fault_exposed"] = "unknown"

        self.assertFalse(
            FAULT_VALIDATOR.is_valid(self.record)
        )

    def test_duplicate_event_ids(self):
        self.record["fault_event_ids"] = ["e1", "e1"]

        self.assertFalse(
            FAULT_VALIDATOR.is_valid(self.record)
        )


if __name__ == "__main__":
    unittest.main()
