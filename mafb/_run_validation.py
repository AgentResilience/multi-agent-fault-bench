"""Cross-record checks for finalized runs."""

from decimal import Decimal

from ._record_validation import TIME_TOLERANCE, exceeds_budget, validate_record
from ._output import extract_prediction, parse_verdict


def overran(record, limit):
    return exceeds_budget(record["total_s"], record[limit])


def validate_run_records(
    attempts,
    workflows,
    grades,
    faults=None,
):
    """Validate relationships between finalized run records.

    faults=None means post-run fault analysis has not run.
    An explicit fault list must cover every attempt.
    """
    attempts, workflows, grades = map(list, (attempts, workflows, grades))
    faults = None if faults is None else list(faults)
    errors = []

    def require(condition, message):
        if not condition:
            errors.append(message)

    groups = [
        ("attempt", attempts),
        ("workflow", workflows),
        ("grade", grades),
    ]

    if faults is not None:
        groups.append(("fault", faults))

    # Validate records before accessing their fields.
    for kind, records in groups:
        for i, record in enumerate(records, 1):
            for error in validate_record(kind, record):
                errors.append(
                    f"{kind} record {i}: {error}"
                )

    if errors:
        return errors

    def index_records(records, key, label):
        indexed = {}

        for record in records:
            value = record[key]

            require(
                value not in indexed,
                f"duplicate {label}: {value}",
            )

            indexed[value] = record

        return indexed

    attempt_map = index_records(
        attempts, "attempt_id", "attempt_id"
    )

    workflow_map = index_records(
        workflows, "workflow_id", "workflow_id"
    )

    grade_map = index_records(
        grades, "workflow_id", "grade workflow_id"
    )

    run_ids = {
        record["run_id"]
        for records in (attempts, workflows, grades)
        for record in records
    }

    require(
        len(run_ids) <= 1,
        "records belong to multiple runs",
    )

    referenced_attempts = set()
    expected_answers = {}

    for workflow in workflows:
        wid = workflow["workflow_id"]

        expected_wid = (
            f"{workflow['run_id']}/"
            f"{workflow['task_id']}/"
            f"r{int(workflow['repetition'])}"
        )

        require(
            wid == expected_wid
            and "/" not in workflow["run_id"] and "/" not in workflow["task_id"],
            f"{wid}: invalid workflow identity",
        )

        steps = workflow["steps"]

        step_map = index_records(
            steps, "step_id", "step_id"
        )

        role_counts = {}
        previous_end = workflow["t_start"]
        previous_worker = None
        latest_candidate = None
        verdict = None
        semantic_retries = 0
        physical_attempt_count = 0
        step_deadline_hit = False
        edge_endpoint = None

        # Allow valid prefixes when a workflow fails.
        roles = [step["role"] for step in steps]
        multi_path = [
            "planner", "worker", "checker",
            "worker", "checker",
        ]

        require(
            roles == ["single"]
            or roles == multi_path[:len(roles)],
            f"{wid}: invalid workflow step sequence",
        )

        if workflow["status"] == "completed":
            require(
                roles in (
                    ["single"],
                    multi_path[:3],
                    multi_path,
                ),
                f"{wid}: incomplete successful workflow",
            )

            require(
                workflow["final_answer"] is not None,
                f"{wid}: completed without final answer",
            )

        for position, step in enumerate(steps):
            sid = step["step_id"]
            role = step["role"]

            role_index = role_counts.get(role, 0)
            role_counts[role] = role_index + 1

            require(
                sid == f"{wid}/{role}{role_index}",
                f"{sid}: invalid step identity",
            )

            require(
                step["t_start"] + TIME_TOLERANCE
                >= previous_end,
                f"{sid}: overlaps preceding step",
            )

            require(
                step["t_end"]
                <= workflow["t_end"] + TIME_TOLERANCE,
                f"{sid}: ends outside workflow",
            )

            previous_end = step["t_end"]
            step_overrun = overran(step, "step_deadline_s")
            step_deadline_hit |= step_overrun
            if step_overrun:
                require(position == len(steps) - 1, f"{sid}: execution continued after step overrun")
            workflow_budget = workflow["workflow_deadline_s"]
            if exceeds_budget(step["t_end"] - workflow["t_start"], workflow_budget):
                require(position == len(steps) - 1, f"{sid}: execution continued after workflow overrun")

            if role == "worker" and role_index == 1:
                require(verdict == "reject", f"{sid}: correction requires checker rejection")
                verdict = None

            if role == "worker":
                if role_index == 1:
                    semantic_retries += 1

                    require(
                        step["semantic_retry_of"]
                        == previous_worker,
                        f"{sid}: invalid semantic retry reference",
                    )
                else:
                    require(
                        step["semantic_retry_of"] is None,
                        f"{sid}: unexpected semantic retry reference",
                    )

                previous_worker = sid

            else:
                require(
                    step["semantic_retry_of"] is None,
                    f"{sid}: unexpected semantic retry reference",
                )

            if step["status"] == "failed":
                require(
                    position == len(steps) - 1,
                    f"{sid}: execution continued after failed step",
                )

            if workflow["status"] == "completed":
                require(
                    step["status"] == "ok",
                    f"{sid}: failed step in completed workflow",
                )

            step_attempts = []

            for index, aid in enumerate(step["attempt_ids"]):
                require(
                    aid not in referenced_attempts,
                    f"{aid}: attempt referenced more than once",
                )

                referenced_attempts.add(aid)

                attempt = attempt_map.get(aid)

                if attempt is None:
                    errors.append(
                        f"{sid}: missing attempt {aid}"
                    )
                    continue

                step_attempts.append(attempt)

                for key in (
                    "run_id", "workflow_id", "task_id"
                ):
                    require(
                        attempt[key] == workflow[key],
                        f"{aid}: {key} disagrees with workflow",
                    )

                for key in (
                    "step_id", "role", "semantic_retry_of"
                ):
                    require(
                        attempt[key] == step[key],
                        f"{aid}: {key} disagrees with step",
                    )

                require(
                    attempt["attempt_index"] == index,
                    f"{aid}: attempts not consecutively indexed",
                )

                expected_policy = (
                    "edge_first"
                    if workflow["strategy"] == "edge_first"
                    else "single"
                )

                routes = {
                    "edge_only": ({"edge_cpu", "edge_gpu"},),
                    "cloud_only": ({"cloud"},),
                    "edge_first": ({"edge_cpu", "edge_gpu"}, {"cloud"}),
                }
                allowed = routes[workflow["strategy"]]
                require(
                    index < len(allowed) and attempt["endpoint"] in allowed[index],
                    f"{aid}: endpoint disagrees with strategy and attempt index",
                )
                if attempt["endpoint"] in {"edge_cpu", "edge_gpu"}:
                    if edge_endpoint is None:
                        edge_endpoint = attempt["endpoint"]
                    require(attempt["endpoint"] == edge_endpoint, f"{aid}: edge endpoint changed within workflow")

                require(
                    attempt["policy"] == expected_policy,
                    f"{aid}: policy disagrees with strategy",
                )

                require(
                    attempt["t_start"] + TIME_TOLERANCE
                    >= step["t_start"],
                    f"{aid}: starts outside step",
                )

                require(
                    attempt["t_end"]
                    <= step["t_end"] + TIME_TOLERANCE,
                    f"{aid}: ends outside step",
                )

            physical_attempt_count += len(
                step["attempt_ids"]
            )
            if step_attempts and step["step_deadline_s"] is not None:
                dispatched_budget = step_attempts[0]["step_deadline_s"]
                if dispatched_budget is not None:
                    require(
                        not exceeds_budget(dispatched_budget, step["step_deadline_s"]),
                        f"{sid}: dispatched deadline exceeds step budget",
                    )

            for first, second in zip(
                step_attempts, step_attempts[1:]
            ):
                require(first["error_kind"] != "step_deadline", f"{sid}: fallback after step deadline")
                require(
                    first["status"] != "ok",
                    f"{sid}: fallback after successful attempt",
                )

                require(
                    second["t_start"] + TIME_TOLERANCE
                    >= first["t_end"],
                    f"{sid}: overlapping attempts",
                )

                require(
                    first["prompt_sha256"]
                    == second["prompt_sha256"],
                    f"{sid}: fallback changed the prompt",
                )
                require(
                    (first["max_tokens"], first["temperature"])
                    == (second["max_tokens"], second["temperature"]),
                    f"{sid}: fallback changed generation settings",
                )

            if workflow["strategy"] != "edge_first":
                require(
                    len(step["attempt_ids"]) <= 1,
                    f"{sid}: single-endpoint strategy fell back",
                )

            last = (
                step_attempts[-1]
                if step_attempts else None
            )

            if step["status"] == "ok":
                require(
                    step["failure_reason"] is None,
                    f"{sid}: successful step has failure reason",
                )

                require(
                    last is not None and last["status"] == "ok",
                    f"{sid}: successful step has no successful attempt",
                )

                if last is not None:
                    if role in ("worker", "single") and last["status"] == "ok":
                        latest_candidate = sid
                    if role == "checker" and last["status"] == "ok":
                        verdict = parse_verdict(last["content"]) or "invalid"
                    require(
                        step["served_by"] == last["endpoint"],
                        f"{sid}: served_by mismatch",
                    )

                    require(
                        step["finish_reason"]
                        == last["finish_reason"],
                        f"{sid}: finish_reason mismatch",
                    )

            else:
                require(
                    step["failure_reason"] is not None,
                    f"{sid}: failed step has no failure reason",
                )

                require(
                    step["served_by"] is None
                    and step["finish_reason"] is None,
                    f"{sid}: failed step contains success metadata",
                )

                require(
                    not any(
                        a["status"] == "ok"
                        for a in step_attempts
                    ),
                    f"{sid}: failed step contains successful attempt",
                )

                if not step["attempt_ids"]:
                    require(
                        step["failure_reason"]
                        == "deadline_exhausted",
                        f"{sid}: failed without an attempt",
                    )
                if step["failure_reason"] == "deadline_exhausted":
                    step_budget = step["step_deadline_s"]
                    workflow_budget = workflow["workflow_deadline_s"]
                    exhausted = (
                        (last is not None and last["error_kind"] == "step_deadline"
                         and last["t_end"] - step_attempts[0]["t_start"] + TIME_TOLERANCE
                         >= last["step_deadline_s"])
                        or (step_budget is not None and step["total_s"] + TIME_TOLERANCE >= step_budget)
                        or (workflow_budget is not None
                            and step["t_end"] - workflow["t_start"] + TIME_TOLERANCE >= workflow_budget)
                    )
                    require(exhausted, f"{sid}: no evidence of deadline exhaustion")
                    step_deadline_hit |= exhausted
                else:
                    require(last is None or last["error_kind"] != "step_deadline",
                            f"{sid}: attempt deadline disagrees with step failure")
                    if workflow["strategy"] == "edge_first" and step["failure_reason"] == "all_attempts_failed":
                        require(len(step_attempts) == 2 or step_overrun
                                or workflow["deadline_met"] is False, f"{sid}: missing cloud fallback")

        require(
            semantic_retries
            == workflow["semantic_retry_count"],
            f"{wid}: semantic retry count mismatch",
        )

        require(
            physical_attempt_count <= 10,
            f"{wid}: physical attempt limit exceeded",
        )

        failure = workflow["failure_reason"]
        status = workflow["status"]
        last_step = steps[-1] if steps else None
        failed_step = last_step and last_step["status"] == "failed"
        if workflow["deadline_met"] is False or step_deadline_hit:
            require(status == "deadline_exceeded", f"{wid}: overrun must be classified as deadline_exceeded")
        require(verdict == workflow["checker_verdict"], f"{wid}: checker verdict disagrees with output")
        if status == "completed" and roles != ["single"]:
            require(
                verdict == "accept" or (verdict == "reject" and len(steps) == 5),
                f"{wid}: completed checker path has no final decision",
            )
        if status == "failed":
            require(
                (failure == "inference_failed" and failed_step
                 and last_step["failure_reason"] == "all_attempts_failed")
                or (failure == "invalid_verdict" and verdict == "invalid" and not failed_step),
                f"{wid}: inconsistent workflow failure classification",
            )
        if status == "deadline_exceeded":
            require(
                failure == "deadline_exhausted"
                and (workflow["deadline_met"] is False or step_deadline_hit),
                f"{wid}: inconsistent deadline failure classification",
            )

        # Final candidate must come from a successful
        # worker or single-agent attempt.
        final_sid = workflow["final_answer_step_id"]

        require(final_sid == latest_candidate, f"{wid}: final answer must use latest successful candidate")

        if final_sid is not None:
            final_step = step_map.get(final_sid)

            if final_step is None:
                errors.append(
                    f"{wid}: missing final answer step"
                )
            else:
                require(
                    final_step["role"] in ("worker", "single"),
                    f"{wid}: invalid final answer role",
                )

                require(
                    final_step["status"] == "ok",
                    f"{wid}: final answer step failed",
                )

                final_attempts = final_step["attempt_ids"]

                if final_attempts:
                    final_attempt = attempt_map.get(
                        final_attempts[-1]
                    )

                    if final_attempt is not None:
                        require(
                            workflow["final_answer"]
                            == final_attempt["content"],
                            f"{wid}: final answer content mismatch",
                        )

        # Every finalized workflow receives one grade.
        grade = grade_map.get(wid)

        if grade is None:
            errors.append(f"{wid}: missing grade")
        else:
            for key in ("run_id", "task_id"):
                require(
                    grade[key] == workflow[key],
                    f"{wid}: grade {key} mismatch",
                )
            expected = Decimal(grade["expected_answer"])
            require(expected_answers.setdefault(workflow["task_id"], expected) == expected,
                    f"{wid}: inconsistent expected answer for task {workflow['task_id']}")

            require(
                (
                    grade["parse_status"] == "not_evaluated"
                ) == (workflow["final_answer"] is None),
                f"{wid}: grade availability mismatch",
            )

            if workflow["final_answer"] is not None:
                prediction = extract_prediction(workflow["final_answer"])
                recorded = grade["extracted_answer"]
                require(
                    (prediction is None and grade["parse_status"] == "unparseable")
                    or (prediction is not None and grade["parse_status"] == "ok"
                        and recorded is not None and Decimal(recorded) == prediction),
                    f"{wid}: grade disagrees with final answer content",
                )

    # Reject orphan records.
    for aid in attempt_map:
        require(
            aid in referenced_attempts,
            f"{aid}: orphan attempt",
        )

    for wid in grade_map:
        require(
            wid in workflow_map,
            f"{wid}: orphan grade",
        )

    # Validate post-run fault evidence if present.
    if faults is not None:
        fault_map = index_records(
            faults, "attempt_id", "fault attempt_id"
        )

        for aid, fault in fault_map.items():
            attempt = attempt_map.get(aid)

            if attempt is None:
                errors.append(
                    f"{aid}: orphan fault record"
                )
                continue

            require(
                fault["fault_key"] == attempt["fault_key"],
                f"{aid}: fault_key mismatch",
            )
            if fault["reached_server"] is False:
                require(
                    all(attempt[key] is None for key in (
                        "t_first_token", "finish_reason", "prompt_tokens_reported",
                        "completion_tokens_reported", "prompt_tokens_cached_reported",
                    )),
                    f"{aid}: reached_server=false contradicts model response evidence",
                )

        for aid in attempt_map:
            require(
                aid in fault_map,
                f"{aid}: missing fault record",
            )

    return errors
