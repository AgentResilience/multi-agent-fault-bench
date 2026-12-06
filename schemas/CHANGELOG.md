# Schema changelog

## 0.3

Initial machine-readable schemas corresponding to the
shared inference types introduced in PR #1.

- One record per physical inference attempt.
- Deterministic workflow, step, attempt and fault identities.
- Separate post-execution fault-evidence records.
- Nullable fields for unobserved measurements.
- Distinct reported and computed token counts.
- Explicit execution limits and outcome classifications.
- Structural validation using JSON Schema Draft 2020-12.

The earlier design documents described schema version 0.2.
Version 0.3 follows the shared AttemptRecord implementation.

### Workflow and grade records

- Ordered workflow steps with explicit attempt references.
- Maximum five logical steps and one semantic correction.
- Separate execution, checker and correctness outcomes.
- Workflow and step deadline metadata.
- Independent numerical grading with decimal strings.
- Explicit distinction between unparseable and unevaluated answers.
