import argparse
import hashlib
import json
from pathlib import Path

from dataclasses import dataclass

from .evaluator import extract_ground_truth

SEED = 42
PILOT_SIZE = 10
EVALUATION_SIZE = 50

EXPECTED_SHA256 = (
    "3730d312f6e3440559ace48831e51066"
    "acaca737f6eabec99bccb9e4b3c39d14"
)

@dataclass(frozen=True)
class Task:
    task_id: str
    question: str


def load_tasks(path):
    tasks = []
    seen = set()
    for row in _load_rows(path):
        task = Task(row["task_id"], row["question"])
        if task.task_id in seen or not task.task_id or "/" in task.task_id:
            raise ValueError(f"Invalid or duplicate task ID: {task.task_id!r}")
        seen.add(task.task_id)
        tasks.append(task)
    return tasks


def load_answers(path):
    answers = {}
    for row in _load_rows(path):
        key = row["task_id"]
        if key in answers:
            raise ValueError(f"Duplicate answer ID: {key!r}")
        extract_ground_truth(row["answer"])
        answers[key] = row["answer"]
    return answers


def _load_rows(path):
    from .validate import read_jsonl

    rows, errors = read_jsonl(Path(path))
    if errors:
        raise ValueError("\n".join(errors))
    return rows


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_jsonl(path, records):
    with path.open("x", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(
                record,
                ensure_ascii=False,
                sort_keys=True,
            ) + "\n")


def prepare(source, destination):
    raw = source.read_bytes()
    digest = sha256(raw)

    if digest != EXPECTED_SHA256:
        raise ValueError("Dataset checksum mismatch")

    rows = [
        json.loads(line)
        for line in raw.decode("utf-8").splitlines()
        if line.strip()
    ]

    if len(rows) != 1319:
        raise ValueError("Unexpected dataset size")

    ranked = sorted(
        range(len(rows)),
        key=lambda i: (
            sha256(f"{SEED}:{i}".encode()),
            i,
        ),
    )

    subsets = {
        "pilot": ranked[:PILOT_SIZE],
        "evaluation": ranked[
            PILOT_SIZE:PILOT_SIZE + EVALUATION_SIZE
        ],
    }

    assert not (
        set(subsets["pilot"])
        & set(subsets["evaluation"])
    )

    manifest = {
        "dataset": "GSM8K",
        "split": "test",
        "source_sha256": digest,
        "seed": SEED,
        "selection_method": "sha256(seed:index)",
        "subsets": {},
    }

    destination.mkdir()
    for name, indices in subsets.items():
        tasks = []
        answers = []

        for i in indices:
            task_id = f"gsm8k-{i:04d}"
            row = rows[i]

            tasks.append({
                "task_id": task_id,
                "question": row["question"],
            })

            answers.append({
                "task_id": task_id,
                "answer": row["answer"],
                "expected_answer": str(
                    extract_ground_truth(row["answer"])
                ),
            })

        task_file = destination / f"{name}_tasks.jsonl"
        answer_file = destination / f"{name}_answers.jsonl"

        write_jsonl(task_file, tasks)
        write_jsonl(answer_file, answers)

        manifest["subsets"][name] = {
            "count": len(tasks),
            "indices": indices,
            "tasks_sha256": sha256(
                task_file.read_bytes()
            ),
            "answers_sha256": sha256(
                answer_file.read_bytes()
            ),
        }

        print(f"{name}: {len(tasks)} tasks")

    (destination / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Dataset checksum verified")
    print("Subsets are disjoint")
    print("Ground truth stored separately")


def main():
    parser = argparse.ArgumentParser(description="Prepare the pinned GSM8K task subsets")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="A new directory for prepared files")
    args = parser.parse_args()
    prepare(args.source, args.destination)


if __name__ == "__main__":
    main()
