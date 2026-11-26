"""Validate experience/task formats, references, and model restrictions without running models or environments."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc import load_experiences
from mc.evaluators import Task


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_data(root: Path) -> dict[str, Any]:
    root = root.resolve()
    domain_files = sorted((root / "experiences").rglob("*.jsonl"))
    # Each domain's experiences[.<model>].jsonl contains Experiences; other JSONL files contain tasks.
    experience_files = [path for path in domain_files if path.name.startswith("experiences.")]
    task_files = sorted(
        [path for path in domain_files if path not in experience_files]
        + list((root / "tasks").rglob("*.jsonl"))
    )
    if not task_files or not experience_files:
        raise ValueError("Data requires experience files and associated tasks under experiences/<domain>/")

    datasets: dict[Path, dict[tuple[str, str], Task]] = {}
    task_counts: dict[str, int] = {}
    split_counts: Counter[str] = Counter()
    for path in task_files:
        index = {}
        for row in read_rows(path):
            task = Task(**row)
            if not isinstance(task.id, str) or not task.id:
                raise ValueError(f"Task IDs must be nonempty strings: {path}")
            if task.split not in {"train", "dev", "test"}:
                raise ValueError(f"Unknown task split: {path}/{task.id}: {task.split}")
            if not isinstance(task.input, dict) or not isinstance(task.meta, dict):
                raise TypeError(f"input/meta must be objects: {path}/{task.id}")
            key = (task.split, task.id)
            if key in index:
                raise ValueError(f"Duplicate task ID within a split: {path}/{key}")
            index[key] = task
            split_counts[task.split] += 1
        if not index:
            raise ValueError(f"Task file is empty: {path}")
        datasets[path.resolve()] = index
        task_counts[path.relative_to(root).as_posix()] = len(index)

    seen: set[str] = set()
    model_names: set[str] = set()
    experience_counts: dict[str, int] = {}
    unresolved: list[dict[str, Any]] = []
    role_splits = {"support": "train", "q_dev": "dev", "q_plus": "test", "q_minus": "test"}
    for path in experience_files:
        experiences = load_experiences(path)
        if not experiences:
            raise ValueError(f"Experience file is empty: {path}")
        experience_counts[path.relative_to(root).as_posix()] = len(experiences)
        for exp in experiences:
            if exp.id in seen:
                raise ValueError(f"Duplicate Experience ID: {exp.id}")
            seen.add(exp.id)
            model_names.update(exp.model_names or [])
            for role, split in role_splits.items():
                for ref in getattr(exp, role):
                    if ref.source is None or "://" in ref.source:
                        # Default and remote sources are resolved by their Evaluator, outside this offline check.
                        unresolved.append({"id": exp.id, "role": role, "evaluator": ref.evaluator, "source": ref.source})
                        continue
                    source = Path(ref.source).resolve()
                    if source not in datasets:
                        raise ValueError(f"Reference does not point to a domain or shared evaluation task file: {exp.id}: {source}")
                    available = {task_id for task_split, task_id in datasets[source] if task_split == split}
                    if not available:
                        raise ValueError(f"Task file is missing the required split {split!r}: {exp.id}: {source}")
                    missing = set(ref.ids or []) - available
                    if missing:
                        raise ValueError(f"Referenced task does not exist: {exp.id}/{role}: {sorted(missing)}")
    return {
        "experiences": len(seen),
        "experience_files": experience_counts,
        "tasks": sum(task_counts.values()),
        "task_files": task_counts,
        "splits": dict(split_counts),
        "model_names": sorted(model_names),
        "unresolved_refs": unresolved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    print(json.dumps(validate_data(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
