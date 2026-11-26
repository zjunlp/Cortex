"""Load the shared Task JSONL format without importing model or environment SDKs."""

from __future__ import annotations

import json
from pathlib import Path

from .base import Task

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def read_tasks(source: str | Path) -> dict[str, list[Task]]:
    by_split: dict[str, list[Task]] = {}
    seen: set[tuple[str, str]] = set()
    with Path(source).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                task = Task(**record)
                if not isinstance(task.id, str) or not task.id:
                    raise ValueError("id must be a nonempty string")
                if task.split not in {"train", "dev", "test"}:
                    raise ValueError("split must be train, dev, or test")
                if not isinstance(task.input, dict) or not isinstance(task.meta, dict):
                    raise TypeError("input and meta must be dictionaries")
                key = (task.split, task.id)
                if key in seen:
                    raise ValueError(f"Duplicate ID within a split: {task.id}")
                seen.add(key)
                by_split.setdefault(task.split, []).append(task)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source}:{lineno}: {exc}") from exc
    if not by_split:
        raise ValueError(f"Task file is empty: {source}")
    return by_split
