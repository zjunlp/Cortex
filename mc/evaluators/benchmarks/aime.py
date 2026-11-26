"""AIME scoring for integer answers in the range 0..999."""

from __future__ import annotations

from ...data import Result
from ..base import Task
from ..common import ChatEvaluator
from ..io import DATA_ROOT
from ..utils import number_answer


class AIMEEvaluator(ChatEvaluator):
    default_source = DATA_ROOT / "tasks/aime26.jsonl"

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        gold = number_answer(str(task.reference["answer"]))
        if gold is None or gold.denominator != 1 or not 0 <= gold <= 999:
            raise ValueError(f"{task.id}: AIME reference answers must be integers in the range 0..999")
        predicted = number_answer(result.output or "")
        valid = predicted is not None and predicted.denominator == 1 and 0 <= predicted <= 999
        result.meta["predicted_answer"] = int(predicted) if valid else None
        return {"accuracy": float(valid and predicted == gold)}
