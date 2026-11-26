"""GSM8K numeric answer extraction and scoring."""

from __future__ import annotations

from ...data import Result
from ..base import Task
from ..common import ChatEvaluator
from ..io import DATA_ROOT
from ..utils import number_answer


class GSM8KEvaluator(ChatEvaluator):
    default_source = DATA_ROOT / "tasks/gsm8k.jsonl"

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        reference = str(task.reference["answer"]).rsplit("####", 1)[-1].strip()
        gold = number_answer(reference)
        if gold is None:
            raise ValueError(f"{task.id}: cannot parse the numeric reference answer")
        predicted = number_answer(result.output or "")
        result.meta["predicted_answer"] = str(predicted) if predicted is not None else None
        return {"accuracy": float(predicted == gold)}
