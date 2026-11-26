"""TriviaQA scoring by comparing boxed answers against multiple references."""

from __future__ import annotations

from ...data import Result
from ..base import Task
from ..common import ChatEvaluator
from ..io import DATA_ROOT
from ..utils import boxed_answer, normalize, token_f1


class TriviaQAEvaluator(ChatEvaluator):
    default_source = DATA_ROOT / "experiences/rwku/evaluations/triviaqa.jsonl"
    primary_metric = "exact_match"

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        prediction = boxed_answer(result.output or "") or ""
        result.meta["predicted_answer"] = prediction
        answers = task.reference["answers"]
        if not isinstance(answers, list) or not answers:
            raise ValueError(f"{task.id}: TriviaQA requires at least one reference answer")
        return {
            "exact_match": float(any(normalize(prediction) == normalize(a) for a in answers)),
            "f1": max(token_f1(prediction, a) for a in answers),
            "accuracy": float(any(prediction.lower() == a.lower() for a in answers)),
        }
