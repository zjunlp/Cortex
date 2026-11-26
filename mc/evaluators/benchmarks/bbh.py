"""BBH boxed-answer scoring with each subtask's text and numeric matching rules."""

from __future__ import annotations

import re
from typing import Any, Mapping

from ...data import Result
from ..base import Task
from ..common import ChatEvaluator
from ..io import DATA_ROOT
from ..utils import boxed_answer


def _correct(prediction: str, reference: Mapping[str, Any]) -> bool:
    prediction = re.sub(r"\\text\{([^{}]+)\}", r"\1", prediction).strip()
    prediction = prediction.strip("{}()").replace("(", "").replace(")", "").strip()
    gold = str(reference["answer"]).strip().strip("()")
    if prediction.lower() == gold.lower():
        return True
    if len(gold) == 1 and gold.isalpha() and len(prediction) > 1:
        return prediction[0].lower() == gold.lower()
    if gold.lower() in {"yes", "no"} and prediction.lower().startswith(gold.lower()):
        return True
    if reference["task"] in {"multistep_arithmetic_two", "object_counting"}:
        try:
            return float(prediction) == float(gold)
        except ValueError:
            pass
    return False


class BBHEvaluator(ChatEvaluator):
    default_source = DATA_ROOT / "experiences/rwku/evaluations/bbh.jsonl"

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        prediction = boxed_answer(result.output or "") or ""
        result.meta["predicted_answer"] = prediction
        return {"accuracy": float(_correct(prediction, task.reference))}
