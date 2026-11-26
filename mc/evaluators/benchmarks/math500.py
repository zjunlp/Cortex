"""MATH500 mathematical equivalence scoring with math-verify."""

from __future__ import annotations

from ...data import Result
from ..base import Task
from ..common import ChatEvaluator
from ..io import DATA_ROOT
from ..utils import answer_text


class Math500Evaluator(ChatEvaluator):
    default_source = DATA_ROOT / "tasks/math500.jsonl"

    def prepare_scoring(self) -> None:
        try:
            import math_verify  # noqa: F401
        except ImportError as exc:
            raise ImportError("MATH500 scoring requires math-verify; string equality is not a fallback") from exc

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        from math_verify import LatexExtractionConfig, parse, verify

        gold = parse(
            r"\boxed{" + str(task.reference["answer"]) + "}",
            extraction_config=[LatexExtractionConfig()],
        )
        if not gold:
            raise ValueError(f"{task.id}: math-verify cannot parse the reference answer")
        candidate = answer_text(result.output or "")
        prediction = (
            parse(r"\boxed{" + candidate + "}", extraction_config=[LatexExtractionConfig()])
            if candidate
            else []
        )
        result.meta["predicted_answer"] = candidate
        return {"accuracy": float(bool(prediction) and verify(gold, prediction))}
