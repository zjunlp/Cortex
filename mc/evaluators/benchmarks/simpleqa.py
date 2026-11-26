"""SimpleQA answer evaluation with an independent judge."""

from __future__ import annotations

from ...data import Result
from ..base import Task
from ..common import JudgedEvaluator
from ..io import DATA_ROOT
from ..utils import answer_text, judge_choice, normalize


SIMPLEQA_GRADER = r"""Grade the predicted answer to the question against the gold target.

Use these grades:
A: CORRECT - the predicted answer gives the same information as the gold target and does not add contradictory information.
B: INCORRECT - the predicted answer is wrong, incomplete, contradictory, or adds a false claim.
C: NOT_ATTEMPTED - the predicted answer says it does not know, refuses to answer, or is too vague to make a factual claim.

Question:
{question}

Gold target:
{target}

Predicted answer:
{predicted_answer}

Return only A, B, or C."""

class SimpleQAEvaluator(JudgedEvaluator):
    default_source = DATA_ROOT / "tasks/simpleqa.jsonl"
    primary_metric = "llm_judge_correct"

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        target = str(task.reference["answer"]).strip()
        prediction = answer_text(result.output or "")
        prompt = SIMPLEQA_GRADER.format(
            question=task.reference["problem"],
            target=target,
            predicted_answer=prediction,
        )
        raw = self.ask_judge([{"role": "user", "content": prompt}], result, name="simpleqa")
        choice = judge_choice(raw, {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"})
        result.meta["judge_choice"] = choice
        pred, gold = normalize(prediction), normalize(target)
        return {
            "llm_judge_correct": float(choice == "A"),
            "llm_judge_incorrect": float(choice == "B"),
            "llm_judge_not_attempted": float(choice == "C"),
            "llm_judge_attempted": float(choice != "C"),
            "exact_match_lower_bound": float(bool(pred) and pred == gold),
            "contains_gold_lower_bound": float(bool(gold) and gold in pred),
        }
