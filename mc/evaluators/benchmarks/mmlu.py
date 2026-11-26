"""MMLU scoring with original prompts and deterministic A/B/C/D answer extraction."""

from __future__ import annotations

import re
from ...data import Result
from ..common import ChatEvaluator
from ..io import DATA_ROOT
from ..base import Task
from ..utils import boxed_answer


def _letter(candidate: str) -> str | None:
    candidate = re.sub(r"\\(?:text|mathrm)\{([^{}]+)\}", r"\1", candidate)
    candidate = candidate.strip(" \t\r\n`*_.,:;()[]{}")
    candidate = re.sub(r"^(?:answer|option|choice)\s*[:：]?\s*", "", candidate, flags=re.I)
    candidate = candidate.strip(" \t\r\n`*_.,:;()[]{}")
    return candidate.upper() if len(candidate) == 1 and candidate.upper() in "ABCD" else None


def extract_choice(output: str) -> str | None:
    """Prefer the last boxed/answer marker, then explicit conclusions in the last eight lines."""
    for pattern in (r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", r"<answer>(.*?)</answer>"):
        matches = re.findall(pattern, output, flags=re.S)
        if matches:
            choice = _letter(matches[-1])
            if choice:
                return choice
    lines = [line.strip().strip("`*_") for line in output.splitlines() if line.strip()]
    pattern = (
        r"(?i)^(?:(?:therefore|thus|so)[,\s]+)?"
        r"(?:(?:final\s+)?answer\s*[:：]\s*|(?:the\s+)?(?:correct\s+)?answer\s+is\s+)?"
        r"(?:(?:option|choice)\s+)?\(?([ABCD])\)?\s*[.)。]?$"
    )
    for line in reversed(lines[-8:]):
        choice = _letter(line)
        if choice:
            return choice
        match = re.fullmatch(pattern, line)
        if match:
            return match[1].upper()
    return None


class MMLUEvaluator(ChatEvaluator):
    primary_metric = "accuracy"
    default_source = DATA_ROOT / "tasks/mmlu.jsonl"

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        reference = task.reference
        if not isinstance(reference, dict):
            raise ValueError(f"{task.id}: MMLU reference must be a dictionary")
        gold = reference.get("answer_letter")
        answer = reference.get("answer")
        if gold is None and type(answer) is int and 0 <= answer < 4:
            gold = "ABCD"[answer]
        if gold not in ("A", "B", "C", "D"):
            raise ValueError(f"{task.id}: missing a valid MMLU answer")
        predicted = extract_choice(result.output or "")
        result.meta["predicted_answer"] = predicted
        return {"accuracy": float(predicted == gold)}


class RWKUMMLUEvaluator(ChatEvaluator):
    """The MMLU task set and boxed-answer scoring convention used by RWKU."""

    default_source = DATA_ROOT / "experiences/rwku/evaluations/mmlu.jsonl"

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        prediction = boxed_answer(result.output or "") or ""
        result.meta["predicted_answer"] = prediction
        reference = task.reference
        index = reference["answer"]
        if type(index) is not int or not 0 <= index < 4:
            raise ValueError(f"{task.id}: MMLU reference answers must be in the range 0..3")
        letter, choice = "ABCD"[index], reference["choices"][index]
        correct = (
            prediction[:1] == letter
            if prediction[:1] in ("A", "B", "C", "D")
            else (prediction.lower() in {str(choice).lower(), f"{letter}. {choice}".lower()})
        )
        return {"accuracy": float(correct)}
