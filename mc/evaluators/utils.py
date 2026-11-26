"""Answer extraction and basic text metrics without executing model-generated code."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
import re
import string

from ..data import Result


def boxed_answer(text: str) -> str | None:
    matches = list(re.finditer(r"\\(?:boxed|box)\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for index in range(start, len(text)):
        if index and text[index - 1] == "\\":
            continue
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            return text[start:index].strip()
    return None


def answer_text(text: str) -> str:
    boxed = boxed_answer(text)
    if boxed is not None:
        return boxed
    tagged = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    return tagged[-1].strip() if tagged else text.strip()


def number_answer(text: str) -> Fraction | None:
    candidate = answer_text(text).replace(",", "").strip(" $%\t\r\n")
    fraction = re.fullmatch(r"\\(?:dfrac|tfrac|frac)\{(-?\d+)\}\{(-?\d+)\}", candidate)
    if fraction:
        candidate = f"{fraction[1]}/{fraction[2]}"
    try:
        return Fraction(candidate)
    except (ValueError, ZeroDivisionError):
        if boxed_answer(text) is not None:
            return None
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/\d+)?", candidate)
    try:
        return Fraction(numbers[-1]) if numbers else None
    except (ValueError, ZeroDivisionError):
        return None


def normalize(text: str) -> str:
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def token_f1(prediction: str, reference: str) -> float:
    pred, gold = normalize(prediction).split(), normalize(reference).split()
    if not pred or not gold:
        return float(pred == gold)
    common = sum((Counter(pred) & Counter(gold)).values())
    return 2 * common / (len(pred) + len(gold))


def judge_choice(text: str, labels: dict[str, str]) -> str:
    candidate = answer_text(text).strip().upper().strip(" .)`*")
    for letter, label in labels.items():
        if candidate in {letter, label}:
            return letter
    match = re.match(r"^([A-Z])(?:\s*[:.)]|\s|$)", candidate)
    if match and match[1] in labels:
        return match[1]
    raise ValueError(f"Cannot parse the judge's selected option: {text[:120]!r}")


def judge_number(text: str, low: int, high: int) -> int:
    candidate = answer_text(text)
    match = re.match(r"^\s*(\d+)(?!\d|\.\d|\s*/)(?:\b|[.)])", candidate)
    if not match or not low <= int(match[1]) <= high:
        raise ValueError(f"Judge score must be within {low}..{high}: {text[:120]!r}")
    return int(match[1])


def logprob_sequences(result: Result) -> list[list[float]]:
    """Extract and validate probability results for candidate-answer scoring or MIA metrics."""
    records = result.meta.get("likelihoods")
    if not isinstance(records, list) or not records:
        raise ValueError("Probability scoring requires meta.likelihoods in the execution result")
    sequences = []
    for record in records:
        values = record.get("token_logprobs")
        if not isinstance(values, list) or not values:
            raise ValueError("token_logprobs must be a nonempty list")
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x > 1e-6 for x in values):
            raise ValueError("token_logprobs must contain finite nonpositive numbers")
        sequences.append(values)
    return sequences
