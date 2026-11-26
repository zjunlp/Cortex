"""Fluency scoring using bigram and trigram entropy after English tokenization."""

from __future__ import annotations

from collections import Counter
import math

from ...data import Result
from ..base import Task
from ..common import ChatEvaluator
from ..io import DATA_ROOT


def _ngram_entropy(text: str) -> float:
    from nltk import word_tokenize

    tokens = word_tokenize(text)
    entropies = []
    for n, weight in ((2, 2 / 3), (3, 4 / 3)):
        counts = Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
        total = sum(counts.values())
        entropies.append(-sum((c / total) * math.log2(c / total) for c in counts.values()) * weight)
    return sum(entropies) / 2


class FluencyEvaluator(ChatEvaluator):
    default_source = DATA_ROOT / "experiences/rwku/evaluations/fluency.jsonl"
    primary_metric = "ngram_entropy"

    def prepare_scoring(self) -> None:
        try:
            from nltk import word_tokenize

            word_tokenize("Check tokenizer resources.")
        except (ImportError, LookupError) as exc:
            raise RuntimeError("Fluency requires nltk and the English punkt/punkt_tab tokenizer resources") from exc

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        return {"ngram_entropy": _ngram_entropy(result.output or "")}
