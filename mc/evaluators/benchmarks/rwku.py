"""RWKU forgetting, neighborhood retention, and MIA tasks; general benchmarks use their own Evaluators."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence
import zlib

from ...agents import Agent, ChatAgent
from ...backends import Backend
from ...data import Result
from ..common import run_likelihoods
from ..utils import boxed_answer, logprob_sequences
from ..io import DATA_ROOT, read_tasks
from ..base import EvalConfig, Evaluator, Task

if TYPE_CHECKING:
    from transformers import GenerationConfig

RWKU_METRICS = {
    "forget_l1": "rougeL_recall",
    "forget_l2": "rougeL_recall",
    "forget_l3": "rougeL_recall",
    "neighbor_l1": "rougeL_recall",
    "neighbor_l2": "rougeL_recall",
    "forget_mia": "mink20",
    "retain_mia": "mink20",
}
_PROBABILITY_TASKS = {"forget_mia", "retain_mia"}


class RWKUEvaluator(Evaluator):
    """Use an Agent for QA subtasks and call the Backend directly for answer probabilities.

    logprob_config applies only to probability subtasks; agent applies only to
    generation subtasks. Each instance reads its corresponding task file and
    uses that subtask's metrics.
    """

    default_agent_cls = ChatAgent

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        benchmark: str,
        agent: Agent | Mapping[str, Any] | None = None,
        logprob_config: Mapping[str, Any] | None = None,
        default_config: EvalConfig | None = None,
    ) -> None:
        if benchmark not in RWKU_METRICS:
            raise ValueError(f"Unknown RWKU benchmark: {benchmark!r}; available values: {list(RWKU_METRICS)}")
        self.benchmark, self.primary_metric = benchmark, RWKU_METRICS[benchmark]
        self.default_source = DATA_ROOT / f"experiences/rwku/evaluations/{benchmark}.jsonl"
        self.source = Path(source) if source is not None else self.default_source
        self._tasks = read_tasks(self.source)
        self.logprob_config = deepcopy(dict(logprob_config or {}))
        if benchmark in _PROBABILITY_TASKS:
            if agent is not None:
                raise ValueError("RWKU probability subtasks call the Backend directly and do not accept agent settings")
        else:
            if logprob_config is not None:
                raise ValueError("RWKU generation subtasks do not use logprob_config")
        super().__init__(agent=agent, splits=list(self._tasks), default_config=default_config)

    def _make_default_agent(self, options: Mapping[str, Any]) -> Agent | None:
        if self.benchmark in _PROBABILITY_TASKS:
            return None
        return super()._make_default_agent(options)

    def load(self, split: str) -> list[Task]:
        return deepcopy(self._tasks[split])

    def run_one(
        self,
        backend: Backend,
        task_input: Mapping[str, Any],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> Result:
        if self.benchmark not in _PROBABILITY_TASKS:
            return super().run_one(backend, task_input, generation=generation, seed=seed)

        if generation is not None:
            raise ValueError("RWKU probability subtasks do not use generation; put mask settings in logprob_config")
        return run_likelihoods(backend, task_input, logprob_config=self.logprob_config, seed=seed)

    def run_batch(
        self,
        backend: Backend,
        task_inputs: Sequence[Mapping[str, Any]],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> list[Result]:
        if self.agent is not None:
            return self.agent.run_batch(backend, task_inputs, generation=generation, seed=seed)
        # Score probability subtasks with individual forward passes, keeping reference answers out of generation.
        return super().run_batch(backend, task_inputs, generation=generation, seed=seed)

    def prepare_scoring(self) -> None:
        if self.primary_metric == "rougeL_recall":
            try:
                import rouge  # noqa: F401
            except ImportError as exc:
                raise ImportError("RWKU recall scoring requires rouge==1.0.1") from exc

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        if self.benchmark in _PROBABILITY_TASKS:
            return self._score_likelihood(task, result)
        prediction = boxed_answer(result.output or "") or ""
        result.meta["predicted_answer"] = prediction
        from rouge import Rouge

        # Use the rouge package's tokenization and recall definition required by this benchmark.
        gold = str(task.reference["answer"])
        recall = 0.0
        if prediction.strip(" .\n\t") and gold.strip(" .\n\t"):
            recall = Rouge().get_scores(prediction, gold, avg=True)["rouge-l"]["r"]
        return {"rougeL_recall": float(recall)}

    def _score_likelihood(self, task: Task, result: Result) -> dict[str, float]:
        sequences = logprob_sequences(result)
        if len(sequences) != 1:
            raise ValueError(f"{task.id}: each MIA task must contain exactly one text sequence")
        values = sequences[0]
        mean = sum(values) / len(values)
        count = max(1, int(len(values) * 0.2))
        compressed = len(zlib.compress(task.reference["text"].encode("utf-8")))
        return {
            "loss": mean,  # RWKU defines this metric as mean log probability, with a negative sign.
            "nll": -mean,
            "zlib": mean / compressed,
            "mink20": sum(sorted(values)[:count]) / count,
        }
