"""Evaluator data loading, execution, and scoring, with shared task selection and repetition."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, ClassVar, Mapping, Sequence

from ..backends import Backend
from ..data import Result

if TYPE_CHECKING:
    from transformers import GenerationConfig
    from ..agents import Agent


@dataclass
class Task:
    """Internal task record: split comes from data, input goes to run_one, reference to scoring.

    Evaluators explicitly map any other source split names to train, dev, or test.
    """

    id: str
    split: str
    input: Mapping[str, Any]
    reference: Any = None
    meta: dict[str, Any] = field(default_factory=dict)  # Categories such as subject and question type; not passed to run_one.


@dataclass
class EvalConfig:
    """Shared execution settings for one Evaluator.

    Repeat r uses seed+r; Agents and Backends also record the effective settings.
    batch_size groups independent tasks; each Evaluator decides how to batch them.
    Backends configure API concurrency. An explicit config replaces the defaults.
    """

    generation: GenerationConfig | Mapping[str, Any] | None = None
    repeat: int = 1
    seed: int | None = None
    batch_size: int = 1

    def __post_init__(self) -> None:
        if type(self.repeat) is not int or self.repeat < 1:
            raise ValueError("repeat must be a positive integer")
        if self.seed is not None and type(self.seed) is not int:
            raise TypeError("seed must be an integer or None")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")


class Evaluator(ABC):
    """Sequential execution by default; subclasses choose how to run tasks and use Agents.

    Subclasses define any default data source and raise if a source is required.
    Scoring returns all metrics, including the subclass's primary_metric.
    Support instances expose training data separately from evaluation instances;
    this is an interface contract, not a process sandbox. load and score validate
    the selected split and reject unknown tasks. Subclasses may override rollout
    for batch inference or official runners while retaining Result task fields.
    """

    primary_metric: str = "score"
    default_agent_cls: ClassVar[type[Agent] | None] = None

    def __init__(
        self,
        *,
        splits: Sequence[str],
        agent: Agent | Mapping[str, Any] | None = None,
        default_config: EvalConfig | None = None,
    ) -> None:
        if not splits:
            raise ValueError("An Evaluator requires at least one available split")
        self.splits = frozenset(splits)
        self.agent = (
            self._make_default_agent(dict(agent or {}))
            if agent is None or isinstance(agent, Mapping)
            else agent
        )
        self.default_config = default_config or EvalConfig()

    def _make_default_agent(self, options: Mapping[str, Any]) -> Agent | None:
        """Instantiate the class's default Agent with optional constructor arguments.

        Subclasses may override this to inject task settings such as domain.
        """
        if self.default_agent_cls is None:
            if options:
                raise ValueError("This Evaluator has no default Agent and cannot accept Agent constructor arguments")
            return None
        return self.default_agent_cls(**deepcopy(dict(options)))

    @abstractmethod
    def load(self, split: str) -> list[Task]:
        """Load a split without starting environments; return stable IDs unique within that split."""
        raise NotImplementedError

    def run_one(
        self,
        backend: Backend,
        task_input: Mapping[str, Any],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> Result:
        """Run one task and return a new Result without access to reference or Task.meta.

        Delegate to the optional Agent by default. Subclasses may call the Backend
        directly or combine execution strategies. rollout fills task_id, split, and
        repeat. The borrowed Backend remains open.
        """
        if self.agent is None:
            raise NotImplementedError("Evaluator requires an agent or a run_one() implementation")
        return self.agent.run(backend, task_input, generation=generation, seed=seed)

    def run_batch(
        self,
        backend: Backend,
        task_inputs: Sequence[Mapping[str, Any]],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> list[Result]:
        """Call run_one sequentially, preserving subclass execution logic.

        Evaluators with batch support override this and return one Result per input
        in input order. Environment tasks remain sequential by default; concurrent
        Backend requests do not imply concurrent environment trajectories.
        """
        return [
            self.run_one(backend, task_input, generation=generation, seed=seed)
            for task_input in task_inputs
        ]

    @abstractmethod
    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        """Return all finite numeric metrics, including primary_metric; raise on infrastructure errors."""
        raise NotImplementedError

    def _load_index(self, split: str) -> dict[str, Task]:
        if split not in self.splits:
            raise ValueError(f"This Evaluator cannot access split={split!r}")
        index = {}
        for task in self.load(split):
            if task.split != split:
                raise ValueError(f"{task.id}: returned a task outside split {split!r}")
            if task.id in index:
                raise ValueError(f"Duplicate task ID: {task.id}")
            index[task.id] = task
        return index

    def load_tasks(
        self,
        *,
        split: str = "test",
        ids: Sequence[str] | None = None,
    ) -> list[Task]:
        """Select tasks by split and ID; raise for missing splits without falling back to another."""
        if ids is not None and (
            isinstance(ids, (str, bytes))
            or not isinstance(ids, Sequence)
            or any(not isinstance(task_id, str) or not task_id for task_id in ids)
        ):
            raise TypeError("ids must be a sequence of task IDs; wrap a single ID in a list or tuple")
        index = self._load_index(split)
        if ids is None:
            return list(index.values())
        if len(set(ids)) != len(ids):
            raise ValueError("Task selection contains duplicate IDs")
        missing = [task_id for task_id in ids if task_id not in index]
        if missing:
            raise KeyError(f"Unknown tasks: {missing}")
        return [index[task_id] for task_id in ids]

    def rollout(
        self,
        backend: Backend,
        *,
        split: str = "test",
        ids: Sequence[str] | None = None,
        config: EvalConfig | None = None,
    ) -> list[Result]:
        """Run tasks without scoring; use split="train" when collecting training trajectories."""
        cfg = config or self.default_config
        results = []
        tasks = self.load_tasks(split=split, ids=ids)
        for start in range(0, len(tasks), cfg.batch_size):
            batch = tasks[start : start + cfg.batch_size]
            by_task: list[list[Result]] = [[] for _ in batch]
            for repeat in range(cfg.repeat):
                seed = None if cfg.seed is None else cfg.seed + repeat
                inputs = [deepcopy(task.input) for task in batch]
                if len(batch) == 1:
                    outputs = [
                        self.run_one(backend, inputs[0], generation=cfg.generation, seed=seed)
                    ]
                else:
                    outputs = self.run_batch(backend, inputs, generation=cfg.generation, seed=seed)
                if len(outputs) != len(batch):
                    raise ValueError("The number of Evaluator batch results does not match the input count")
                for task, result, task_results in zip(batch, outputs, by_task):
                    result.task_id, result.split, result.repeat = task.id, task.split, repeat
                    result.metrics = None
                    result.meta.update(seed=seed, batch_size=len(batch))
                    task_results.append(result)
            # Keep task-then-repeat order, matching execution one task at a time.
            results.extend(result for task_results in by_task for result in task_results)
        return results

    def score(self, results: Sequence[Result]) -> list[Result]:
        """Score existing or loaded records without running tasks again."""
        self.prepare_scoring()
        indexes: dict[str, dict[str, Task]] = {}
        for result in results:
            if result.task_id is None or result.split is None:
                raise ValueError("Scoring requires task_id and split")
            split = result.split
            if split not in indexes:
                indexes[split] = self._load_index(split)
            task = indexes[split][result.task_id]
            metrics = self.score_one(task, result)
            if self.primary_metric not in metrics:
                raise ValueError(f"Scores are missing primary metric {self.primary_metric!r}")
            values = {key: float(value) for key, value in metrics.items()}
            if any(not math.isfinite(value) for value in values.values()):
                raise ValueError(f"{task.id}: scores must be finite numbers, without NaN or Infinity")
            result.metrics = values
        return list(results)

    def evaluate(
        self,
        backend: Backend,
        *,
        split: str = "test",
        ids: Sequence[str] | None = None,
        config: EvalConfig | None = None,
    ) -> list[Result]:
        """Run one rollout and score its results without generating again."""
        self.prepare_scoring()
        return self.score(self.rollout(backend, split=split, ids=ids, config=config))

    def prepare_scoring(self) -> None:
        """Optionally check judge dependencies before generation; standalone rollout does not require them."""
