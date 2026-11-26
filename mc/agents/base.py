"""Agents manage responses and environment interaction loops."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..backends import Backend
from ..data import Result

if TYPE_CHECKING:
    from transformers import GenerationConfig


class Agent(ABC):
    """Agent-specific constructor options can come from EvaluatorRef.options['agent'].

    Environment agents define and validate options such as max_steps. Calls share
    generation settings and a seed. Implementations record effective options and
    report unrecognized settings.
    """

    @abstractmethod
    def run(
        self,
        backend: Backend,
        task_input: Mapping[str, Any],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None,
        seed: int | None = None,
    ) -> Result:
        """Return a new Result for the task input, with references kept by the evaluator.

        Chat usually makes one request; ALFWorld and Tau2 run interaction loops.
        The agent or its SDK creates, resets, and closes the environment, including
        on failure. The caller owns the supplied backend.
        """
        raise NotImplementedError

    def run_batch(
        self,
        backend: Backend,
        task_inputs: Sequence[Mapping[str, Any]],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> list[Result]:
        """Run sequentially by default; batch implementations preserve result count and order."""
        return [
            self.run(backend, task_input, generation=generation, seed=seed)
            for task_input in task_inputs
        ]
