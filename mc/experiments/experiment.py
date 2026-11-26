"""Experiment groups experiences, update steps, and evaluation settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..data import Experience, _validate_experiences


@dataclass
class Experiment:
    """Use single for independent experiences, batch for one update, or sequential for continual updates.

    For sequential, steps groups experiences explicitly and step_size groups them
    uniformly; omitting both uses one experience per step. steps is a nested list
    of Experience IDs, scheduling each experience exactly once. Each inner list
    is one consolidate input, not a training minibatch. q_plus, q_minus, and q_dev
    come from Experience. eval_options maps to evaluate arguments. Model and
    method configurations are supplied and recorded separately at runtime.
    """

    id: str
    experiences: list[Experience]
    version: str = "1"
    mode: Literal["single", "batch", "sequential"] = "single"
    step_size: int | None = None
    steps: list[list[str]] | None = None
    eval_options: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate mutable Experiment settings immediately before execution."""
        if not self.id or not self.version:
            raise ValueError("Experiment.id and version must not be empty")
        if not self.experiences:
            raise ValueError("Experiment requires at least one Experience")
        _validate_experiences(self.experiences)
        if self.mode not in {"single", "batch", "sequential"}:
            raise ValueError(f"Unknown experiment mode: {self.mode}")
        if self.mode != "sequential" and (self.step_size is not None or self.steps is not None):
            raise ValueError("steps and step_size apply only to sequential mode")
        if self.step_size is not None:
            if type(self.step_size) is not int or self.step_size < 1:
                raise ValueError("step_size must be a positive integer")
            if self.steps is not None:
                raise ValueError("Specify either steps or step_size, not both")
        if self.steps is not None:
            if not isinstance(self.steps, list) or not self.steps:
                raise ValueError("steps must be a nonempty nested list")
            for step in self.steps:
                if not isinstance(step, list) or not step:
                    raise ValueError("Each step must be a nonempty list")
                if any(not isinstance(exp_id, str) or not exp_id for exp_id in step):
                    raise ValueError("Each item in steps must be a nonempty Experience ID")
            planned = [exp_id for step in self.steps for exp_id in step]
            if len(set(planned)) != len(planned):
                raise ValueError("Each Experience can appear only once in steps")
            available = {exp.id for exp in self.experiences}
            unknown = set(planned) - available
            if unknown:
                raise ValueError(f"steps references unknown Experiences: {sorted(unknown)}")
            missing = available - set(planned)
            if missing:
                raise ValueError(f"steps omits Experiences: {sorted(missing)}")

    def batches(self) -> list[list[Experience]]:
        """Validate and expand update batches; the runner manages Methods, updates, and evaluation."""
        self.validate()
        if self.mode == "single":
            return [[exp] for exp in self.experiences]
        if self.mode == "batch":
            return [list(self.experiences)]
        if self.steps is not None:
            index = {exp.id: exp for exp in self.experiences}
            return [[index[exp_id] for exp_id in step] for step in self.steps]
        size = self.step_size or 1
        return [self.experiences[start:start + size]
                for start in range(0, len(self.experiences), size)]
