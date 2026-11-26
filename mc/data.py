"""Experience, method inputs, task references, and results, without model or environment instances."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass
class Result:
    """Execution result shared by Agents and Evaluators.

    Execution fills the output, Evaluator.rollout adds task information, and score
    adds metrics. meta holds environment success/reward, seed, usage, and other
    execution details. Reports serialize results as ordinary dictionaries.
    """

    messages: list[dict[str, Any]] = field(default_factory=list)
    output: str | None = None
    task_id: str | None = None
    split: str | None = None
    repeat: int = 0
    metrics: dict[str, float] | None = None  # None means unscored, not a score of zero.
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluatorRef:
    """Reference tasks through an evaluator, source, and options.

    evaluator is a built-in alias or an entry point such as
    "simpleqa" or "my_project.eval:MyEvaluator". source is a local path or URI;
    relative paths are resolved when loading the experience file. If omitted, the
    Evaluator uses its configured default source, or raises if none is available.
    Task data defines splits; callers explicitly select train, dev, or test.
    ids=None selects all tasks in the split; ids=[] selects none. IDs are matched
    only within that split. Evaluators return all metrics; references select tasks.
    options supplies Evaluator settings and can usually be omitted. For Evaluators
    that use an Agent, options["agent"] supplies settings such as max_steps.
    """

    evaluator: str
    source: str | None = None
    ids: list[str] | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConsolidationInput:
    """Method input without q_dev, q_plus, q_minus, or the original Experience.

    Methods receive all meta fields and choose which to use, validating required
    information themselves. Methods read support through its Evaluator with
    split="train".
    """

    id: str
    context: str
    support: list[EvaluatorRef] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Experience:
    """Context to consolidate, with references to support, target, and retention tasks.

    support may contain training questions, answers, trajectories, or environment
    tasks; each method decides how to use it. q_plus, q_minus, and q_dev belong
    to evaluation. Methods receive all meta fields. support defaults to train,
    q_dev to dev, and q_plus/q_minus to test. model_names restricts compatible
    base models; None is unrestricted and an empty list is invalid.
    Experiences can share retention tasks by referencing the same q_minus data.
    One JSONL file can contain multiple Experiences; Experiment or the caller
    decides how to batch them.
    """

    id: str
    context: str
    model_names: list[str] | None = None
    support: list[EvaluatorRef] = field(default_factory=list)
    q_plus: list[EvaluatorRef] = field(default_factory=list)
    q_minus: list[EvaluatorRef] = field(default_factory=list)
    q_dev: list[EvaluatorRef] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_consolidation_input(self, *, model_name: str) -> ConsolidationInput:
        """Validate the experience and model, then create an independent method input.

        Deep-copy support and meta so nested edits do not affect the Experience.
        model_name is the method's base model name, used to check compatibility.
        """
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("model_name must be a nonempty base model name")
        _validate_experiences([self], model_name)
        return ConsolidationInput(
            id=self.id, context=self.context,
            support=deepcopy(self.support), meta=deepcopy(self.meta),
        )


def _validate_reference(ref: EvaluatorRef) -> None:
    """Validate the reference; each Evaluator resolves paths, splits, and scoring rules."""
    if not isinstance(ref, EvaluatorRef):
        raise TypeError("Task references must be EvaluatorRef instances")
    if not isinstance(ref.evaluator, str) or not ref.evaluator:
        raise ValueError("evaluator must be a nonempty string")
    if ref.source is not None and (not isinstance(ref.source, str) or not ref.source):
        raise ValueError("source must be a nonempty path or URI string, or None")
    if ref.ids is not None:
        if not isinstance(ref.ids, list) or any(not isinstance(item, str) or not item for item in ref.ids):
            raise TypeError("ids must be a list of strings or None; wrap a single ID in a list")
        if len(set(ref.ids)) != len(ref.ids):
            raise ValueError("ids must not contain duplicate task IDs")
    if not isinstance(ref.options, dict):
        raise TypeError("options must be a dictionary")


def _validate_experiences(
    experiences: Sequence[Experience], model_name: str | None = None,
) -> None:
    """Validate experience fields; Evaluators validate task availability and metrics."""
    if any(not isinstance(exp, Experience) for exp in experiences):
        raise TypeError("Data must consist of Experience objects")
    ids = [exp.id for exp in experiences]
    if any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("Experience.id must be a nonempty string")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate Experience.id; merging data must not overwrite an existing entry")
    for exp in experiences:
        if not isinstance(exp.context, str):
            raise TypeError(f"{exp.id}: context must be a string")
        if not isinstance(exp.meta, dict):
            raise TypeError(f"{exp.id}: meta must be a dictionary")
        for role in ("support", "q_plus", "q_minus", "q_dev"):
            refs = getattr(exp, role)
            if not isinstance(refs, list):
                raise TypeError(f"{exp.id}.{role} must be a list of EvaluatorRef instances")
            for ref in refs:
                _validate_reference(ref)
        if exp.model_names is not None:
            if (
                not isinstance(exp.model_names, list) or not exp.model_names
                or any(not isinstance(name, str) or not name for name in exp.model_names)
            ):
                raise ValueError(f"{exp.id}: model_names must be a nonempty list of nonempty strings")
            if model_name is not None and model_name not in exp.model_names:
                raise ValueError(f"{exp.id} is not compatible with model {model_name}")


def load_experiences(path: str | Path) -> list[Experience]:
    """Load one or more experiences from JSON/JSONL without importing external Evaluators."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        # JSON strings may contain U+0085/U+2028; only newlines delimit JSONL records.
        records = [json.loads(line) for line in text.split("\n") if line.strip()]
    else:
        value = json.loads(text)
        records = value if isinstance(value, list) else [value]

    experiences = []
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Each Experience must be a JSON object")
        fields = dict(record)
        for key in ("support", "q_plus", "q_minus", "q_dev"):
            values = fields.get(key, [])
            if not isinstance(values, list) or any(not isinstance(ref, dict) for ref in values):
                raise TypeError(f"{key} must be a list of JSON objects")
            fields[key] = [EvaluatorRef(**ref) for ref in values]
        experiences.append(Experience(**fields))
    _validate_experiences(experiences)
    for exp in experiences:
        for role in ("support", "q_plus", "q_minus", "q_dev"):
            for ref in getattr(exp, role):
                if ref.source is not None and "://" not in ref.source:
                    ref.source = str((path.parent / ref.source).resolve())
    return experiences
