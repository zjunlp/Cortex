"""Public Experience API for method inputs and evaluation references."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal, Mapping, Sequence

from .agents import Agent
from .backends import Backend
from .data import Experience, _validate_experiences
from .methods import Method
from .evaluators import EvalConfig, load_evaluator


def consolidate(
    method: Method, data: Experience | Sequence[Experience],
) -> None:
    """Pass id, context, support, and all meta fields to the method.

    Validate the batch and call Experience.to_consolidation_input(), keeping
    evaluation references with the Experience. Callers may also convert inputs
    themselves and call method.consolidate(inputs) directly.
    """
    batch = [data] if isinstance(data, Experience) else list(data)
    if not batch:
        raise ValueError("consolidate requires at least one Experience")
    model_name = getattr(method, "model_name", None)
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Method.model_name must be a nonempty base model name")
    _validate_experiences(batch)
    inputs = [
        exp.to_consolidation_input(model_name=model_name)
        for exp in batch
    ]
    method.consolidate(inputs)



def _report_value(value: Any) -> Any:
    """Serialize configuration identities; Results record effective execution parameters."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Backend):
        fields = ("model_name", "model_path", "revision", "system_prompt", "generation", "template_kwargs")
        return {
            "class": f"{type(value).__module__}:{type(value).__qualname__}",
            **{name: _report_value(getattr(value, name)) for name in fields if hasattr(value, name)},
        }
    if isinstance(value, Agent):
        return {"class": f"{type(value).__module__}:{type(value).__qualname__}"}
    if isinstance(value, Mapping):
        return {str(key): _report_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_report_value(item) for item in value]
    # Handle GenerationConfig lazily so importing mc does not require transformers.
    if type(value).__module__.startswith("transformers.") and hasattr(value, "to_dict"):
        return _report_value(value.to_dict())
    raise TypeError(f"Cannot serialize report value of type {type(value).__name__}")


def _save_report(report: Mapping[str, Any], destination: Path | None) -> None:
    if destination is None:
        return
    text = json.dumps(_report_value(report), ensure_ascii=False, indent=2, allow_nan=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text + "\n")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def evaluate(
    backend: Backend,
    data: Experience | Sequence[Experience],
    *,
    config: EvalConfig | None = None,
    phase: Literal["test", "dev"] = "test",
    evaluator_options: Mapping[str, Mapping[str, Any]] | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate Experience references and return config, summary, and records.

    The test phase reads Q+/Q-; dev reads Q_dev. Methods supply contextual
    backends when needed. With config=None, each evaluator uses its defaults.
    evaluator_options overrides constructors by name and accepts runtime objects,
    for example {'zsre': {'judge': judge_backend}}.
    Each reference has its own execution and metrics. out_dir saves report.json
    to a new location. Failures preserve available records before propagating.
    """
    batch = [data] if isinstance(data, Experience) else list(data)
    if not batch:
        raise ValueError("evaluate requires at least one Experience")
    if phase not in {"test", "dev"}:
        raise ValueError("phase must be test or dev")
    if config is not None and not isinstance(config, EvalConfig):
        raise TypeError("config must be EvalConfig or None")
    _validate_experiences(batch, backend.model_name)
    overrides = dict(evaluator_options or {})
    roles = ("q_plus", "q_minus") if phase == "test" else ("q_dev",)
    names = {ref.evaluator for exp in batch for role in roles for ref in getattr(exp, role)}
    if overrides.keys() - names:
        raise ValueError(f"evaluator_options contains unused names: {sorted(overrides.keys() - names)}")
    if any(not isinstance(options, Mapping) for options in overrides.values()):
        raise TypeError("Each evaluator_options value must be a constructor argument mapping")
    destination = None if out_dir is None else Path(out_dir) / "report.json"
    if destination is not None and destination.exists():
        raise FileExistsError(f"Report already exists; choose a new out_dir: {destination}")
    report: dict[str, Any] = {
        "status": "running",
        "config": {
            "backend": _report_value(backend),
            "phase": phase,
            "evaluation": None if config is None else _report_value(asdict(config)),
            "evaluator_options": _report_value(overrides),
        },
        "summary": [],
        "records": [],
    }
    jobs = []
    active = None
    try:
        # Validate all tasks and scoring dependencies before starting execution.
        for exp in batch:
            for role in roles:
                refs = getattr(exp, role)
                if not refs:
                    report["summary"].append({
                        "experience_id": exp.id, "role": role, "status": "not_configured",
                        "num_tasks": 0, "num_results": 0, "metrics": {},
                    })
                for index, ref in enumerate(refs):
                    active = {
                        "experience_id": exp.id, "role": role, "reference_index": index,
                        "evaluator": ref.evaluator, "source": ref.source,
                        "options": _report_value(ref.options), "status": "pending",
                        "num_tasks": 0, "num_results": 0, "metrics": {},
                    }
                    report["summary"].append(active)
                    evaluator = load_evaluator(ref, **overrides.get(ref.evaluator, {}))
                    cfg = config or evaluator.default_config
                    tasks = evaluator.load_tasks(split=phase, ids=ref.ids)
                    ids = [task.id for task in tasks]
                    source = getattr(evaluator, "source", ref.source)
                    active.update(
                        source=None if source is None else str(source), ids=ids,
                        num_tasks=len(ids), expected_results=len(ids) * cfg.repeat,
                        evaluation=_report_value(asdict(cfg)), primary_metric=evaluator.primary_metric,
                    )
                    if not tasks:
                        active["status"] = "empty"
                        continue
                    evaluator.prepare_scoring()
                    jobs.append((active, evaluator, cfg, ids))
        for active, evaluator, cfg, ids in jobs:
            active["status"] = "running"
            results = evaluator.rollout(backend, split=phase, ids=ids, config=cfg)
            expected = Counter((task_id, phase, r) for task_id in ids for r in range(cfg.repeat))
            actual = Counter((result.task_id, result.split, result.repeat) for result in results)
            if actual != expected:
                raise ValueError("Results do not match the selected task/split/repeat combinations")
            owner = {key: active[key] for key in (
                "experience_id", "role", "reference_index", "evaluator", "source"
            )}
            rows = [{**owner, **asdict(result)} for result in results]
            report["records"].extend(rows)
            active["num_results"] = len(results)
            try:
                evaluator.score(results)
            finally:
                # Preserve responses, trajectories, and completed scores on failure; unscored metrics stay None.
                for row, result in zip(rows, results):
                    row.update(asdict(result))
            values: dict[str, list[float]] = {}
            for result in results:
                for metric, value in result.metrics.items():
                    values.setdefault(metric, []).append(value)
            active.update(
                status="scored",
                metrics={key: math.fsum(items) / len(items) for key, items in values.items()},
                metric_counts={key: len(items) for key, items in values.items()},
            )
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        if active is not None:
            active.update(status="failed", error=report["error"])
        _save_report(report, destination)
        raise
    _save_report(report, destination)
    return report
