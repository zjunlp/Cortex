"""ALFWorld task selection and scoring using the environment's won field."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from ...agents import Agent
from ...data import Result
from ...agents.alfworld import AlfworldAgent
from ..io import DATA_ROOT, read_tasks
from ..base import EvalConfig, Evaluator, Task


class AlfworldEvaluator(Evaluator):
    primary_metric = "success"
    default_agent_cls = AlfworldAgent

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        agent: Agent | Mapping[str, Any] | None = None,
        native_split: str | None = None,
        default_config: EvalConfig | None = None,
    ) -> None:
        if native_split not in (None, "train", "valid_seen", "valid_unseen"):
            raise ValueError("Unknown ALFWorld native_split")
        self.source = (
            Path(source) if source is not None else DATA_ROOT / "experiences/alfworld/target.jsonl"
        )
        self._tasks = read_tasks(self.source)
        for tasks in self._tasks.values():
            for task in tasks:
                native = task.input.get("native", {})
                if not isinstance(native, dict):
                    raise ValueError(f"{task.id}: input.native must be a dictionary")
                gamefile = native.get("gamefile")
                if not isinstance(gamefile, str) or not gamefile:
                    raise ValueError(f"{task.id}: missing input.native.gamefile")
                if native_split is not None and native_split not in Path(gamefile).parts:
                    raise ValueError(f"{task.id}: gamefile is outside native_split={native_split}")
        self.native_split = native_split
        super().__init__(agent=agent, splits=list(self._tasks), default_config=default_config)

    def load(self, split: str) -> list[Task]:
        return deepcopy(self._tasks[split])

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        if type(result.meta.get("success")) is not bool:
            raise ValueError(f"{task.id}: environment success is missing and cannot be scored as a failure")
        if result.meta.get("gamefile") != task.input["native"]["gamefile"]:
            raise ValueError(f"{task.id}: trajectory comes from a different gamefile")
        return {"success": float(result.meta["success"]), "score": float(result.meta["score"])}
