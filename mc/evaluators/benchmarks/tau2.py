"""Tau2 task selection and official scoring, including scoring saved SDK trajectories without rerunning Agents."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import Any, Iterator, Mapping

from ...agents import Agent
from ...data import Result
from ...agents.tau2 import Tau2Agent
from ..io import DATA_ROOT, read_tasks
from ..base import EvalConfig, Evaluator, Task

_JUDGE_LOCK = RLock()


@contextmanager
def _judge_configuration(model: str | None, arguments: Mapping[str, Any]) -> Iterator[str]:
    """Temporarily set the SDK judge's module constants under a lock, then restore them."""
    import tau2.evaluator.evaluator_nl_assertions as module

    with _JUDGE_LOCK:
        previous_model = module.DEFAULT_LLM_NL_ASSERTIONS
        previous_arguments = module.DEFAULT_LLM_NL_ASSERTIONS_ARGS
        try:
            if model is not None:
                module.DEFAULT_LLM_NL_ASSERTIONS = model
                module.DEFAULT_LLM_NL_ASSERTIONS_ARGS = deepcopy(dict(arguments))
            yield module.DEFAULT_LLM_NL_ASSERTIONS
        finally:
            module.DEFAULT_LLM_NL_ASSERTIONS = previous_model
            module.DEFAULT_LLM_NL_ASSERTIONS_ARGS = previous_arguments


class Tau2Evaluator(Evaluator):
    primary_metric = "reward"
    default_agent_cls = Tau2Agent

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        domain: str,
        agent: Agent | Mapping[str, Any] | None = None,
        judge_llm: str | None = None,
        judge_llm_args: Mapping[str, Any] | None = None,
        default_config: EvalConfig | None = None,
    ) -> None:
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must be a nonempty string")
        if judge_llm is not None and (not isinstance(judge_llm, str) or not judge_llm.strip()):
            raise ValueError("judge_llm must be a nonempty string or None")
        if judge_llm is None and judge_llm_args is not None:
            raise ValueError("judge_llm_args requires judge_llm")
        self.judge_llm = judge_llm
        self.judge_llm_args = deepcopy(
            dict({"temperature": 0} if judge_llm_args is None else judge_llm_args)
        )
        if source is None and domain not in ("airline", "retail", "telecom"):
            raise ValueError("This domain has no built-in task set; specify source")
        self.domain = domain
        self.source = (
            Path(source) if source is not None else DATA_ROOT / f"experiences/tau2/{domain}.jsonl"
        )
        self._tasks = read_tasks(self.source)
        for tasks in self._tasks.values():
            for task in tasks:
                native = task.input.get("native", {})
                if not isinstance(native, dict) or not isinstance(native.get("id"), str):
                    raise ValueError(f"{task.id}: missing input.native.id")
                if task.meta.get("domain", domain) != domain:
                    raise ValueError(f"{task.id}: task domain does not match the Evaluator")
        super().__init__(agent=agent, splits=list(self._tasks), default_config=default_config)
        if isinstance(self.agent, Tau2Agent) and self.agent.domain != domain:
            raise ValueError("Agent and Evaluator domains do not match")

    def _make_default_agent(self, options: Mapping[str, Any]) -> Agent | None:
        return super()._make_default_agent({"domain": self.domain, **options})

    def load(self, split: str) -> list[Task]:
        return deepcopy(self._tasks[split])

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        from tau2.data_model.simulation import SimulationRun
        from tau2.data_model.tasks import Task as SDKTask
        from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

        if (
            result.meta.get("domain") != self.domain
            or result.meta.get("native_task_id") != task.input["native"]["id"]
        ):
            raise ValueError(f"{task.id}: trajectory domain/native_task_id does not match")
        simulation = SimulationRun.model_validate(result.meta["simulation"])
        if simulation.task_id != task.input["native"]["id"]:
            raise ValueError(f"{task.id}: SDK simulation.task_id does not match")
        if simulation.termination_reason.value in {
            "user_error",
            "infrastructure_error",
            "unexpected_error",
        }:
            raise RuntimeError(f"{task.id}: SDK trajectory contains a runtime error and cannot be scored as a model failure")
        with _judge_configuration(self.judge_llm, self.judge_llm_args) as judge:
            reward_info = evaluate_simulation(
                simulation=simulation,
                task=SDKTask.model_validate(task.input["native"]),
                evaluation_type=EvaluationType.ALL_WITH_NL_ASSERTIONS,
                solo_mode=False,
                domain=self.domain,
                env_kwargs=deepcopy(result.meta["env_kwargs"]),
            )
        result.meta["simulation"]["reward_info"] = reward_info.model_dump(mode="json")
        result.meta.update(
            reward=reward_info.reward, judge_llm=judge, evaluation_type="all_with_nl_assertions"
        )
        metrics = {"reward": float(reward_info.reward)}
        for basis, value in (reward_info.reward_breakdown or {}).items():
            metrics[f"reward_{basis.value.lower()}"] = float(value)
        return metrics
