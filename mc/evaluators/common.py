"""Shared QA execution, judge requests, and reference-answer probability extraction."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..agents import Agent, ChatAgent
from ..data import Result
from ..backends import Backend, Message
from .io import read_tasks
from .base import EvalConfig, Evaluator, Task

if TYPE_CHECKING:
    from transformers import GenerationConfig


class ChatEvaluator(Evaluator):
    """Load Task JSONL and delegate to ChatAgent; subclasses define default sources and scoring."""

    default_source: Path
    primary_metric = "accuracy"
    default_agent_cls = ChatAgent

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        agent: Agent | Mapping[str, Any] | None = None,
        default_config: EvalConfig | None = None,
    ) -> None:
        self.source = Path(source) if source is not None else self.default_source
        self._tasks = read_tasks(self.source)
        super().__init__(agent=agent, splits=list(self._tasks), default_config=default_config)

    def load(self, split: str) -> list[Task]:
        return deepcopy(self._tasks[split])

    def run_batch(
        self,
        backend: Backend,
        task_inputs: Sequence[Mapping[str, Any]],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> list[Result]:
        if self.agent is None:
            raise RuntimeError("ChatEvaluator requires an Agent")
        return self.agent.run_batch(backend, task_inputs, generation=generation, seed=seed)


class JudgedEvaluator(ChatEvaluator):
    def __init__(
        self,
        source: str | Path | None = None,
        *,
        judge: Backend | None = None,
        judge_generation: Mapping[str, Any] | None = None,
        judge_seed: int | None = 0,
        agent: Agent | Mapping[str, Any] | None = None,
        default_config: EvalConfig | None = None,
    ) -> None:
        self.judge = judge
        self.judge_generation = deepcopy(
            dict(
                {"temperature": 0, "max_new_tokens": 512}
                if judge_generation is None
                else judge_generation
            )
        )
        self.judge_seed = judge_seed
        super().__init__(source, agent=agent, default_config=default_config)

    def prepare_scoring(self) -> None:
        if self.judge is None:
            raise ValueError(
                f"{type(self).__name__} scoring requires a judge Backend; use rollout() to collect responses alone"
            )

    def ask_judge(self, messages: list[Message], result: Result, *, name: str) -> str:
        self.prepare_scoring()
        response = self.judge.generate(
            deepcopy(messages),
            config=self.judge_generation,
            seed=self.judge_seed,
        )
        result.meta.setdefault("judgements", []).append(
            {
                "name": name,
                "messages": messages,
                "response": deepcopy(response),
                "generation": deepcopy(self.judge_generation),
                "seed": self.judge_seed,
            }
        )
        finish = response.get("_generation", {}).get("finish_reason")
        if finish not in (None, "stop", "eos", "end_turn"):
            raise ValueError(f"Judge did not finish normally: {finish}")
        content = response.get("content")
        if (
            response.get("role") != "assistant"
            or response.get("tool_calls")
            or not isinstance(content, str)
            or not content.strip()
        ):
            raise ValueError("Judge must return nonempty text")
        return content.strip()


def run_likelihoods(
    backend: Backend,
    task_input: Mapping[str, Any],
    *,
    logprob_config: Mapping[str, Any],
    seed: int | None = None,
) -> Result:
    """Read token probabilities for one or more reference answers without scoring labels."""
    if task_input.get("operation") != "token_logprobs":
        raise ValueError("Probability tasks require input.operation=token_logprobs")
    if ("conversations" in task_input) == ("messages" in task_input):
        raise ValueError("Probability tasks require either messages or conversations, but not both")
    conversations = deepcopy(task_input.get("conversations", [task_input.get("messages")]))
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("conversations must be a nonempty list of conversations")
    likelihoods = []
    for messages in conversations:
        if not isinstance(messages, list) or not messages:
            raise ValueError("Each candidate answer requires a complete, nonempty messages list")
        likelihoods.append(dict(backend.token_logprobs(messages, config=logprob_config)))
    return Result(
        messages=conversations[0] if len(conversations) == 1 else [],
        meta={
            "conversations": conversations,
            "likelihoods": likelihoods,
            "logprob_config": deepcopy(dict(logprob_config)),
            "seed": seed,
        },
    )
