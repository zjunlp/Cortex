"""Single-turn chat through a backend, preserving the supplied messages."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..backends import Backend, Message
from ..data import Result
from .base import Agent

if TYPE_CHECKING:
    from transformers import GenerationConfig


class ChatAgent(Agent):
    def __init__(self, *, system_prompt: str | None = None) -> None:
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        self.system_prompt = system_prompt

    def _messages(self, task_input: Mapping[str, Any]) -> list[Message]:
        messages = deepcopy(task_input.get("messages"))
        if not isinstance(messages, list) or not messages:
            raise ValueError("ChatAgent requires a nonempty input.messages list")
        if any(not isinstance(m, dict) or "role" not in m for m in messages):
            raise ValueError("Each input.messages entry must have a role")
        if self.system_prompt is not None:
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        return messages

    def _result(self, messages: list[Message], response: Message, seed: int | None) -> Result:
        if response.get("role") != "assistant" or response.get("tool_calls"):
            raise ValueError("ChatAgent accepts assistant text; tool calls require an environment agent")
        output = response.get("content") or ""
        if not isinstance(output, str):
            raise TypeError("ChatAgent requires string content")
        return Result(messages=messages + [response], output=output, meta={"seed": seed})

    def run(
        self,
        backend: Backend,
        task_input: Mapping[str, Any],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> Result:
        messages = self._messages(task_input)
        response = backend.generate(deepcopy(messages), config=generation, seed=seed)
        return self._result(messages, response, seed)

    def run_batch(
        self,
        backend: Backend,
        task_inputs: Sequence[Mapping[str, Any]],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> list[Result]:
        conversations = [self._messages(task_input) for task_input in task_inputs]
        if not conversations:
            return []
        responses = backend.generate_batch(deepcopy(conversations), config=generation, seed=seed)
        if len(responses) != len(conversations):
            raise ValueError("Backend batch response count does not match the input count")
        return [
            self._result(messages, response, seed)
            for messages, response in zip(conversations, responses)
        ]
