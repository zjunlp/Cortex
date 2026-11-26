"""Tau2 text tasks using the official LLMAgent, user simulator, and Orchestrator."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

from ..backends import Backend, Message
from ..data import Result
from .base import Agent

if TYPE_CHECKING:
    from transformers import GenerationConfig


_BASE_PROMPT = """You are a customer service agent that helps the user according to the policy
provided below.

In each turn you can either:
- Send a message to the user.
- Make one or more tool calls.

You cannot send a user-facing message and tool calls in the same tau2 turn.
When you decide to call tools, prefer returning tool calls only.

<policy>
{domain_policy}
</policy>"""


def _assistant_message(response: Message) -> Any:
    """Convert OpenAI messages to SDK messages; format errors count as agent failures."""
    from tau2.agent.base_agent import AgentError
    from tau2.data_model.message import AssistantMessage, ToolCall

    if response.get("role") != "assistant":
        raise AgentError("Backend did not return an assistant message")
    metadata = response.get("_generation", {})
    finish = metadata.get("finish_reason")
    if finish not in (None, "stop", "tool_calls", "eos", "end_turn"):
        raise AgentError(f"Incomplete assistant turn: {finish}")
    content = response.get("content")
    if content is not None and not isinstance(content, str):
        raise AgentError("Expected text content")
    reasoning = response.get("reasoning_content")
    if reasoning is not None and not isinstance(reasoning, str):
        raise AgentError("Expected text reasoning_content")
    calls = []
    seen = set()
    try:
        for call in response.get("tool_calls") or []:
            if call.get("type") != "function" or not call.get("id") or call["id"] in seen:
                raise ValueError("Tool calls require distinct IDs and type=function")
            seen.add(call["id"])
            function = call["function"]
            arguments = function["arguments"]
            arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
            calls.append(
                ToolCall(
                    id=call["id"],
                    name=function["name"],
                    arguments=arguments,
                    requestor="assistant",
                )
            )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise AgentError(f"Invalid tool call: {exc}") from exc
    if calls and content and content.strip():
        raise AgentError("Tau2 does not allow user-facing text and tool calls in the same turn")
    if not calls and not (content and content.strip()):
        raise AgentError("Assistant produced neither text nor tool calls")
    return AssistantMessage(
        role="assistant",
        content=None if calls else content,
        tool_calls=calls or None,
        usage=metadata.get("usage"),
        raw_data=deepcopy(response),
    )


class Tau2Agent(Agent):
    """Configure the user simulator with user_llm independently of the tested backend.

    sp_type='official' uses the SDK prompt; 'base' uses the experience's base
    prompt. Both include domain policy unless include_policy=False.
    Set TAU2_DATA_DIR before importing the SDK. This agent runs text tasks.
    """

    def __init__(
        self,
        *,
        domain: str,
        user_llm: str,
        user_llm_args: Mapping[str, Any] | None = None,
        max_steps: int = 200,
        max_errors: int = 10,
        sp_type: Literal["official", "base"] = "official",
        include_policy: bool = True,
        env_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("Tau2 requires domain")
        if not isinstance(user_llm, str) or not user_llm.strip():
            raise ValueError("Tau2 requires an explicit user_llm for the user simulator")
        for name, value in (("max_steps", max_steps), ("max_errors", max_errors)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if sp_type not in ("official", "base") or type(include_policy) is not bool:
            raise ValueError("sp_type must be official/base and include_policy must be bool")
        self.domain, self.user_llm = domain, user_llm
        self.user_llm_args = deepcopy(
            dict({"temperature": 0} if user_llm_args is None else user_llm_args)
        )
        self.max_steps, self.max_errors = max_steps, max_errors
        self.sp_type, self.include_policy = sp_type, include_policy
        self.env_kwargs = deepcopy(dict(env_kwargs or {}))

    def _build_agent(
        self,
        backend: Backend,
        tools: Sequence[Any],
        policy: str,
        generation: GenerationConfig | Mapping[str, Any] | None,
    ) -> Any:
        # SDK 1.0 has no model callback; override this hook and retain SDK state updates.
        from tau2.agent.llm_agent import LLMAgent
        from tau2.data_model.message import MultiToolMessage, UserMessage
        from tau2.utils.llm_utils import to_litellm_messages, validate_message_history

        sp_type = self.sp_type

        class BackendAgent(LLMAgent):
            @property
            def system_prompt(self) -> str:
                if sp_type == "base":
                    return _BASE_PROMPT.format(domain_policy=self.domain_policy)
                return super().system_prompt

            def _generate_next_message(self, message: Any, state: Any) -> Any:
                if isinstance(message, UserMessage) and message.is_audio:
                    raise ValueError("Tau2Agent supports text tasks only")
                if isinstance(message, MultiToolMessage):
                    state.messages.extend(message.tool_messages)
                else:
                    state.messages.append(message)
                history = state.system_messages + state.messages
                validate_message_history(history)
                messages = to_litellm_messages(history)
                # The SDK converts content/tool_calls; model history also retains reasoning.
                # Raw Harmony segments preserve multiple analysis spans and tool argument formatting.
                # The environment and user simulator receive only public SDK content/tool_calls.
                for original, converted in zip(history, messages, strict=True):
                    if converted["role"] == "assistant":
                        raw = original.raw_data or {}
                        for key in ("reasoning_content", "_harmony"):
                            if key in raw:
                                converted[key] = deepcopy(raw[key])
                response = backend.generate(
                    deepcopy(messages),
                    config=generation,
                    tools=[deepcopy(tool.openai_schema) for tool in self.tools],
                    seed=self.llm_args.get("seed"),
                )
                self.visible_messages = messages + [deepcopy(response)]
                return _assistant_message(response)

        agent = BackendAgent(
            tools=list(tools),
            domain_policy=policy if self.include_policy else "",
            llm=backend.model_name,
            llm_args={},
        )
        agent.visible_messages = []
        return agent

    def run(
        self,
        backend: Backend,
        task_input: Mapping[str, Any],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> Result:
        native = task_input.get("native")
        if not isinstance(native, Mapping):
            raise ValueError("Tau2 requires an SDK task in input.native")
        try:
            from tau2.data_model.tasks import Task as SDKTask
            from tau2.orchestrator.orchestrator import Orchestrator
            from tau2.runner.build import build_environment, build_user
        except ImportError as exc:
            raise ImportError("Tau2Agent requires the official tau2 SDK 1.0 (Python 3.12/3.13)") from exc

        task = SDKTask.model_validate(deepcopy(dict(native)))
        environment = build_environment(self.domain, env_kwargs=deepcopy(self.env_kwargs))
        try:
            agent = self._build_agent(
                backend, environment.get_tools(), environment.get_policy(), generation
            )
            # Pass the full task to the SDK; keep references and private user state out of model prompts.
            user = build_user(
                "user_simulator",
                environment,
                task,
                llm=self.user_llm,
                llm_args=deepcopy(self.user_llm_args),
            )
            orchestrator = Orchestrator(
                domain=self.domain,
                agent=agent,
                user=user,
                environment=environment,
                task=task,
                max_steps=self.max_steps,
                max_errors=self.max_errors,
                seed=seed,
            )
            simulation = orchestrator.run()
            simulation.policy = environment.get_policy()
            record = simulation.model_dump(mode="json")
            if record["termination_reason"] in {
                "user_error",
                "infrastructure_error",
                "unexpected_error",
            }:
                raise RuntimeError(
                    f"Tau2 execution failed; this is not a zero model score: {record['termination_reason']}"
                )
            output = next(
                (
                    m["content"]
                    for m in reversed(agent.visible_messages)
                    if m.get("role") == "assistant" and isinstance(m.get("content"), str)
                ),
                "",
            )
            return Result(
                messages=agent.visible_messages,
                output=output,
                meta={
                    "domain": self.domain,
                    "native_task_id": task.id,
                    "seed": seed,
                    "simulation": record,
                    "env_kwargs": deepcopy(self.env_kwargs),
                    "user_llm": self.user_llm,
                    "sp_type": self.sp_type,
                    "include_policy": self.include_policy,
                    "max_steps": self.max_steps,
                    "max_errors": self.max_errors,
                    "system_prompt": agent.system_prompt,
                },
            )
        finally:
            close = getattr(environment, "close", None)
            if close is not None:
                close()
