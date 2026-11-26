"""Model requests through OpenAI-compatible Chat Completions, including local servers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Any, Mapping, Sequence
from urllib.parse import urlsplit

from .base import Backend, Message

if TYPE_CHECKING:
    from transformers import GenerationConfig


_PARAMETERS = {
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "frequency_penalty",
    "presence_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "response_format",
    "reasoning_effort",
    "verbosity",
    "tool_choice",
    "parallel_tool_calls",
    "extra_body",
}
_RESERVED = {"messages", "model", "tools", "seed", "stream", "n"}


def _parameters(config: GenerationConfig | Mapping[str, Any] | None) -> dict[str, Any]:
    """Map common HF settings; put server extensions in extra_body and reject unsupported options."""
    if config is None:
        return {}
    if isinstance(config, Mapping):
        values = deepcopy(dict(config))
    else:
        from transformers import GenerationConfig

        if not isinstance(config, GenerationConfig):
            raise TypeError("generation must be a mapping or transformers.GenerationConfig")
        values = config.to_diff_dict()
        values.pop("transformers_version", None)
        values.pop("_from_model_config", None)
        values["do_sample"] = config.do_sample
    if "max_new_tokens" in values:
        if "max_tokens" in values or "max_completion_tokens" in values:
            raise ValueError("Specify only one generation length parameter")
        values["max_tokens"] = values.pop("max_new_tokens")
    if "max_tokens" in values and "max_completion_tokens" in values:
        raise ValueError("max_tokens and max_completion_tokens are mutually exclusive")
    if "stop_strings" in values:
        if "stop" in values:
            raise ValueError("stop and stop_strings are mutually exclusive")
        values["stop"] = values.pop("stop_strings")
    if "do_sample" in values:
        sample = values.pop("do_sample")
        if type(sample) is not bool:
            raise TypeError("do_sample must be bool")
        if not sample:
            if values.get("temperature", 0) != 0:
                raise ValueError("do_sample=False requires temperature to be zero or omitted")
            values["temperature"] = 0
        elif values.get("temperature") == 0:
            raise ValueError("do_sample=True conflicts with temperature=0")
    unknown = set(values) - _PARAMETERS
    if unknown:
        raise ValueError(f"OpenAIBackend does not support these generation parameters: {sorted(unknown)}")
    extra = values.get("extra_body", {})
    if not isinstance(extra, dict):
        raise TypeError("extra_body must be a mapping")
    conflicts = set(extra) & (_RESERVED | _PARAMETERS | {"api_key"})
    if conflicts:
        raise ValueError(f"extra_body cannot override request fields: {sorted(conflicts)}")
    return values


class OpenAIBackend(Backend):
    """model_name identifies the base model; served_model selects its deployment alias.

    The backend owns the HTTP client, while the model service has its own
    lifecycle. Response _generation fields record request settings, usage, and
    finish_reason. The server handles templates and tool parsing; subsequent
    requests contain conversation fields only.
    """

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        served_model: str | None = None,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        max_concurrency: int = 8,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a nonempty string")
        if served_model is not None and not served_model.strip():
            raise ValueError("served_model must not be an empty string")
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        self.model_name = model_name
        self.served_model = served_model or model_name
        self.max_concurrency = max_concurrency
        self.generation = _parameters(generation)
        self._closed = False
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("OpenAIBackend requires the openai package") from exc
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
        endpoint = urlsplit(str(self._client.base_url))
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            self._client.close()
            raise ValueError("base_url must contain only the service address; pass credentials through api_key")

    def generate(
        self,
        messages: Sequence[Message],
        *,
        config: GenerationConfig | Mapping[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        seed: int | None = None,
    ) -> Message:
        if self._closed:
            raise RuntimeError("Backend is closed")
        if not messages:
            raise ValueError("messages must not be empty")
        if seed is not None and type(seed) is not int:
            raise TypeError("seed must be an integer or None")
        parameters = deepcopy(self.generation) if config is None else _parameters(config)
        history = [
            {key: deepcopy(value) for key, value in message.items() if key not in {"_generation", "_harmony"}}
            for message in messages
        ]
        request = dict(model=self.served_model, messages=history, **parameters)
        if tools is not None:
            request["tools"] = deepcopy(list(tools))
        if seed is not None:
            request["seed"] = seed
        completion = self._client.chat.completions.create(**request)
        if len(completion.choices) != 1:
            raise RuntimeError("The server must return exactly one completion")
        choice = completion.choices[0]
        message = choice.message.model_dump(exclude_none=True)
        message.pop("annotations", None)  # Response metadata is not part of the next chat request.
        if message.get("role") != "assistant":
            raise RuntimeError("The server did not return an assistant message")
        content = message.get("content")
        # Split leading think tags from compatible servers while preserving the response body.
        if isinstance(content, str) and content.lstrip().startswith("<think>"):
            reasoning, separator, final = content.lstrip()[7:].partition("</think>")
            message.setdefault("reasoning_content", reasoning)
            message["content"] = final.lstrip() if separator else ""
        message["_generation"] = {
            "model": completion.model,
            "id": completion.id,
            "finish_reason": choice.finish_reason,
            "parameters": parameters,
            "seed": seed,
            "usage": completion.usage.model_dump() if completion.usage else None,
        }
        return message

    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[Message]],
        *,
        config: GenerationConfig | Mapping[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        seed: int | None = None,
    ) -> list[Message]:
        """Bound concurrency per batch, propagate request failures, and preserve input order."""
        if not batch_messages:
            return []
        request = partial(self.generate, config=config, tools=tools, seed=seed)
        with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(batch_messages))) as pool:
            return list(pool.map(request, batch_messages))

    def close(self) -> None:
        if not self._closed:
            self._client.close()
            self._closed = True
