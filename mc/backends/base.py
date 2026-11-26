"""Backend interface for model requests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from transformers import GenerationConfig

Message = dict[str, Any]


class Backend(ABC):
    """Implement model requests and resource ownership; model_name identifies the base model."""

    model_name: str

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Message],
        *,
        config: GenerationConfig | Mapping[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        seed: int | None = None,
    ) -> Message:
        """Return an assistant message with reasoning and tool calls preserved.

        Backends own tokenization, chat templates, thinking options, and decoding.
        Evaluators extract answers. None selects backend defaults; unsupported
        explicit settings raise errors. Stateful backends define their state scope,
        reset behavior, and concurrency requirements.
        """
        raise NotImplementedError

    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[Message]],
        *,
        config: GenerationConfig | Mapping[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        seed: int | None = None,
    ) -> list[Message]:
        """Generate one response per conversation, preserving input order.

        The default implementation calls generate sequentially. Overrides can use
        concurrent API requests or tensor batches. Settings and tools are shared
        within the batch; the seed applies to this call. Sampling may change with
        batch size. Stateful backends define their own batch semantics.
        """
        return [
            self.generate(messages, config=config, tools=tools, seed=seed)
            for messages in batch_messages
        ]

    def token_logprobs(
        self,
        messages: Sequence[Message],
        *,
        config: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """Optionally return teacher-forced token_logprobs for existing assistant text.

        Backends without this capability raise NotImplementedError.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support reference-answer token probabilities")

    @abstractmethod
    def close(self) -> None:
        """Release owned resources; externally supplied services remain caller-owned."""
        raise NotImplementedError
