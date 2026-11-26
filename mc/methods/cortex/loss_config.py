"""Cortex CE/KL/MSE losses; adapter and optimizer settings use PEFT and Transformers respectively."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal


@dataclass
class LossConfig:
    """CE supervises responses; KL/MSE independently select output o or aligned input/output oi.

    KL normalizes the teacher distribution over top-k tokens and the student
    distribution over the full vocabulary. teacher_top_k=0 saves the full
    vocabulary. hidden_layers uses zero-based indices into hidden_states[1:],
    excluding embeddings and including the final normalized hidden state.
    """

    ce_weight: float = 0.0
    kl_weight: float = 1.0
    mse_weight: float = 0.0
    temperature: float = 2.0
    kl_scope: Literal["o", "oi"] = "oi"
    mse_scope: Literal["o", "oi"] = "oi"
    teacher_top_k: int = 1024
    hidden_layers: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        weights = (self.ce_weight, self.kl_weight, self.mse_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights) or not any(weights):
            raise ValueError("Loss weights must be finite and nonnegative, with at least one positive weight")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if self.kl_scope not in {"o", "oi"} or self.mse_scope not in {"o", "oi"}:
            raise ValueError("kl_scope and mse_scope must be o or oi")
        if type(self.teacher_top_k) is not int or self.teacher_top_k < 0:
            raise ValueError("teacher_top_k must be a nonnegative integer")
        if self.hidden_layers is not None:
            self.hidden_layers = tuple(self.hidden_layers)
            if (
                not self.hidden_layers
                or any(type(i) is not int or i < 0 for i in self.hidden_layers)
                or len(set(self.hidden_layers)) != len(self.hidden_layers)
            ):
                raise ValueError("hidden_layers must be a nonempty list of unique nonnegative layer indices")
