"""Methods consume ConsolidationInput and own their update algorithm and saved state."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

from ..backends import Backend
from ..data import ConsolidationInput


class Method(ABC):
    """Each method defines its configuration, training framework, and adapter merge policy."""

    name: str
    model_name: str  # Base model name, not an adapter directory.

    @abstractmethod
    def consolidate(self, inputs: Sequence[ConsolidationInput]) -> None:
        """Update method state from a nonempty batch of inputs.

        Create inputs with Experience.to_consolidation_input(model_name=self.model_name).
        Methods decide whether to generate data, use support, call Agents, train,
        or merge weights. Repeated calls on one instance perform continual updates;
        independent experiments use fresh instances. Updates release old inference
        resources and invalidate previous backends.
        """
        raise NotImplementedError

    @abstractmethod
    def backend(self) -> Backend:
        """Return the current inference backend without training or duplicating models.

        The Method owns this object; callers borrow it for evaluation or inference.
        """
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Save configuration, base model revision, and state for inference and further updates.

        Service connections are not serialized. Methods with inference-time updates,
        such as TTT, synchronize that state before saving. Runners save experiment
        progress separately.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> Method:
        """Restore a method for inference or further updates, rebuilding or injecting runtime dependencies."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release owned training and inference resources without closing borrowed services."""
        raise NotImplementedError
