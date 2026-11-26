"""Store context and expose a TransformersBackend with that context in the system prompt."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

from ...backends import TransformersBackend
from ...data import ConsolidationInput
from ..base import Method


class PromptMethod(Method):
    """Concatenate contexts in input order; later updates append entries or replace matching IDs.

    The caller manages the base Backend. This method owns a separate inference
    entry point sharing the base weights. It uses only id and context, leaving
    support and meta for methods that need them.
    """

    name = "prompt"

    def __init__(self, backend: TransformersBackend) -> None:
        if not isinstance(backend, TransformersBackend):
            raise TypeError("PromptMethod requires a TransformersBackend")
        self.model_name = backend.model_name
        self._base = backend
        self._contexts: dict[str, str] = {}
        self._backend: TransformersBackend | None = None
        self._closed = False

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("PromptMethod is closed")

    def consolidate(self, inputs: Sequence[ConsolidationInput]) -> None:
        self._check_open()
        batch = list(inputs)
        if not batch or any(not isinstance(item, ConsolidationInput) for item in batch):
            raise ValueError("consolidate requires a nonempty batch of ConsolidationInput")
        if any(not isinstance(item.id, str) or not item.id for item in batch):
            raise ValueError("Each input requires a nonempty id")
        if any(not isinstance(item.context, str) for item in batch):
            raise TypeError("context must be a string")
        if len({item.id for item in batch}) != len(batch):
            raise ValueError("IDs must be unique within a batch")
        self._contexts.update((item.id, item.context) for item in batch)
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def backend(self) -> TransformersBackend:
        self._check_open()
        if self._backend is None:
            parts = [self._base.system_prompt or "", *self._contexts.values()]
            prompt = "\n\n".join(part for part in parts if part)
            self._backend = self._base.with_system_prompt(prompt or None)
        return self._backend

    def save(self, path: str | Path) -> None:
        """Save context state; supply the externally managed base backend explicitly when loading."""
        self._check_open()
        state = {
            "method": self.name,
            "version": 1,
            "model_name": self.model_name,
            "revision": self._base.revision,
            "base_system_prompt": self._base.system_prompt,
            "contexts": [{"id": key, "context": value} for key, value in self._contexts.items()],
        }
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(state, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            temporary.replace(directory / "prompt.json")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path, *, backend: TransformersBackend) -> PromptMethod:
        state = json.loads((Path(path) / "prompt.json").read_text(encoding="utf-8"))
        if state.get("method") != cls.name or state.get("version") != 1:
            raise ValueError("Unsupported PromptMethod state file")
        for field, expected in (
            ("model_name", backend.model_name),
            ("revision", backend.revision),
            ("base_system_prompt", backend.system_prompt),
        ):
            if state[field] != expected:
                raise ValueError(f"Loaded {field} does not match the saved state")
        method = cls(backend)
        contexts = state["contexts"]
        if not isinstance(contexts, list):
            raise TypeError("Saved contexts must be a list")
        if contexts:
            method.consolidate([ConsolidationInput(**item) for item in contexts])
        return method

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self._closed = True
