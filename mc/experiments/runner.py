"""Experiment runner interface; scheduling and persistence are not yet implemented."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from ..methods import Method
from .experiment import Experiment


def run(
    experiment: Experiment, *, method_factory: Callable[[int], Method],
    seeds: Sequence[int], out_dir: str | Path,
) -> dict[str, Any]:
    """Create Methods with method_factory(seed) according to the Experiment schedule.

    Iterate experiment.batches(): create a Method per batch in single mode and
    reuse one Method in batch/sequential modes. Methods receive id, context,
    support, and all meta fields. After each sequential update, evaluate all
    experiences seen so far. Save configurations, progress, method state, actual
    task/repeat lists, and per-task results. Aggregate configurations separately
    and validate all settings before continuing a run. Missing results indicate
    an incomplete run. Supply comparison conditions explicitly; a new Method
    is not necessarily an unmodified base model.
    """
    raise NotImplementedError("Experiment scheduling and result persistence are not implemented")
