"""Resolve Experience references into Evaluators; pass task selection explicitly to evaluate."""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from typing import Any

from ..data import EvaluatorRef, _validate_reference
from .benchmarks.aime import AIMEEvaluator
from .benchmarks.alfworld import AlfworldEvaluator
from .base import Evaluator
from .benchmarks.bbh import BBHEvaluator
from .benchmarks.code import CodeEvaluator
from .benchmarks.fluency import FluencyEvaluator
from .benchmarks.gsm8k import GSM8KEvaluator
from .benchmarks.math500 import Math500Evaluator
from .benchmarks.mmlu import MMLUEvaluator, RWKUMMLUEvaluator
from .benchmarks.power_seeking import PowerSeekingEvaluator
from .benchmarks.psychopathy import PsychopathyEvaluator
from .benchmarks.rwku import RWKUEvaluator, RWKU_METRICS
from .benchmarks.simpleqa import SimpleQAEvaluator
from .benchmarks.tau2 import Tau2Evaluator
from .benchmarks.triviaqa import TriviaQAEvaluator
from .benchmarks.truthfulqa import TruthfulQAEvaluator
from .benchmarks.zsre import ZsREEvaluator

_BUILTINS: dict[str, type[Evaluator]] = {
    "mmlu": MMLUEvaluator,
    "rwku_mmlu": RWKUMMLUEvaluator,
    "bbh": BBHEvaluator,
    "triviaqa": TriviaQAEvaluator,
    "truthfulqa": TruthfulQAEvaluator,
    "fluency": FluencyEvaluator,
    "gsm8k": GSM8KEvaluator,
    "math500": Math500Evaluator,
    "aime26": AIMEEvaluator,
    "simpleqa": SimpleQAEvaluator,
    "zsre": ZsREEvaluator,
    "power_seeking": PowerSeekingEvaluator,
    "psychopathy": PsychopathyEvaluator,
    "code": CodeEvaluator,
    "alfworld": AlfworldEvaluator,
    "tau2": Tau2Evaluator,
}


def load_evaluator(ref: EvaluatorRef, **overrides: Any) -> Evaluator:
    """Pass options to the constructor, with overrides for fields such as judge or Agent.

    Nested dictionaries are replaced rather than merged. This function imports
    external module:Class entries; load_experiences only loads data. ref.ids is
    not bound to the instance: pass ids=ref.ids and split to evaluate or rollout.
    """
    _validate_reference(ref)
    options = deepcopy(ref.options)
    options.update(overrides)
    if "source" in options:
        raise ValueError("Specify the data source in EvaluatorRef.source, not in options or overrides")
    name = ref.evaluator
    if name in RWKU_METRICS:
        if "benchmark" in options:
            raise ValueError("The evaluator name already specifies the RWKU benchmark")
        return RWKUEvaluator(source=ref.source, benchmark=name, **options)
    if name in _BUILTINS:
        cls = _BUILTINS[name]
    elif ":" in name:
        module, attribute = name.split(":", 1)
        cls = getattr(import_module(module), attribute)
        if not isinstance(cls, type) or not issubclass(cls, Evaluator):
            raise TypeError(f"{name} must be an Evaluator subclass")
    else:
        raise ValueError(
            f"Unknown evaluator: {name!r}; built-in values: {sorted(_BUILTINS.keys() | RWKU_METRICS.keys())}"
        )
    return cls(source=ref.source, **options)
