"""File I/O and PEFT configuration helpers; Cortex workflow belongs to the method."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from peft import CortexConfig, LoraConfig
    from transformers import PreTrainedModel


def prepare_adapter_config(
    model: PreTrainedModel, config: CortexConfig | LoraConfig | None
) -> CortexConfig | LoraConfig:
    """Prepare adapter configuration; load full Gemma3 models but target only their text branch."""
    import peft

    cortex_type = getattr(peft, "CortexConfig", None)
    if config is None:
        if cortex_type is None:
            raise ImportError("Structural requires PEFT with CortexConfig; use LoraConfig for Synaptic")
        config = cortex_type(k=64, init_weights="random", task_type="CAUSAL_LM")
    config = deepcopy(config)
    if isinstance(config, peft.LoraConfig):
        # Base teachers and stacked updates require unchanged base weights.
        if config.bias != "none":
            raise ValueError("Synaptic requires bias='none'; base biases remain frozen")
        if config.init_lora_weights not in (True, False, "gaussian"):
            raise ValueError("Synaptic supports init_lora_weights=True/False/'gaussian', without initializations that rewrite base weights")
        if any(getattr(config, key, None) for key in (
            "trainable_token_indices", "layer_replication", "kasa_config",
        )):
            raise ValueError("Synaptic trains only LoRA parameters, preserving base embeddings, layer structure, and weights")
    elif cortex_type is not None and isinstance(config, cortex_type):
        if not hasattr(config, "expert_branches"):
            raise ImportError("Use the simplified PEFT Cortex interface with expert_branches")
    else:
        raise TypeError("adapter_config must be peft.CortexConfig or peft.LoraConfig")
    if config.modules_to_save:
        raise ValueError("CortexMethod trains adapters only; modules_to_save is unsupported")
    config.inference_mode = False
    if model.config.model_type != "gemma3":
        return config

    from peft.tuners.tuners_utils import check_target_module_exists
    from peft.utils.constants import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING
    from torch import nn

    # Gemma3 vision and text layers may share names; resolve targets to full text-layer paths.
    parameters = getattr(config, "target_parameters", None)
    if config.target_modules is None and not parameters:
        config.target_modules = (
            set(TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING["gemma3_text"])
            if isinstance(config, peft.LoraConfig) else {"mlp"}
        )
    if config.target_modules == "all-linear" and isinstance(config, peft.LoraConfig):
        config.target_modules = {
            name for name, module in model.named_modules()
            if "language_model" in name.split(".") and isinstance(module, nn.Linear)
            and module is not model.get_output_embeddings()
        }
    else:
        config.target_modules = {
            name for name, _ in model.named_modules()
            if "language_model" in name.split(".") and check_target_module_exists(config, name)
        }
    if parameters:
        config.target_parameters = [
            name for name, _ in model.named_parameters()
            if "language_model" in name.split(".")
            and any(name == target or name.endswith(f".{target}") for target in parameters)
        ]
        if not config.target_parameters:
            raise ValueError("Gemma3 target_parameters did not match any text parameters")
    if not config.target_modules and not getattr(config, "target_parameters", None):
        raise ValueError("Gemma3 adapter configuration did not match any text layers")
    return config


def write_json(path: Path, value: Any) -> None:
    """Publish metadata last; incomplete preparation does not produce a complete data.json."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_signature(inputs: Any) -> str:
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()
