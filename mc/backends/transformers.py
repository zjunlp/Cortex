"""Local Transformers inference and teacher-forced token probabilities."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from inspect import signature
import json
import math
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

from .base import Backend, Message
from .utils import harmony_encoding, parse_harmony, parse_text, render_harmony

if TYPE_CHECKING:
    from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase


# Backend calls share torch RNG and may share a model's train/eval state.
# Lock each complete call, including a tensor batch, to protect state restoration.
# The lock coordinates this module within one process; external training owns its synchronization.
_INFERENCE_LOCK = RLock()


class TransformersBackend(Backend):
    """Load a checkpoint or borrow a method's model and tokenizer.

    model_name identifies the base model; model_path may point to updated weights.
    template_kwargs controls template options, and response_parser extends the
    output protocol. GPT-OSS tool conversations use Harmony to preserve reasoning;
    conversations without tools use the tokenizer template.
    """

    def __init__(
        self,
        model_name: str,
        *,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        system_prompt: str | None = None,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        device: str | None = None,
        device_map: str | Mapping[str, Any] | None = None,
        dtype: str = "auto",
        revision: str | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        tokenizer_kwargs: Mapping[str, Any] | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
        max_input_tokens: int | None = None,
        response_parser: Callable[[str], Message] | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a nonempty string")
        if (model is None) != (tokenizer is None):
            raise ValueError("Supply both model and tokenizer when borrowing loaded objects")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        if device is not None and device_map is not None:
            raise ValueError("device and device_map are mutually exclusive")
        if model is not None and any(
            v is not None for v in (model_path, tokenizer_path, device, device_map)
        ):
            raise ValueError("Borrowed model/tokenizer objects cannot be combined with loading paths or device settings")
        if dtype not in {"auto", "float32", "float16", "bfloat16"}:
            raise ValueError("dtype must be auto/float32/float16/bfloat16")
        if max_input_tokens is not None and (
            type(max_input_tokens) is not int or max_input_tokens < 2
        ):
            raise ValueError("max_input_tokens must be an integer of at least 2")
        self.model_name = model_name
        self.model_path = str(model_path or model_name)
        self.tokenizer_path = str(tokenizer_path or self.model_path)
        self._model, self._tokenizer = model, tokenizer
        self._closed = False
        self.system_prompt = system_prompt
        self.generation = deepcopy(generation)
        self.device, self.device_map, self.dtype = device, device_map, dtype
        self.revision = revision
        self.model_kwargs = dict(model_kwargs or {})
        self.tokenizer_kwargs = dict(tokenizer_kwargs or {})
        self.template_kwargs = deepcopy(dict(template_kwargs or {}))
        self.max_input_tokens, self.response_parser = max_input_tokens, response_parser
        reserved = {
            "tokenize",
            "return_dict",
            "return_tensors",
            "add_generation_prompt",
            "continue_final_message",
            "return_assistant_tokens_mask",
            "tools",
            "messages",
            "truncation",
            "padding",
            "max_length",
            "tokenizer_kwargs",
            "chat_template",
        }
        if reserved & self.template_kwargs.keys():
            raise ValueError(
                f"template_kwargs cannot override encoding controls: {sorted(reserved & self.template_kwargs.keys())}"
            )
        if {"device_map", "torch_dtype", "dtype", "revision"} & self.model_kwargs.keys():
            raise ValueError("Use the explicit dtype/device_map/revision arguments for model loading")
        if "revision" in self.tokenizer_kwargs:
            raise ValueError("Use the explicit revision argument for tokenizer loading")

    def with_system_prompt(self, system_prompt: str | None) -> TransformersBackend:
        """Create an inference backend sharing loaded weights and tokenizer with a new prompt.

        Load the model lazily on first use. Closing the new backend releases its
        own references to the shared objects.
        """
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        with _INFERENCE_LOCK:
            self._load()
            backend = TransformersBackend(
                self.model_name,
                model=self._model,
                tokenizer=self._tokenizer,
                system_prompt=system_prompt,
                generation=self.generation,
                template_kwargs=self.template_kwargs,
                max_input_tokens=self.max_input_tokens,
                response_parser=self.response_parser,
                revision=self.revision,
            )
            # Record model provenance for reports while reusing the loaded objects.
            backend.model_path = self.model_path
            backend.tokenizer_path = self.tokenizer_path
            return backend

    def _load(self) -> None:
        if self._closed:
            raise RuntimeError("Backend is closed")
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path,
            revision=self.revision,
            **self.tokenizer_kwargs,
        )
        dtype = self.dtype if self.dtype == "auto" else getattr(torch, self.dtype)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            revision=self.revision,
            torch_dtype=dtype,
            device_map=self.device_map,
            **self.model_kwargs,
        )
        if self.device_map is None:
            model.to(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._model, self._tokenizer = model, tokenizer

    @contextmanager
    def _inference(self, seed: int | None = None) -> Iterator[None]:
        import torch

        if seed is not None and type(seed) is not int:
            raise TypeError("seed must be an integer or None")
        with _INFERENCE_LOCK:
            self._load()
            modes = [(module, module.training) for module in self._model.modules()]
            devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            try:
                self._model.eval()
                rng = torch.random.fork_rng(devices=devices) if seed is not None else nullcontext()
                with rng, torch.inference_mode():
                    if seed is not None:
                        torch.manual_seed(seed)
                    yield
            finally:
                # Restore the borrowed model's original mixed train/eval modes.
                for module, training in modes:
                    module.training = training

    def _prepare_messages(self, messages: Sequence[Message]) -> list[Message]:
        """Convert messages to template fields using a copy of the supplied history."""
        if not messages:
            raise ValueError("messages must not be empty")
        gpt_oss = getattr(self._model.config, "model_type", None) == "gpt_oss"
        if gpt_oss:
            if "enable_thinking" in self.template_kwargs:
                raise ValueError("GPT-OSS uses reasoning_effort=low/medium/high instead of enable_thinking")
            if self.template_kwargs.get("reasoning_effort", "medium") not in {"low", "medium", "high"}:
                raise ValueError("GPT-OSS reasoning_effort must be low, medium, or high")
        result = []
        names = {}
        for index, message in enumerate(messages):
            item = {k: deepcopy(v) for k, v in message.items() if k != "_generation"}
            if gpt_oss:
                if index and item.get("role") in {"system", "developer"}:
                    raise ValueError("GPT-OSS accepts initial system/developer instructions; merge instruction messages first")
                if not item.get("tool_calls"):
                    # Templates inspect field presence; omit empty tool-call fields.
                    item.pop("tool_calls", None)
            for call in item.get("tool_calls") or []:
                function = call["function"]
                names[call["id"]] = function["name"]
                if isinstance(function["arguments"], str):
                    function["arguments"] = json.loads(function["arguments"])
            if (
                item.get("role") == "tool"
                and "name" not in item
                and item.get("tool_call_id") in names
            ):
                item["name"] = names[item["tool_call_id"]]
            # The GPT-OSS HF template uses the thinking field.
            if gpt_oss and "reasoning_content" in item:
                item["thinking"] = item.pop("reasoning_content")
            result.append(item)
        if self.system_prompt:
            if result[0].get("role") in {"system", "developer"}:
                content = result[0].get("content")
                if content is None:
                    content = ""
                if not isinstance(content, str):
                    raise TypeError("Original system/developer content must be a string when adding system_prompt")
                # Copy caller history and avoid re-adding a prefix when replaying recorded inputs.
                if content != self.system_prompt and not content.startswith(self.system_prompt + "\n\n"):
                    result[0]["content"] = self.system_prompt + ("\n\n" + content if content else "")
            else:
                result.insert(0, {"role": "system", "content": self.system_prompt})
        return result

    def _encode(self, messages: Sequence[Message], **options: Any) -> dict[str, Any]:
        prepared = self._prepare_messages(messages)
        use_harmony = getattr(self._model.config, "model_type", None) == "gpt_oss" and (
            options.get("tools") is not None
            or any(message.get("tool_calls") or message.get("role") == "tool" for message in prepared)
        )
        if use_harmony:
            encoded = render_harmony(prepared, template_kwargs=self.template_kwargs, **{"tools": None, **options})
        else:
            encoded = self._tokenizer.apply_chat_template(
                prepared,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                **self.template_kwargs,
                **options,
            )
            if options.get("tools"):
                without_tools = self._tokenizer.apply_chat_template(
                    prepared, tokenize=True, return_dict=True, return_tensors="pt",
                    **self.template_kwargs, **{**options, "tools": None},
                )
                if encoded["input_ids"].equal(without_tools["input_ids"]):
                    raise ValueError(
                        "The chat template did not encode tools; use a tool-capable template or a text-action agent"
                    )
        length = encoded["input_ids"].shape[-1]
        if length < 1:
            raise ValueError("The chat template produced an empty input")
        model_config = getattr(self._model.config, "text_config", self._model.config)
        limit = self.max_input_tokens or getattr(model_config, "max_position_embeddings", None)
        if limit is not None and length > limit:
            raise ValueError(f"Input length is {length} tokens and exceeds the limit of {limit}; automatic truncation is disabled")
        return encoded

    def _config(self, value: GenerationConfig | Mapping[str, Any] | None) -> GenerationConfig:
        from transformers import GenerationConfig

        value = self.generation if value is None else value
        if value is None:
            value = {"max_new_tokens": 1024, "do_sample": False}
        if isinstance(value, GenerationConfig):
            config = deepcopy(value)
        elif isinstance(value, Mapping):
            values = deepcopy(dict(value))
            for alias, target in (("max_tokens", "max_new_tokens"), ("stop", "stop_strings")):
                if alias in values:
                    if target in values:
                        raise ValueError(f"{alias} and {target} are mutually exclusive")
                    values[target] = values.pop(alias)
            unknown = values.keys() - GenerationConfig().to_dict().keys()
            if unknown:
                raise ValueError(f"Unknown Transformers generation parameters: {sorted(unknown)}")
            if values.get("temperature") is not None:
                temperature = values["temperature"]
                values.setdefault("do_sample", temperature > 0)
                if temperature == 0:
                    if values["do_sample"]:
                        raise ValueError("temperature=0 conflicts with do_sample=True")
                    values.pop("temperature")
            config = GenerationConfig(**values)
        else:
            raise TypeError("generation must be a GenerationConfig or a dictionary")
        # Recent Transformers versions use None for defaults; each Backend call returns one answer.
        if config.num_return_sequences is None:
            config.num_return_sequences = 1
        if config.num_return_sequences != 1:
            raise ValueError("Each Backend call returns one answer; use EvalConfig.repeat for repeated sampling")
        for name in ("eos_token_id", "pad_token_id", "bos_token_id"):
            if getattr(config, name) is None:
                setattr(config, name, getattr(self._model.generation_config, name, None))
        if getattr(self._model.config, "model_type", None) == "gpt_oss":
            encoding = harmony_encoding()
            eos = config.eos_token_id
            stops = [] if eos is None else (list(eos) if isinstance(eos, (list, tuple)) else [eos])
            message_end = encoding.encode("<|end|>", allowed_special="all")[0]
            if message_end in stops:
                raise ValueError("GPT-OSS <|end|> ends a message, not a turn; using it as EOS truncates generation between analysis and final")
            config.eos_token_id = list(
                dict.fromkeys(stops + encoding.stop_tokens_for_assistant_actions())
            )
        if config.pad_token_id is None:
            eos = config.eos_token_id
            config.pad_token_id = eos[0] if isinstance(eos, list) else eos
        config.validate()
        return config

    def _input_device(self) -> Any:
        embeddings = self._model.get_input_embeddings()
        # Accelerate may offload weights to meta; send inputs to the hook's execution device.
        hook = getattr(embeddings, "_hf_hook", None)
        device = getattr(hook, "execution_device", None)
        if device is None:
            device = embeddings.weight.device
            if device.type == "meta":
                raise RuntimeError("Embedding weights are on meta with no execution device; check the model's offload configuration")
        return device

    def generate(
        self,
        messages: Sequence[Message],
        *,
        config: GenerationConfig | Mapping[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        seed: int | None = None,
    ) -> Message:
        return self.generate_batch([messages], config=config, tools=tools, seed=seed)[0]

    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[Message]],
        *,
        config: GenerationConfig | Mapping[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        seed: int | None = None,
    ) -> list[Message]:
        """Generate multiple conversations in one model.generate call using left padding.

        Parse outputs in input order. seed controls the random stream for the entire
        tensor batch, so changing batch composition may change sampled outputs.
        The borrowed tokenizer's padding_side and pad_token remain unchanged.
        """
        if not batch_messages:
            return []
        from transformers.generation import GenerationMixin

        with self._inference(seed):
            cfg = self._config(config)
            cfg.return_dict_in_generate = True
            rows = [
                self._encode(messages, add_generation_prompt=True, tools=deepcopy(tools))
                for messages in batch_messages
            ]
            prompts = [row["input_ids"][0].tolist() for row in rows]
            width = max(len(prompt) for prompt in prompts)
            device = self._input_device()
            inputs = {}
            for key, first in rows[0].items():
                pad_value = cfg.pad_token_id if key == "input_ids" else 0
                padded = first.new_full((len(rows), width), pad_value)
                for index, row in enumerate(rows):
                    padded[index, -row[key].shape[-1] :] = row[key][0]
                inputs[key] = padded.to(device)
            generation_options = {}
            # HF 4.x can restore model defaults; 5.x removed this flag and preserves explicit settings.
            # _config supplies required special tokens; other settings come from this call.
            if "use_model_defaults" in signature(GenerationMixin.generate).parameters:
                generation_options["use_model_defaults"] = False
            output = self._model.generate(
                **inputs,
                generation_config=cfg,
                **generation_options,
                tokenizer=self._tokenizer,
            )
            if len(output.sequences) != len(batch_messages):
                raise ValueError("The number of model outputs does not match the batch size")
            # Outputs start after the padded prompt, not after each row's unpadded input length.
            return [
                self._decode_response(
                    output.sequences[index, width:].tolist(),
                    messages,
                    prompts[index],
                    cfg,
                    seed=seed,
                    batch_size=len(rows),
                    batch_index=index,
                    tools=tools,
                )
                for index, messages in enumerate(batch_messages)
            ]

    def _decode_response(
        self,
        tokens: list[int],
        messages: Sequence[Message],
        prompt_ids: list[int],
        config: GenerationConfig,
        *,
        seed: int | None,
        batch_size: int,
        batch_index: int,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> Message:
        stops = config.eos_token_id
        stops = stops if isinstance(stops, list) else [stops]
        stopped = False
        # HF pads finished rows; those tokens are not part of the generated response.
        for index, token in enumerate(tokens):
            if token in stops:
                tokens = tokens[: index + 1]
                stopped = True
                break
        raw = self._tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        stop_strings = (
            [config.stop_strings]
            if isinstance(config.stop_strings, str)
            else (config.stop_strings or [])
        )
        if any(stop and stop in raw for stop in stop_strings):
            # A stop string may precede EOS; find its first token boundary before removing batch padding.
            for end in range(1, len(tokens) + 1):
                prefix = self._tokenizer.decode(
                    tokens[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                if any(stop and stop in prefix for stop in stop_strings):
                    tokens, raw = tokens[:end], prefix
                    break
            stopped = True
        finish_reason = "stop" if stopped else "length"
        offset = sum(len(message.get("tool_calls") or []) for message in messages)
        parse_error = None
        try:
            if self.response_parser is not None:
                response = self.response_parser(raw)
            elif getattr(self._model.config, "model_type", None) == "gpt_oss":
                response = parse_harmony(tokens, call_offset=offset)
            else:
                body = list(tokens)
                while body and body[-1] in stops:
                    body.pop()
                text = self._tokenizer.decode(
                    body, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                prompt = self._tokenizer.decode(prompt_ids, skip_special_tokens=False)
                response = parse_text(
                    text,
                    thinking_prefix=prompt.rstrip().endswith("<think>"),
                    call_offset=offset,
                    parse_tool_calls=bool(tools),
                )
            if response.get("role") != "assistant":
                raise ValueError("response_parser must return an assistant message")
        except (ValueError, KeyError, TypeError) as exc:
            response = {"role": "assistant", "content": ""}
            parse_error = str(exc)
            finish_reason = "parse_error" if stopped else "length"
        if response.get("tool_calls") and finish_reason == "stop":
            finish_reason = "tool_calls"
        for field in ("content", "reasoning_content"):
            value = response.get(field)
            if isinstance(value, str):
                positions = [value.index(stop) for stop in stop_strings if stop and stop in value]
                if positions:
                    response[field] = value[: min(positions)]
        response["_generation"] = {
            "model_name": self.model_name,
            "input_messages": self._prepare_messages(messages),
            "tools": deepcopy(tools),
            "finish_reason": finish_reason,
            "seed": seed,
            "batch_size": batch_size,
            "batch_index": batch_index,
            "raw_text": raw,
            "parameters": config.to_dict(),
            "template_kwargs": deepcopy(self.template_kwargs),
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(tokens)},
            "parse_error": parse_error,
        }
        return response

    def token_logprobs(
        self,
        messages: Sequence[Message],
        *,
        config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Score existing assistant content with a forward pass, without generation or backpropagation.

        completion scores tokens after the generation prefix, including channel markers
        such as final. assistant uses the template's native mask. completion excludes
        template suffix tokens by default. Results record token IDs and mask settings;
        answer boundaries are derived from the template, not a separately encoded answer.
        """
        import torch

        options = dict(config or {})
        mask = options.pop("mask", "completion")
        include_suffix = options.pop("include_template_suffix", False)
        if options or mask not in {"completion", "assistant"} or type(include_suffix) is not bool:
            raise ValueError(
                "token_logprobs supports only mask=completion/assistant and include_template_suffix"
            )
        with self._inference():
            if mask == "assistant":
                if include_suffix:
                    raise ValueError(
                        "The template defines the assistant mask; include_template_suffix cannot be specified"
                    )
                encoded = self._encode(
                    messages, add_generation_prompt=False, return_assistant_tokens_mask=True
                )
                selected = encoded.get("assistant_masks", encoded.get("assistant_tokens_mask"))
                if selected is None:
                    raise ValueError("The tokenizer did not provide an assistant mask")
                selected = torch.as_tensor(selected).reshape(-1).bool()
            else:
                if len(messages) < 2 or messages[-1].get("role") != "assistant":
                    raise ValueError("Completion scoring requires the last message to contain an assistant reference answer")
                content = messages[-1].get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Completion scoring requires nonempty assistant text")
                prefix = self._encode(messages[:-1], add_generation_prompt=True)["input_ids"][0]
                encoded = self._encode(messages, add_generation_prompt=False)
                full = encoded["input_ids"][0]
                if not torch.equal(full[: len(prefix)], prefix):
                    raise ValueError("The generation prefix does not match the full answer template; the answer boundary is ambiguous")
                end = len(full)
                if not include_suffix:
                    unfinished = self._encode(messages, continue_final_message=True)["input_ids"][0]
                    if not torch.equal(full[: len(unfinished)], unfinished):
                        raise ValueError("The template does not provide an identifiable answer end boundary")
                    end = len(unfinished)
                selected = torch.zeros(len(full), dtype=torch.bool)
                selected[len(prefix) : end] = True
            ids = encoded["input_ids"][0]
            if len(selected) != len(ids):
                raise ValueError("The assistant mask length does not match the token count")
            selected[0] = False  # The first token has no left context to condition on.
            positions = selected.nonzero().flatten()
            if not len(positions):
                raise ValueError("No assistant tokens are available for scoring; check the mask and chat template")
            device = self._input_device()
            inputs = {
                k: v.to(device)
                for k, v in encoded.items()
                if k in {"input_ids", "attention_mask", "token_type_ids"}
            }
            logits = self._model(**inputs, use_cache=False).logits[0]
            values = []
            for chunk in positions.split(64):
                scores = logits[(chunk - 1).to(logits.device)].float()
                target = ids[chunk].to(logits.device)
                logprobs = scores.gather(1, target[:, None]).squeeze(1) - scores.logsumexp(-1)
                values.extend(logprobs.cpu().tolist())
            if any(not math.isfinite(x) for x in values):
                raise ValueError("The model returned a nonfinite token log probability")
            return {
                "model_name": self.model_name,
                "input_messages": self._prepare_messages(messages),
                "token_logprobs": values,
                "token_ids": ids[positions].tolist(),
                "token_count": len(values),
                "nll_sum": -sum(values),
                "mask": mask,
                "include_template_suffix": include_suffix if mask == "completion" else None,
                "input_tokens": len(ids),
                "template_kwargs": deepcopy(self.template_kwargs),
            }

    def close(self) -> None:
        with _INFERENCE_LOCK:
            self._model = self._tokenizer = None
            self._closed = True
