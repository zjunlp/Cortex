"""Cortex data preparation, PEFT training, and saving/loading completed updates."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Iterator, Literal, Mapping, Sequence
from uuid import uuid4

from ...backends import Backend, TransformersBackend
from ...data import ConsolidationInput, Result
from ..base import Method
from .loss_config import LossConfig
from .generation import (
    Checker, Generator, collect_data, load_generated, save_generated, select_records,
)
from .prompts import QuestionPrompt
from .data import (
    TrainingRecord,
    bind_context,
    load_prepared,
    prepare_data,
    save_prepared,
    tokenizer_signature,
)
from .utils import write_json, input_signature, prepare_adapter_config

if TYPE_CHECKING:
    from peft import CortexConfig, LoraConfig
    from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase, TrainingArguments



def _generation_dict(value: Any) -> Any:
    return value.to_dict() if hasattr(value, "to_dict") else deepcopy(value)


class CortexMethod(Method):
    """Generate supervision and train PEFT Structural/Cortex or Synaptic/LoRA adapters.

    Load from model_name/model_path or inject model and tokenizer. The method
    mutates and owns the model, so base comparisons use a separate instance.
    Training is single-process; Backend/Agent inference and consolidate cannot
    run concurrently. Saving covers completed updates, not interrupted training.
    """

    name = "cortex"

    def __init__(
        self,
        model_name: str,
        *,
        adapter_config: CortexConfig | LoraConfig | None = None,
        loss: LossConfig | None = None,
        training_args: TrainingArguments | None = None,
        work_dir: str | Path = "outputs/cortex",
        max_train_length: int = 3072,
        context_mode: Literal["individual", "joint"] = "individual",
        teacher_source: Literal["base", "current"] = "base",
        reuse_adapter: bool = True,
        num_questions: int = 16,
        question_prompt: QuestionPrompt | None = None,
        question_task: str = "general",
        generator: Generator | None = None,
        checker: Checker | None = None,
        score_support: bool = False,
        sample_mode: Literal["step", "episode"] = "step",
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        question_generation: GenerationConfig | Mapping[str, Any] | None = None,
        question_backend: Backend | None = None,
        support_options: Mapping[str, Mapping[str, Any]] | None = None,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        device: str | None = None,
        dtype: str = "auto",
        revision: str | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if context_mode not in {"individual", "joint"} or teacher_source not in {"base", "current"}:
            raise ValueError("context_mode must be individual/joint and teacher_source must be base/current")
        if type(reuse_adapter) is not bool or type(num_questions) is not int or num_questions < 0:
            raise ValueError("reuse_adapter must be bool and num_questions must be a nonnegative integer")
        if type(max_train_length) is not int or max_train_length < 2:
            raise ValueError("max_train_length must be at least 2")
        if question_prompt is not None and not callable(question_prompt) and (
            not isinstance(question_prompt, str) or not question_prompt.strip()
        ):
            raise ValueError("question_prompt must be a nonempty string, a callable, or None")
        if sample_mode not in {"step", "episode"} or type(score_support) is not bool:
            raise ValueError("sample_mode must be step/episode and score_support must be bool")
        if (generator is not None and not callable(generator)) or (checker is not None and not callable(checker)):
            raise TypeError("generator and checker must be callable or None")
        if not isinstance(question_task, str) or not question_task:
            raise ValueError("question_task must be a nonempty string")
        if (model is None) != (tokenizer is None):
            raise ValueError("Pass both model and tokenizer when injecting loaded objects")
        self.model_name = model_name
        self.adapter_config, self.loss = deepcopy(adapter_config), deepcopy(loss or LossConfig())
        self.training_args = deepcopy(training_args)
        self.work_dir, self.max_train_length = Path(work_dir), max_train_length
        self.context_mode, self.teacher_source, self.reuse_adapter = (
            context_mode,
            teacher_source,
            reuse_adapter,
        )
        self.num_questions, self.question_prompt = num_questions, question_prompt
        self.question_task, self.generator, self.checker = question_task, generator, checker
        self.score_support, self.sample_mode = score_support, sample_mode
        self.generation = _generation_dict(
            generation if generation is not None else {"max_new_tokens": 1024, "temperature": 0.7}
        )
        self.question_generation = _generation_dict(
            question_generation
            if question_generation is not None
            else {"max_new_tokens": 2048, "temperature": 0.7}
        )
        self.question_backend = question_backend  # The caller manages external services.
        self.support_options = {key: dict(options) for key, options in (support_options or {}).items()}
        self._loading = {
            "model_path": str(model_path or model_name),
            "tokenizer_path": str(tokenizer_path or model_path or model_name),
            "device": device,
            "dtype": dtype,
            "revision": revision,
            "model_kwargs": dict(model_kwargs or {}),
            "template_kwargs": dict(template_kwargs or {}),
        }
        if model is not None:
            if hasattr(model, "peft_config"):
                raise ValueError("Provide an unadapted base model; use CortexMethod.load for saved Cortex state")
            self._backend = TransformersBackend(
                model_name,
                model=model,
                tokenizer=tokenizer,
                generation=self.generation,
                revision=revision,
                template_kwargs=template_kwargs,
            )
        else:
            self._backend = TransformersBackend(model_name, generation=self.generation, **self._loading)
        self._model = self._tokenizer = None
        self._adapters: list[str] = []
        self._step, self._state_tag = 0, "base"
        self._closed, self._failed = False, False
        self._missing_hooks: set[str] = set()
        self.reports: list[dict[str, Any]] = []

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("CortexMethod is closed")
        if self._failed:
            raise RuntimeError("Failed training may have partially updated weights; create a new method or load a saved complete update")
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise NotImplementedError("CortexMethod preparation and saving support a single process; do not launch with torchrun")

    def _load_model(self) -> None:
        self._check_open()
        if self._model is None:
            self._backend._load()
            self._model, self._tokenizer = self._backend._model, self._backend._tokenizer
            if self._loading["revision"] is None:
                self._loading["revision"] = getattr(self._model.config, "_commit_hash", None)
        if self.training_args is None:
            from transformers import TrainingArguments

            self.training_args = TrainingArguments(
                output_dir=str(self.work_dir / "training"),
                learning_rate=5e-4,
                per_device_train_batch_size=1,
                num_train_epochs=1,
                weight_decay=0,
                save_strategy="no",
                report_to="none",
                remove_unused_columns=False,
                use_cpu=next(self._model.parameters()).device.type == "cpu",
            )

    def backend(self) -> TransformersBackend:
        """Return the inference backend for current weights without adding consolidation context."""
        self._load_model()
        if self._backend is None:
            self._backend = TransformersBackend(
                self.model_name,
                model=self._model,
                tokenizer=self._tokenizer,
                generation=self.generation,
                revision=self._loading["revision"],
                template_kwargs=self._loading["template_kwargs"],
            )
            self._backend.model_path = self._loading["model_path"]
        return self._backend

    def _teacher_signature(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_path": self._loading["model_path"],
            "revision": self._loading["revision"],
            "tokenizer": tokenizer_signature(self.backend()),
            "teacher_source": self.teacher_source,
            "teacher_state": self._state_tag if self.teacher_source == "current" else "base",
        }

    @contextmanager
    def _teacher_mode(self) -> Iterator[None]:
        if self.teacher_source == "base" and self._adapters:
            try:
                with self._model.disable_adapter():
                    yield
            finally:
                # Re-enabling PEFT adapters can restore requires_grad; keep inference weights frozen.
                self._activate_adapters()
        else:
            yield

    def consolidate(
        self, inputs: Sequence[ConsolidationInput], *, data_dir: str | Path | None = None
    ) -> None:
        """Reuse a complete prepared cache via data_dir, or prepare and train the current inputs."""
        if data_dir is None:
            self.train(self.prepare(inputs))
            return
        metadata = json.loads((Path(data_dir) / "data.json").read_text(encoding="utf-8"))
        if metadata.get("inputs") != input_signature([asdict(item) for item in inputs]):
            raise ValueError("Prepared cache does not match the current ConsolidationInput")
        self.train(data_dir)

    def prepare(
        self,
        inputs: Sequence[ConsolidationInput],
        *,
        records: Sequence[TrainingRecord] | str | Path | None = None,
        results: Mapping[str, Result] | None = None,
        out_dir: str | Path | None = None,
    ) -> Path:
        """Collect or load records, filter them, and prepare tokens and teacher targets.

        Accept records, a JSONL file, or a collection directory without updating
        weights. Pass prepared training data to train(), or reuse it through
        consolidate(data_dir=...) after checking the inputs.
        """
        batch = list(inputs)
        if not batch or any(not isinstance(item, ConsolidationInput) for item in batch):
            raise ValueError("prepare requires a nonempty batch of ConsolidationInput")
        if any(not item.id or not isinstance(item.context, str) for item in batch) or len(
            {i.id for i in batch}
        ) != len(batch):
            raise ValueError("Inputs require unique, nonempty IDs and string contexts")
        groups = [batch] if self.context_mode == "joint" else [[item] for item in batch]
        self._check_prepare_hooks(groups, from_records=records is not None)
        self._load_model()

        self.work_dir.mkdir(parents=True, exist_ok=True)
        if out_dir is None:
            directory = Path(tempfile.mkdtemp(prefix=f"prepared-{self._step:04d}-", dir=self.work_dir))
        else:
            directory = Path(out_dir)
            directory.mkdir(parents=True, exist_ok=True)
            if any(directory.iterdir()):
                raise FileExistsError(f"Preparation directory must be empty: {directory}")
        contexts = {item.id: item.context for item in batch}
        inputs_hash = input_signature([asdict(item) for item in batch])
        signature = self._teacher_signature()
        backend = self.backend()

        # The method selects teacher state; collection and supervision preparation borrow the same Backend.
        with self._teacher_mode():
            # 1. Load existing records or generate from context/support.
            if records is not None:
                raw = load_generated(records, results=results)
                if isinstance(records, (str, Path)) and Path(records).is_dir():
                    if raw.meta.get("inputs") != inputs_hash or raw.meta.get("context_mode") != self.context_mode:
                        raise ValueError("Collection cache inputs/context_mode do not match; check context, support, and meta")
            else:
                if results is not None:
                    raise ValueError("results must accompany existing records")
                raw = collect_data(
                    groups, backend, generator=self.generator, seed=self.training_args.seed,
                    generation=self.generation, question_backend=self.question_backend or backend,
                    question_generation=self.question_generation, num_questions=self.num_questions,
                    question_prompt=self.question_prompt, question_task=self.question_task,
                    support_options=self.support_options, score_support=self.score_support,
                )
                raw.meta.update(
                    teacher=signature, generation=deepcopy(self.generation),
                    question_generation=deepcopy(self.question_generation),
                )
            raw.records = bind_context(raw.records, contexts, mode=self.context_mode)
            raw.meta.update(inputs=inputs_hash, context_mode=self.context_mode)
            save_generated(raw, directory)

            # 2. Filter new and loaded records with the same strategy, retaining the raw records.
            selected, decisions = select_records(raw.records, raw.results, self.checker)
            write_json(directory / "selection.json", decisions)
            if not selected:
                raise ValueError(f"No trainable records remain after filtering; inspect {directory / 'selection.json'}")

            # 3. Align tokens, build supervision, and compute the teacher targets required by the loss.
            prepared = prepare_data(
                selected, backend, loss=self.loss, directory=directory, mode=self.sample_mode
            )

        # Mark the cache complete only after all steps succeed; train/consolidate decides reuse.
        save_prepared(directory, {
            "version": 2, "teacher": signature, "inputs": inputs_hash,
            "context_mode": self.context_mode, "experience_ids": list(contexts),
            "sample_mode": self.sample_mode, "loss": asdict(self.loss),
            "generation": self.generation, "question_generation": self.question_generation,
            "counts": {"raw": len(raw.records), "selected": len(selected), "samples": len(prepared)},
        })
        return directory

    def _check_prepare_hooks(
        self, groups: Sequence[Sequence[ConsolidationInput]], *, from_records: bool
    ) -> None:
        """After loading, require only custom strategies used by the current preparation path."""
        required = {"checker"}
        if not from_records:
            if self.generator is not None or "generator" in self._missing_hooks:
                required.add("generator")
            else:
                for group in groups:
                    required.update(
                        {"support_options"} if any(item.support for item in group)
                        else {"question_prompt", "question_backend"}
                    )
        missing = required & self._missing_hooks
        if missing:
            raise ValueError(f"This method uses custom preparation strategies; provide them again when loading: {sorted(missing)}")

    def _activate_adapters(self, *, trainable: str | None = None) -> None:
        from peft.tuners.tuners_utils import BaseTunerLayer

        self._model.base_model.set_adapter(self._adapters, inference_mode=True)
        self._model.requires_grad_(False)
        if trainable is not None:
            for layer in self._model.modules():
                if isinstance(layer, BaseTunerLayer):
                    for field in layer.adapter_layer_names:
                        adapters = getattr(layer, field)
                        if trainable in adapters:
                            adapters[trainable].requires_grad_(True)
            if not any(p.requires_grad for p in self._model.parameters()):
                raise ValueError("No trainable adapter parameters; check target layers and parameters in adapter_config")

    def _install_adapter(self) -> str:
        from peft import get_peft_model

        if not self._adapters:
            self.adapter_config = prepare_adapter_config(self._model, self.adapter_config)
        name = (
            self._adapters[-1]
            if self._adapters and self.reuse_adapter
            else f"memory_{len(self._adapters):04d}"
        )
        if name not in self._adapters:
            config = deepcopy(self.adapter_config)
            config.inference_mode = False
            if self._adapters:
                self._model.add_adapter(name, config)
            else:
                self._model = get_peft_model(self._model, config, adapter_name=name)
            self._adapters.append(name)
        self._activate_adapters(trainable=name)
        return name

    def train(self, data_dir: str | Path) -> dict[str, Any]:
        """Train once on prepared data, optionally reusing it to compare losses or adapters."""
        self._load_model()
        from .training import TrainingCollator, train_model

        directory = Path(data_dir)
        metadata, records = load_prepared(directory, self._teacher_signature(), self.loss)
        pad = self._tokenizer.pad_token_id
        if pad is None:
            pad = self._tokenizer.eos_token_id
        if pad is None:
            raise ValueError("Training requires tokenizer.pad_token_id or eos_token_id")
        TrainingCollator(records, directory / "targets", pad, self.max_train_length, self.loss)
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        try:
            from transformers import set_seed

            set_seed(self.training_args.seed)
            adapter = self._install_adapter()
            report = train_model(
                self._model,
                records,
                directory / "targets",
                arguments=self.training_args,
                loss=self.loss,
                pad_token_id=pad,
                max_length=self.max_train_length,
                output_dir=self.work_dir / f"train-{self._step:04d}",
            )
            self._activate_adapters()
            report.update(
                step=self._step,
                adapter=adapter,
                active_adapters=list(self._adapters),
                experience_ids=metadata["experience_ids"],
                data_dir=str(directory.resolve()),
                loss_config=asdict(self.loss),
            )
            self._step += 1
            self._state_tag = uuid4().hex
            self.reports.append(report)
            self.work_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.work_dir / f"train-{self._step - 1:04d}.json", report)
            return report
        except Exception:
            self._failed = True
            raise

    def save(self, path: str | Path) -> None:
        """Save adapters, tokenizer, and configuration for completed updates, without optimizer/scheduler state."""
        self._check_open()
        if not self._adapters:
            raise ValueError("No trained adapter is available to save")
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError(f"Save directory must be empty: {directory}")
        custom_hooks = set(self._missing_hooks)
        if callable(self.question_prompt):
            custom_hooks.add("question_prompt")
        for key in ("generator", "checker", "question_backend"):
            if getattr(self, key) is not None:
                custom_hooks.add(key)
        if self.support_options:
            custom_hooks.add("support_options")
        self._model.save_pretrained(directory / "adapters", selected_adapters=self._adapters)
        self._tokenizer.save_pretrained(directory / "tokenizer")
        write_json(
            directory / "method.json",
            {
                "method": self.name,
                "version": 2,
                "model_name": self.model_name,
                "loading": self._loading,
                "loss": asdict(self.loss),
                "training_args": self.training_args.to_dict(),
                "max_train_length": self.max_train_length,
                "context_mode": self.context_mode,
                "teacher_source": self.teacher_source,
                "reuse_adapter": self.reuse_adapter,
                "num_questions": self.num_questions,
                "question_prompt": self.question_prompt if isinstance(self.question_prompt, str) else None,
                "question_task": self.question_task,
                "score_support": self.score_support,
                "sample_mode": self.sample_mode,
                "custom_hooks": sorted(custom_hooks),
                "generation": self.generation,
                "question_generation": self.question_generation,
                "adapters": self._adapters,
                "step": self._step,
                "state_tag": self._state_tag,
                "reports": self.reports,
            },
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        work_dir: str | Path | None = None,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        model_path: str | Path | None = None,
        device: str | None = None,
        training_args: TrainingArguments | None = None,
        question_backend: Backend | None = None,
        support_options: Mapping[str, Mapping[str, Any]] | None = None,
        question_prompt: QuestionPrompt | None = None,
        generator: Generator | None = None,
        checker: Checker | None = None,
    ) -> CortexMethod:
        from peft import PeftConfig, PeftModel
        from transformers import AutoTokenizer, TrainingArguments

        directory = Path(path)
        state = json.loads((directory / "method.json").read_text(encoding="utf-8"))
        if state.get("method") != cls.name or state.get("version") not in {1, 2}:
            raise ValueError("Unsupported CortexMethod state")
        names = state["adapters"]
        first = directory / "adapters" / names[0]
        config = PeftConfig.from_pretrained(first)
        config.inference_mode = False
        loading = dict(state["loading"])
        loading["tokenizer_path"] = str(directory / "tokenizer")
        if model_path is not None:
            loading["model_path"] = str(model_path)
        if device is not None:
            loading["device"] = device
        if model is not None:
            tokenizer = tokenizer or AutoTokenizer.from_pretrained(directory / "tokenizer")
        method = cls(
            state["model_name"],
            adapter_config=config,
            loss=LossConfig(**state["loss"]),
            training_args=training_args or TrainingArguments(**state["training_args"]),
            work_dir=work_dir or directory / "continued",
            model=model,
            tokenizer=tokenizer,
            question_backend=question_backend,
            support_options=support_options,
            question_prompt=question_prompt if question_prompt is not None else state["question_prompt"],
            question_task=state.get("question_task", "general"),
            generator=generator,
            checker=checker,
            sample_mode=state.get("sample_mode", "step"),
            score_support=state.get("score_support", False),
            **{
                key: state[key]
                for key in (
                    "max_train_length",
                    "context_mode",
                    "teacher_source",
                    "reuse_adapter",
                    "num_questions",
                    "generation",
                    "question_generation",
                )
            },
            **loading,
        )
        provided = {"question_prompt": question_prompt, "generator": generator, "checker": checker,
                    "question_backend": question_backend, "support_options": support_options}
        method._missing_hooks = {key for key in state.get("custom_hooks", []) if provided[key] is None}
        method._load_model()
        method.adapter_config = prepare_adapter_config(method._model, config)
        method._backend.close()
        method._backend = None
        method._model = PeftModel.from_pretrained(method._model, first, adapter_name=names[0])
        for name in names[1:]:
            method._model.load_adapter(directory / "adapters" / name, adapter_name=name)
        method._adapters = names
        method._activate_adapters()
        method._step, method._state_tag, method.reports = state["step"], state["state_tag"], state["reports"]
        return method

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self._model = self._tokenizer = None
        self._closed = True
