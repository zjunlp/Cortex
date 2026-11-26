"""Token masks, loss computation, and Transformers Trainer integration."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Trainer, TrainingArguments
from transformers.trainer_utils import IntervalStrategy, SaveStrategy

from .loss_config import LossConfig
from .data import TrainingRecord, output_mask, select_states



class TrainingCollator:
    """Right-truncate and pad student inputs with separate position masks for CE, KL, and MSE."""

    def __init__(
        self,
        records: Sequence[TrainingRecord],
        targets_dir: Path,
        pad_token_id: int,
        max_length: int,
        loss: LossConfig,
    ) -> None:
        self.records, self.targets_dir = records, targets_dir
        self.pad_token_id, self.max_length, self.loss = pad_token_id, max_length, loss
        self.truncated_records = 0
        for index, record in enumerate(records):
            tokens = record.tokens
            prompt, answer = tokens["student_prompt_ids"], tokens["response_ids"]
            size = len(prompt) + len(answer)
            mask = output_mask(tokens)
            if not any(mask[1:min(size, max_length)]):
                raise ValueError(f"{record.id}: no supervised response tokens remain after truncation")
            self.truncated_records += int(size > max_length)
            target_length = size - tokens["alignment_start"]
            if loss.kl_weight or loss.mse_weight:
                with safe_open(targets_dir / f"{index}.safetensors", framework="pt", device="cpu") as stream:
                    for suffix, enabled in (
                        ("top_logits", loss.kl_weight),
                        ("top_ids", loss.kl_weight),
                        ("states", loss.mse_weight),
                    ):
                        if enabled:
                            axis = 1 if suffix == "states" else 0
                            if (
                                suffix not in stream.keys()
                                or stream.get_slice(suffix).get_shape()[axis] != target_length
                            ):
                                raise ValueError(f"{record.id}: missing or incorrectly sized teacher {suffix}")

    def __call__(self, features: list[dict[str, int]]) -> dict[str, torch.Tensor]:
        indices = [feature["index"] for feature in features]
        rows = [self.records[index].tokens for index in indices]
        lengths = [min(len(r["student_prompt_ids"]) + len(r["response_ids"]), self.max_length) for r in rows]
        shape = (len(rows), max(lengths))
        batch = {
            "input_ids": torch.full(shape, self.pad_token_id, dtype=torch.long),
            "attention_mask": torch.zeros(shape, dtype=torch.long),
            "labels": torch.full(shape, -100, dtype=torch.long),
            "kl_mask": torch.zeros(shape, dtype=torch.bool),
            "mse_mask": torch.zeros(shape, dtype=torch.bool),
        }
        for row, (index, tokens, size) in enumerate(zip(indices, rows, lengths)):
            targets = (
                load_file(self.targets_dir / f"{index}.safetensors")
                if self.loss.kl_weight or self.loss.mse_weight
                else {}
            )
            if row == 0:
                if self.loss.kl_weight:
                    top_k = targets["top_ids"].shape[-1]
                    batch["teacher_top_logits"] = torch.zeros(*shape, top_k)
                    batch["teacher_top_ids"] = torch.zeros(*shape, top_k, dtype=torch.long)
                if self.loss.mse_weight:
                    states = targets["states"]
                    batch["teacher_states"] = states.new_zeros(
                        shape[0], states.shape[0], shape[1], states.shape[-1]
                    )
            start = tokens["alignment_start"]
            ids = tokens["student_prompt_ids"] + tokens["response_ids"]
            batch["input_ids"][row, :size] = torch.tensor(ids[:size])
            batch["attention_mask"][row, :size] = 1
            selected = torch.tensor(output_mask(tokens)[:size], dtype=torch.bool)
            batch["labels"][row, :size] = torch.where(selected, torch.tensor(ids[:size]), -100)
            # The last logit of each row has no next-token target, including rows shorter than the padded batch.
            if self.loss.kl_scope == "o":
                batch["kl_mask"][row, :size - 1] = selected[1:]
                batch["kl_mask"][row, :start] = False
            else:
                batch["kl_mask"][row, start:size - 1] = True
            if self.loss.mse_scope == "o":
                batch["mse_mask"][row, :size] = selected
            else:
                batch["mse_mask"][row, start:size] = True
            if self.loss.kl_weight:
                batch["teacher_top_logits"][row, start:size] = targets["top_logits"][: size - start]
                batch["teacher_top_ids"][row, start:size] = targets["top_ids"][: size - start]
            if self.loss.mse_weight:
                batch["teacher_states"][row, :, start:size] = targets["states"][:, : size - start]
        return batch


def compute_loss(
    output: Any, batch: dict[str, torch.Tensor], config: LossConfig
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute in FP32 and average over valid tokens without retaining a full FP32 vocabulary tensor."""
    logits = output.logits
    zero = logits.new_zeros((), dtype=torch.float32)
    ce, kl, mse = zero, zero, zero
    if config.ce_weight:
        labels = batch["labels"][:, 1:]
        mask = labels != -100
        if not mask.any():
            raise ValueError("No CE target tokens")
        scores = logits[:, :-1].reshape(-1, logits.shape[-1])
        targets = labels.reshape(-1)
        for score_chunk, label_chunk in zip(scores.split(128), targets.split(128)):
            if (label_chunk != -100).any():

                def cross_entropy(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
                    return F.cross_entropy(scores.float(), labels, reduction="sum", ignore_index=-100)

                ce = ce + checkpoint(cross_entropy, score_chunk, label_chunk, use_reentrant=False)
        ce = ce / mask.sum()
    if config.kl_weight:
        mask = batch["kl_mask"]
        if not mask.any():
            raise ValueError("No KL alignment positions")

        def chunk_kl(
            student: torch.Tensor, teacher: torch.Tensor, ids: torch.Tensor, selected: torch.Tensor
        ) -> torch.Tensor:
            student = student[selected].float() / config.temperature
            teacher_logp = F.log_softmax(teacher[selected].float() / config.temperature, dim=-1)
            student_logp = student.gather(-1, ids[selected]) - student.logsumexp(-1, keepdim=True)
            return (teacher_logp.exp() * (teacher_logp - student_logp)).sum()

        chunks = zip(
            logits.flatten(0, 1).split(128),
            batch["teacher_top_logits"].flatten(0, 1).split(128),
            batch["teacher_top_ids"].flatten(0, 1).split(128),
            mask.flatten().split(128),
        )
        for values in chunks:
            if values[-1].any():
                kl = kl + checkpoint(chunk_kl, *values, use_reentrant=False)
        kl = kl * config.temperature**2 / mask.sum()
    if config.mse_weight:
        mask = batch["mse_mask"]
        if not mask.any():
            raise ValueError("No MSE alignment positions")
        states = select_states(output, config)
        targets = batch["teacher_states"]
        if targets.shape[1] != len(states):
            raise ValueError("Teacher and student MSE layer counts differ")
        for student, teacher in zip(states, targets.unbind(1)):
            if student.shape != teacher.shape:
                raise ValueError("Teacher and student hidden state shapes differ")
            mse = mse + F.mse_loss(student[mask].float(), teacher[mask].float())
        mse = mse / len(states)
    loss = config.ce_weight * ce + config.kl_weight * kl + config.mse_weight * mse
    if not torch.isfinite(loss):
        raise FloatingPointError("Cortex loss is nonfinite")
    return loss, {name: value.detach().item() for name, value in (("ce", ce), ("kl", kl), ("mse", mse))}


class CortexTrainer(Trainer):
    def __init__(self, *args: Any, loss_config: LossConfig, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.loss_config = loss_config
        self.model_accepts_loss_kwargs = False
        self.loss_history: list[dict[str, Any]] = []

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        output = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
            output_hidden_states=bool(self.loss_config.mse_weight),
        )
        loss, components = compute_loss(output, inputs, self.loss_config)
        self.loss_history.append({"step": self.state.global_step, **components, "loss": loss.detach().item()})
        return (loss, output) if return_outputs else loss


def train_model(
    model: Any,
    records: Sequence[TrainingRecord],
    targets_dir: Path,
    *,
    arguments: TrainingArguments,
    loss: LossConfig,
    pad_token_id: int,
    max_length: int,
    output_dir: Path,
) -> dict[str, Any]:
    args = deepcopy(arguments)
    if args.push_to_hub:
        raise ValueError("CortexMethod saves local method state; it does not publish models through Trainer")
    # The method saves completed updates; Trainer checkpointing and embedded evaluation are disabled.
    args.output_dir = str(output_dir)
    args.save_strategy, args.eval_strategy = SaveStrategy.NO, IntervalStrategy.NO
    args.load_best_model_at_end = False
    args.remove_unused_columns = False
    collator = TrainingCollator(records, targets_dir, pad_token_id, max_length, loss)
    trainer = CortexTrainer(
        model=model,
        args=args,
        loss_config=loss,
        data_collator=collator,
        train_dataset=[{"index": index} for index in range(len(records))],
    )
    try:
        result = trainer.train()
        return {
            "optimizer_steps": trainer.state.global_step,
            "train_loss": result.training_loss,
            "num_records": len(records),
            "truncated_records": collator.truncated_records,
            "loss_history": trainer.loss_history,
        }
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()
        if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
