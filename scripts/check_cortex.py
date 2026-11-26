"""Check Cortex with local tokenizers and tiny random models.

Usage: python scripts/check_cortex.py --model /path/to/model [--model ...]
Covers generation protocols, captured tokens, labels/masks, teacher targets,
and an adapter update. These are implementation regression checks and do
not measure pretrained model task accuracy.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import json
from pathlib import Path
import tempfile
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
    TrainingArguments,
)
from peft import CortexConfig, LoraConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mc import Experience
from mc.backends import Message, TransformersBackend
from mc.backends.utils import parse_text
from mc.methods.cortex import CortexMethod, LossConfig
from mc.methods.cortex.generation import complete_checker, select_records
from mc.methods.cortex.data import (
    TrainingRecord,
    tokenize_record,
    output_mask,
    build_samples,
    load_records,
    save_records,
)
from mc.methods.cortex.generation import RecordingBackend
from mc.methods.cortex.training import TrainingCollator, compute_loss
from safetensors.torch import load_file

torch.set_num_threads(1)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a value.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
    }
]
REPORT = {}


def fixture(name: str) -> TransformersBackend:
    cfg = AutoConfig.from_pretrained(name, local_files_only=True)
    if cfg.model_type not in {"gemma3", "gemma3_text", "gpt_oss", "qwen3", "qwen2"}:
        raise ValueError(f"No tiny model configuration is defined for {cfg.model_type} in this check script")
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    text = getattr(cfg, "text_config", cfg)
    for k, v in dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=4096,
        sliding_window=128,
    ).items():
        setattr(text, k, v)
    text.layer_types = (
        ["sliding_attention", "full_attention"]
        if cfg.model_type == "gemma3"
        else ["full_attention"] * 2
    )
    text.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
    if cfg.model_type == "gemma3":
        text.rope_parameters = {
            k: {"rope_type": "default", "rope_theta": 10000.0} for k in text.layer_types
        }
        text.query_pre_attn_scalar = 8
        vision = cfg.vision_config
        for k, v in dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=32,
            patch_size=16,
        ).items():
            setattr(vision, k, v)
        cfg.mm_tokens_per_image = 4
    if cfg.model_type == "gpt_oss":
        text.num_local_experts = 2
        text.num_experts_per_tok = 1
        text.layer_types = ["sliding_attention", "full_attention"]
    model = (
        AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
        .float()
        .eval()
    )
    model.generation_config = GenerationConfig.from_pretrained(
        name, local_files_only=True
    )
    b = TransformersBackend(name, model=model, tokenizer=tok)
    REPORT[name] = {
        "model_class": type(model).__name__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "tokenizer_vocab": len(tok),
        "weights_loaded": False,
    }
    return b


class Forced(LogitsProcessor):
    def __init__(self, scripts: list[list[int]], width: int) -> None:
        self.scripts, self.width = scripts, width

    def __call__(self, ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        position = ids.shape[1] - self.width
        scores.fill_(-float("inf"))
        for i, script in enumerate(self.scripts):
            scores[i, script[min(position, len(script) - 1)]] = 0
        return scores


def generate(
    backend: TransformersBackend,
    histories: list[list[Message]],
    scripts: list[list[int]],
    tools: list | None = None,
    *,
    max_new_tokens: int | None = None,
) -> list[Message]:
    original = backend._model.generate

    def invoke(**kwargs):
        return original(
            **kwargs,
            logits_processor=LogitsProcessorList(
                [Forced(scripts, kwargs["input_ids"].shape[1])]
            ),
        )

    with patch.object(backend._model, "generate", side_effect=invoke):
        return backend.generate_batch(
            histories,
            tools=tools,
            seed=101,
            config={
                "do_sample": False,
                "max_new_tokens": max_new_tokens or max(map(len, scripts)) + 3,
            },
        )


def script(
    b: TransformersBackend,
    content: str,
    reason: str = "PRIVATE_REASON",
    tool: bool = False,
) -> list[int]:
    kind = b._model.config.model_type
    if tool:
        body = '<tool_call>\n{"name":"lookup","arguments":{"key":"a"}}\n</tool_call>'
    else:
        body = content
    if kind == "gpt_oss":
        suffix = (
            ' to=functions.lookup<|channel|>commentary json<|message|>{ "key" : "a" }<|call|>'
            if tool
            else "<|channel|>final<|message|>" + content + "<|return|>"
        )
        body = (
            "<|channel|>analysis<|message|>"
            + reason
            + "<|end|><|start|>assistant"
            + suffix
        )
    elif kind == "qwen3":
        body = reason + "\n</think>\n\n" + body + "<|im_end|>"
    elif kind == "qwen2":
        body = body + "<|im_end|>"
    else:
        body = body + "<end_of_turn>"
    return b._tokenizer.encode(body, add_special_tokens=False)


def partial_script(b: TransformersBackend, *, tool: bool = False) -> list[int]:
    """Leave the end marker unset so actual generation stops at its length limit."""
    kind = b._model.config.model_type
    reasoning = "Reasoning that has not finished. " * 8
    if kind == "gpt_oss":
        raw = "<|channel|>analysis<|message|>" + reasoning
        if tool:
            raw += '<|end|><|start|>assistant to=functions.lookup<|channel|>commentary json<|message|>{"key":'
    elif tool:
        raw = "Reasoning\n</think>\n\n" if kind == "qwen3" else ""
        raw += '<tool_call>\n{"name":"lookup","arguments":{"key":'
    else:
        raw = reasoning
    return b._tokenizer.encode(raw, add_special_tokens=False)


class PipelineChecks(unittest.TestCase):
    def test_completeness_is_optional_and_checker_cannot_mutate_records(self):
        def record(
            name: str, episode: str, response: Message, *, raw_tokens: bool = False
        ) -> TrainingRecord:
            return TrainingRecord(
                name,
                ["e"],
                [{"role": "user", "content": "Question"}],
                response,
                episode_id=episode,
                tokens={
                    "student_prompt_ids": [1, 2],
                    "teacher_prompt_ids": [3, 1, 2],
                    "response_ids": [4, 5],
                }
                if raw_tokens
                else None,
            )

        complete = {"role": "assistant", "content": "Answer"}
        rows = [
            record("first", "unfinished", complete),
            record(
                "truncated",
                "unfinished",
                {
                    **complete,
                    "_generation": {"finish_reason": "length"},
                },
                raw_tokens=True,
            ),
            record("good", "finished", complete),
            record(
                "thinking",
                "thinking",
                parse_text(
                    "An unfinished thought",
                    thinking_prefix=True,
                    call_offset=0,
                ),
                raw_tokens=True,
            ),
            record(
                "missing-ids",
                "missing-ids",
                {**complete, "_generation": {"finish_reason": "length"}},
            ),
            record(
                "failed",
                "failed",
                {**complete, "_generation": {"finish_reason": "parse_error"}},
                raw_tokens=True,
            ),
        ]
        original = deepcopy(rows)
        calls = []

        def checker(group, result):
            calls.append([row.id for row in group])
            group[0].response["content"] = "Changed by custom checker"
            return True

        selected, decisions = select_records(rows, {}, checker)
        self.assertEqual(
            [r.id for r in selected], ["first", "truncated", "good", "thinking"]
        )
        self.assertEqual(calls, [["first", "truncated"], ["good"], ["thinking"]])
        self.assertEqual(
            [d["accepted"] for d in decisions], [True, True, True, False, False]
        )
        strict, _ = select_records(rows, {}, complete_checker)
        self.assertEqual([r.id for r in strict], ["good"])
        self.assertEqual(rows, original)

    def batch(self, scope: str = "o") -> dict[str, torch.Tensor]:
        rows = [
            TrainingRecord(
                "episode",
                ["e"],
                [],
                {},
                tokens={
                    "student_prompt_ids": [1, 2, 3],
                    "response_ids": [4, 5, 6, 7, 8],
                    "alignment_start": 1,
                    # Two assistant responses with an unsupervised tool observation at position 5.
                    "output_mask": [False, False, False, True, True, False, True, True],
                },
            ),
            TrainingRecord(
                "short",
                ["e"],
                [],
                {},
                tokens={
                    "student_prompt_ids": [1, 2],
                    "response_ids": [3],
                    "alignment_start": 1,
                },
            ),
        ]
        return TrainingCollator(
            rows,
            Path("/unused"),
            0,
            8,
            LossConfig(ce_weight=1, kl_weight=0, kl_scope=scope, mse_scope=scope),
        )([{"index": 0}, {"index": 1}])

    def test_causal_positions_tool_mask_and_padding(self):
        for scope in ("o", "oi"):
            batch = self.batch(scope)
            self.assertEqual(
                batch["labels"].tolist(),
                [
                    [-100, -100, -100, 4, 5, -100, 7, 8],
                    [-100, -100, 3, -100, -100, -100, -100, -100],
                ],
            )
            self.assertEqual(
                batch["kl_mask"][0].nonzero().flatten().tolist(),
                [2, 3, 5, 6] if scope == "o" else [1, 2, 3, 4, 5, 6],
            )
            self.assertEqual(
                batch["mse_mask"][0].nonzero().flatten().tolist(),
                [3, 4, 6, 7] if scope == "o" else [1, 2, 3, 4, 5, 6, 7],
            )
            self.assertEqual(batch["kl_mask"][1].nonzero().flatten().tolist(), [1])
            self.assertFalse(batch["attention_mask"][1, 3:].any())
            self.assertFalse(batch["mse_mask"][1, 3:].any())

    def test_loss_values_and_gradients_match_independent_reference(self):
        torch.manual_seed(4)
        for scope in ("o", "oi"):
            batch = self.batch(scope)
            batch["teacher_top_logits"] = torch.randn(2, 8, 3)
            batch["teacher_top_ids"] = torch.tensor([0, 4, 9]).expand(2, 8, 3)
            batch["teacher_states"] = torch.randn(2, 2, 8, 4)
            logits = torch.randn(2, 8, 11, requires_grad=True)
            states = [torch.randn(2, 8, 4, requires_grad=True) for _ in range(3)]
            cfg = LossConfig(
                ce_weight=0.3, kl_weight=0.7, mse_weight=0.2, temperature=2
            )
            actual, _ = compute_loss(
                SimpleNamespace(logits=logits, hidden_states=states), batch, cfg
            )
            ce = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 11),
                batch["labels"][:, 1:].reshape(-1),
            )
            mask = batch["kl_mask"]
            teacher = (batch["teacher_top_logits"][mask] / 2).log_softmax(-1)
            student = (
                (logits[mask] / 2)
                .log_softmax(-1)
                .gather(-1, batch["teacher_top_ids"][mask])
            )
            kl = (teacher.exp() * (teacher - student)).sum(-1).mean() * 4
            mask = batch["mse_mask"]
            mse = (
                sum(
                    (s[mask] - t[mask]).square().mean()
                    for s, t in zip(states[1:], batch["teacher_states"].unbind(1))
                )
                / 2
            )
            expected = 0.3 * ce + 0.7 * kl + 0.2 * mse
            torch.testing.assert_close(actual, expected)
            grad = torch.autograd.grad(actual, [logits, *states[1:]], retain_graph=True)
            reference = torch.autograd.grad(expected, [logits, *states[1:]])
            for g, r in zip(grad, reference):
                torch.testing.assert_close(g, r)


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = fixture(cls.name)

    def recorder(self):
        return RecordingBackend(self.b, "PRIVATE_CONTEXT", ["e"], "run")

    def test_generation_batch_tokens_labels_and_padding(self):
        b = self.recorder()
        histories = [
            [{"role": "user", "content": s}]
            for s in [
                "What is 2+2?",
                "Please write a short answer to this longer question.",
            ]
        ]
        scripts = [script(b, "4."), script(b, "A longer answer.")]
        outputs = generate(b, histories, scripts)
        self.assertEqual([x["content"] for x in outputs], ["4.", "A longer answer."])
        rows = build_samples(b.records, self.b)
        self.assertEqual(len(rows), 2)
        for row, ids in zip(rows, scripts):
            self.assertEqual(row.tokens["response_ids"], ids)
            self.assertEqual(row.tokens, tokenize_record(row, self.b).tokens)
            text = b._tokenizer.decode(row.tokens["student_prompt_ids"])
            self.assertNotIn("PRIVATE_CONTEXT", text)
            self.assertIn(
                "PRIVATE_CONTEXT", b._tokenizer.decode(row.tokens["teacher_prompt_ids"])
            )
            self.assertEqual(
                output_mask(row.tokens),
                [False] * len(row.tokens["student_prompt_ids"]) + [True] * len(ids),
            )
        batch = TrainingCollator(
            rows,
            Path("/unused"),
            b._tokenizer.pad_token_id,
            4096,
            LossConfig(ce_weight=1, kl_weight=0),
        )([{"index": 0}, {"index": 1}])
        for i, row in enumerate(rows):
            p = len(row.tokens["student_prompt_ids"])
            n = p + len(row.tokens["response_ids"])
            self.assertTrue((batch["labels"][i, :p] == -100).all())
            self.assertEqual(
                batch["labels"][i, p:n].tolist(), row.tokens["response_ids"]
            )
            self.assertTrue((batch["labels"][i, n:] == -100).all())
            self.assertTrue((batch["attention_mask"][i, n:] == 0).all())

    def test_code_literals_are_not_tool_calls(self):
        b = self.recorder()
        content = '```python\ntext = "<tool_call>"\nend = "</think>"\n```'
        response = generate(
            b,
            [[{"role": "user", "content": "Write code with these literal strings."}]],
            [script(b, content)],
        )[0]
        self.assertEqual(response["content"], content)
        self.assertNotIn("tool_calls", response)
        if b._model.config.model_type != "gemma3":
            with_tools = generate(
                b,
                [[{"role": "user", "content": "Write code with literal tags."}]],
                [script(b, content)],
                tools=TOOLS,
            )[0]
            self.assertEqual(with_tools["content"], content)
            self.assertNotIn("tool_calls", with_tools)
        self.assertEqual(response["_generation"]["finish_reason"], "stop")
        build_samples(b.records, self.b)

    def test_multiturn_reasoning_and_current_labels(self):
        b = self.recorder()
        history = [{"role": "user", "content": "First question"}]
        first = generate(b, [history], [script(b, "First answer", "HISTORY_REASON")])[0]
        history += [first, {"role": "user", "content": "Follow-up question"}]
        second = generate(b, [history], [script(b, "Second answer", "CURRENT_REASON")])[
            0
        ]
        self.assertEqual(second["content"], "Second answer")
        rows = build_samples(b.records, self.b)
        row = rows[-1]
        self.assertEqual(
            b._tokenizer.decode(
                [
                    t
                    for t, m in zip(
                        row.tokens["student_prompt_ids"] + row.tokens["response_ids"],
                        output_mask(row.tokens),
                    )
                    if m
                ]
            ),
            b._tokenizer.decode(script(b, "Second answer", "CURRENT_REASON")),
        )
        # Match model's real inference template policy; Qwen3/OSS no-tools may drop prior analysis.
        self.assertEqual(
            row.tokens["student_prompt_ids"],
            self.b._encode(history, add_generation_prompt=True)["input_ids"][
                0
            ].tolist(),
        )

    def test_tool_chain_or_explicit_unsupported_template(self):
        b = self.recorder()
        history = [{"role": "user", "content": "Look up a value"}]
        if b._model.config.model_type == "gemma3":
            with self.assertRaisesRegex(ValueError, "tool"):
                b._encode(history, tools=TOOLS, add_generation_prompt=True)
            return
        response = generate(b, [history], [script(b, "", tool=True)], tools=TOOLS)[0]
        self.assertEqual(response["tool_calls"][0]["function"]["name"], "lookup")
        history += [
            response,
            {
                "role": "tool",
                "tool_call_id": response["tool_calls"][0]["id"],
                "content": "ENV_OBSERVATION",
            },
        ]
        final = generate(b, [history], [script(b, "Done.")], tools=TOOLS)[0]
        self.assertEqual(final["content"], "Done.")
        rows = build_samples(b.records, self.b)
        self.assertEqual(rows[1].tokens, tokenize_record(rows[1], self.b).tokens)
        self.assertNotIn(
            "ENV_OBSERVATION", b._tokenizer.decode(rows[1].tokens["response_ids"])
        )

    def test_truncated_outputs_keep_last_label_without_synthetic_endings(self):
        b = self.recorder()
        partial = partial_script(b)
        outputs = generate(
            b,
            [[{"role": "user", "content": q}] for q in ["Short reply", "Think longer"]],
            [script(b, "Done"), partial],
            max_new_tokens=len(partial),
        )
        self.assertEqual(
            [r["_generation"]["finish_reason"] for r in outputs], ["stop", "length"]
        )
        selected, _ = select_records(b.records, {}, None)
        self.assertEqual(len(selected), 2)
        strict, _ = select_records(b.records, {}, complete_checker)
        self.assertEqual([r.id for r in strict], [b.records[0].id])
        rows = build_samples(selected, self.b)
        self.assertEqual(rows[1].tokens["response_ids"], partial)
        self.assertEqual(rows[1].response["_generation"]["finish_reason"], "length")
        stops = b._config(None).eos_token_id
        self.assertNotIn(partial[-1], stops if isinstance(stops, list) else [stops])
        self.assertNotIn("</think>", b._tokenizer.decode(partial))
        batch = TrainingCollator(
            rows,
            Path("/unused"),
            b._tokenizer.pad_token_id,
            4096,
            LossConfig(ce_weight=1, kl_weight=0),
        )([{"index": 0}, {"index": 1}])
        for index, row in enumerate(rows):
            p = len(row.tokens["student_prompt_ids"])
            n = p + len(row.tokens["response_ids"])
            self.assertEqual(
                batch["labels"][index, p:n].tolist(), row.tokens["response_ids"]
            )
            self.assertEqual(
                batch["labels"][index, n - 1].item(), row.tokens["response_ids"][-1]
            )
            self.assertFalse(batch["kl_mask"][index, n - 1 :].any())
            self.assertTrue((batch["labels"][index, n:] == -100).all())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            save_records(rows, path)
            restored = load_records(path)
            self.assertEqual(build_samples(restored, self.b), rows)
            strict, _ = select_records(restored, {}, complete_checker)
            self.assertEqual(len(strict), 1)
        missing = deepcopy(b.records[1])
        missing.tokens = None
        with self.assertRaisesRegex(ValueError, "original tokens"):
            tokenize_record(missing, self.b)
        mismatch = deepcopy(b.records[1])
        mismatch.tokens["student_prompt_ids"] = mismatch.tokens["student_prompt_ids"][
            :-1
        ]
        with self.assertRaisesRegex(ValueError, "truncated response prompt IDs"):
            tokenize_record(mismatch, self.b)

    def test_truncated_tool_arguments_or_unsupported_template(self):
        b = self.recorder()
        partial = partial_script(b, tool=True)
        history = [[{"role": "user", "content": "Look up a value"}]]
        if b._model.config.model_type in {"gemma3", "gemma3_text"}:
            with self.assertRaisesRegex(ValueError, "tool"):
                generate(
                    b, history, [partial], tools=TOOLS, max_new_tokens=len(partial)
                )
            self.assertEqual(b.records, [])
            return
        output = generate(
            b, history, [partial], tools=TOOLS, max_new_tokens=len(partial)
        )[0]
        self.assertEqual(output["_generation"]["finish_reason"], "length")
        self.assertTrue(output["_generation"]["parse_error"])
        self.assertFalse(output.get("tool_calls"))
        selected, _ = select_records(b.records, {}, None)
        self.assertEqual(len(selected), 1)
        row = build_samples(selected, self.b)[0]
        self.assertEqual(row.tokens["response_ids"], partial)
        self.assertEqual(tokenize_record(row, self.b), row)

    def test_explicit_greedy_config_survives_model_defaults(self):
        b = self.b
        original = b._model._prepare_generation_config
        observed = []

        def prepare(*args, **kwargs):
            result = original(*args, **kwargs)
            observed.append(result[0].do_sample)
            return result

        with patch.object(b._model, "_prepare_generation_config", side_effect=prepare):
            generate(b, [[{"role": "user", "content": "Q"}]], [script(b, "A")])
        self.assertTrue(observed)
        self.assertEqual(set(observed), {False})

    def test_context_length_is_checked_for_text_config(self):
        b = self.b
        cfg = getattr(b._model.config, "text_config", b._model.config)
        before = cfg.max_position_embeddings
        cfg.max_position_embeddings = 2
        try:
            with self.assertRaisesRegex(ValueError, "exceeds the limit"):
                b._encode(
                    [{"role": "user", "content": "This is longer than two tokens"}],
                    add_generation_prompt=True,
                )
        finally:
            cfg.max_position_embeddings = before

    def test_teacher_targets_loss_and_optimizer(self):
        self._check_training(
            CortexConfig(k=4, init_weights="random", task_type="CAUSAL_LM"), "cortex"
        )

    def test_synaptic_teacher_targets_loss_and_optimizer(self):
        # GPT-OSS experts use nn.Parameter; other models use Linear FFN layers.
        kwargs = (
            {"target_modules": [], "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]}
            if self.b._model.config.model_type == "gpt_oss"
            else {"target_modules": ["gate_proj", "up_proj", "down_proj"]}
        )
        self._check_training(
            LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM", **kwargs), "lora"
        )

    def _check_training(self, adapter_config: CortexConfig | LoraConfig, prefix: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Use a distinct tiny model; installing PEFT must not mutate the shared baseline.
            b = fixture(self.name)
            kwargs = {
                "model": b._model,
                "tokenizer": b._tokenizer,
                "work_dir": tmp,
                "max_train_length": 1024,
                "adapter_config": adapter_config,
                "training_args": TrainingArguments(
                    output_dir=tmp,
                    max_steps=1,
                    per_device_train_batch_size=2,
                    learning_rate=0.01,
                    use_cpu=True,
                    save_strategy="no",
                    report_to="none",
                    disable_tqdm=True,
                    logging_strategy="no",
                ),
                "loss": LossConfig(
                    ce_weight=1,
                    kl_weight=1,
                    mse_weight=1,
                    teacher_top_k=8,
                    kl_scope="o",
                    mse_scope="oi",
                ),
            }
            m = CortexMethod(self.name, **kwargs)
            inputs = [
                Experience(id="e", context="PRIVATE_CONTEXT").to_consolidation_input(
                    model_name=self.name
                )
            ]
            recorder = RecordingBackend(b, "PRIVATE_CONTEXT", ["e"], "train")
            partial = partial_script(b)
            generate(
                recorder,
                [
                    [{"role": "user", "content": "Question"}],
                    [{"role": "user", "content": "A longer question"}],
                ],
                [script(b, "Answer"), partial],
                max_new_tokens=len(partial),
            )
            prepared = m.prepare(inputs, records=recorder.records)
            rows = load_records(prepared / "train.jsonl")
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1].tokens["response_ids"], partial)
            tensors = load_file(prepared / "targets/1.safetensors")
            r = rows[1].tokens
            ids = r["teacher_prompt_ids"] + r["response_ids"]
            start = (
                len(r["teacher_prompt_ids"])
                - len(r["student_prompt_ids"])
                + r["alignment_start"]
            )
            with b._inference():
                output = b._model(
                    input_ids=torch.tensor([ids]),
                    output_hidden_states=True,
                    use_cache=False,
                )
            expected = output.logits[0, start:].topk(8, -1)
            torch.testing.assert_close(tensors["top_logits"], expected.values.float())
            torch.testing.assert_close(tensors["top_ids"], expected.indices)
            for i, hidden in enumerate(output.hidden_states[1:]):
                torch.testing.assert_close(tensors["states"][i], hidden[0, start:])
            before = {id(p): p.detach().clone() for p in m._model.parameters()}
            m._install_adapter()
            adapters = {
                n: p.detach().clone()
                for n, p in m._model.named_parameters()
                if p.requires_grad
            }
            if b._model.config.model_type == "gemma3":
                self.assertTrue(adapters)
                self.assertTrue(all("language_model" in name.split(".") for name in adapters))
                self.assertTrue(any("vision_tower" in name for name, _ in m._model.named_modules()))
            report = m.train(prepared)
            self.assertTrue(
                any(
                    not torch.equal(adapters[n], p)
                    for n, p in m._model.named_parameters()
                    if n in adapters
                )
            )
            self.assertTrue(torch.isfinite(torch.tensor(report["train_loss"])))
            self.assertTrue(
                all(
                    torch.equal(before[id(p)], p)
                    for p in m._model.parameters()
                    if id(p) in before
                )
            )
            self.assertTrue(any(prefix in n for n, p in m._model.named_parameters()))
            m.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", action="append", required=True, help="Local model directory; may be specified multiple times"
    )
    parser.add_argument(
        "--report", type=Path, default=Path("outputs/cortex-check.json")
    )
    args = parser.parse_args()
    import transformers
    import peft

    report: dict[str, Any] = {
        "scope": "real tokenizers + tiny random native models; no pretrained weights or quality scores",
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "models": {},
    }
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(PipelineChecks)
    )
    report["pipeline"] = {
        "tests": result.testsRun,
        "errors": [
            {"test": str(test), "traceback": trace} for test, trace in result.errors
        ],
        "failures": [
            {"test": str(test), "traceback": trace} for test, trace in result.failures
        ],
    }
    for name in args.model:
        print(f"\nChecking {name}", flush=True)
        ModelChecks.name = name
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(ModelChecks)
        )
        report["models"][name] = {
            **REPORT.get(name, {}),
            "tests": result.testsRun,
            "errors": [
                {"test": str(test), "traceback": trace} for test, trace in result.errors
            ],
            "failures": [
                {"test": str(test), "traceback": trace}
                for test, trace in result.failures
            ],
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if any(
        r["errors"] or r["failures"]
        for r in [report["pipeline"], *report["models"].values()]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
