"""QA/support collection, model-call recording, and optional training data filtering."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Protocol, Sequence

from ...backends import Backend, Message, TransformersBackend
from ...data import ConsolidationInput, Result
from ...evaluators import load_evaluator
from .data import TrainingRecord, _encode, clean_messages, load_records, save_records, validate_record
from .prompts import QuestionPrompt, resolve_prompt
from .utils import write_json

if TYPE_CHECKING:
    from transformers import GenerationConfig


@dataclass
class GeneratedData:
    """Unfiltered records, with results keyed by TrainingRecord.episode_id."""

    records: list[TrainingRecord]
    results: dict[str, Result] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def save_generated(data: GeneratedData, directory: Path) -> None:
    save_records(data.records, directory / "records.jsonl")
    (directory / "results.jsonl").write_text(
        "".join(json.dumps({"episode_id": key, "result": asdict(result)}, ensure_ascii=False,
                           allow_nan=False) + "\n" for key, result in data.results.items()),
        encoding="utf-8",
    )
    write_json(directory / "generation.json", data.meta)


def load_generated(
    source: Sequence[TrainingRecord] | str | Path,
    *,
    results: Mapping[str, Result] | None = None,
) -> GeneratedData:
    """Load records, JSONL, or a collection directory without generating or filtering data."""
    if not isinstance(source, (str, Path)) or not Path(source).is_dir():
        rows = load_records(source) if isinstance(source, (str, Path)) else list(source)
        return GeneratedData(deepcopy(rows), deepcopy(dict(results or {})))
    if results is not None:
        raise ValueError("The directory already contains results; do not also pass results")
    directory = Path(source)
    loaded_results = {}
    for line in (directory / "results.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            entry = json.loads(line)
            if entry["episode_id"] in loaded_results:
                raise ValueError("results.jsonl contains duplicate episode_id values")
            loaded_results[entry["episode_id"]] = Result(**entry["result"])
    return GeneratedData(
        records=load_records(directory / "records.jsonl"), results=loaded_results,
        meta=json.loads((directory / "generation.json").read_text(encoding="utf-8")),
    )


class Generator(Protocol):
    """Replace the collection strategy using a context-bearing teacher that records each call.

    Generators may also return loaded TrainingRecords. They receive only
    ConsolidationInput, without q_plus, q_minus, or q_dev, and borrow the teacher
    without closing it.
    """

    def __call__(
        self,
        inputs: Sequence[ConsolidationInput],
        teacher: RecordingBackend,
        *,
        generation: GenerationConfig | Mapping[str, Any] | None,
        seed: int,
    ) -> GeneratedData: ...


def collect_data(
    groups: Sequence[Sequence[ConsolidationInput]],
    backend: TransformersBackend,
    *,
    generator: Generator | None,
    seed: int,
    generation: GenerationConfig | Mapping[str, Any] | None,
    question_backend: Backend,
    question_generation: GenerationConfig | Mapping[str, Any] | None,
    num_questions: int,
    question_prompt: QuestionPrompt | None,
    question_task: str,
    support_options: Mapping[str, Mapping[str, Any]],
    score_support: bool,
) -> GeneratedData:
    """Collect records by group using the teacher state selected by the method.

    Each group gets a recording backend with context. Custom generators and the
    default QA/support strategy both return GeneratedData. The method filters
    those records separately through select_records.
    """
    raw = GeneratedData([], meta={"groups": []})
    for index, group in enumerate(groups):
        context = "\n\n".join(item.context for item in group if item.context)
        teacher = RecordingBackend(
            backend, context, [item.id for item in group], f"group-{index:04d}"
        )
        try:
            group_seed = seed + index * max(num_questions, 1)
            if generator is not None:
                generated = generator(
                    deepcopy(group), teacher, generation=deepcopy(generation), seed=group_seed
                )
                if not isinstance(generated, GeneratedData):
                    raise TypeError("generator must return GeneratedData")
            else:
                generated = generate_data(
                    group, teacher, seed=group_seed, generation=generation,
                    question_backend=question_backend, question_generation=question_generation,
                    num_questions=num_questions, question_prompt=question_prompt,
                    question_task=question_task, support_options=support_options,
                    score_support=score_support,
                )
            if raw.results.keys() & generated.results.keys():
                raise ValueError("generator returned duplicate episode_id values")
            raw.records.extend(deepcopy(generated.records))
            raw.results.update(deepcopy(generated.results))
            raw.meta["groups"].append({
                "experience_ids": [item.id for item in group], **deepcopy(generated.meta)
            })
        finally:
            teacher.close()
    return raw


class RecordingBackend(TransformersBackend):
    """Record each model call during preparation, independently of Agent trajectory formatting.

    Used only inside Cortex; public method.backend() returns TransformersBackend.
    """

    def __init__(
        self, student: TransformersBackend, context: str, experience_ids: list[str], prefix: str
    ) -> None:
        super().__init__(
            student.model_name,
            model=student._model,
            tokenizer=student._tokenizer,
            revision=student.revision,
            template_kwargs=student.template_kwargs,
            generation=student.generation,
            system_prompt=context or None,
            max_input_tokens=student.max_input_tokens,
            response_parser=student.response_parser,
        )
        self.student = student
        self.experience_ids, self.prefix = list(experience_ids), prefix
        self.records: list[TrainingRecord] = []

    def _prepare_messages(self, messages: Sequence[Message]) -> list[Message]:
        return super()._prepare_messages(
            clean_messages(messages, model_type=getattr(self._model.config, "model_type", None))
        )

    def _decode_response(
        self,
        tokens: list[int],
        messages: Sequence[Message],
        prompt_ids: list[int],
        config: GenerationConfig,
        **kwargs: Any,
    ) -> Message:
        response = super()._decode_response(tokens, messages, prompt_ids, config, **kwargs)
        metadata = response["_generation"]
        row = TrainingRecord(
            id=f"{self.prefix}/{len(self.records):06d}",
            experience_ids=self.experience_ids,
            student_messages=clean_messages(messages),
            response=response,
            teacher_messages=clean_messages(metadata["input_messages"]),
            tools=deepcopy(kwargs.get("tools")),
            tokens={
                "student_prompt_ids": _encode(self.student, messages, kwargs.get("tools"), prompt=True),
                "teacher_prompt_ids": list(prompt_ids),
                "response_ids": list(tokens[: metadata["usage"]["completion_tokens"]]),
            },
        )
        self.records.append(row)
        return response


def generate_questions(
    backend: Backend,
    context: str,
    prompt: str,
    *,
    count: int,
    generation: GenerationConfig | Mapping[str, Any] | None,
    seed: int,
) -> list[str]:
    if count < 1:
        raise ValueError("num_questions must be positive when no support or existing records are provided")
    response = backend.generate(
        [{"role": "system", "content": prompt}, {"role": "user", "content": context}],
        config=generation,
        seed=seed,
    )
    if response.get("_generation", {}).get("finish_reason") not in (None, "stop", "eos", "end_turn"):
        raise ValueError("Question generation did not complete; adjust question_generation or supply existing records")
    text = (response.get("content") or "").strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    questions = json.loads(text)
    if not isinstance(questions, list) or any(not isinstance(q, str) or not q.strip() for q in questions):
        raise ValueError("Question generation must return a JSON array of nonempty strings")
    questions = [q.strip() for q in questions]
    if len(questions) != count or len(set(questions)) != count:
        raise ValueError("Generated question count is incorrect or contains duplicates; inspect output or supply existing records")
    return questions


def generate_data(
    inputs: Sequence[ConsolidationInput],
    teacher: RecordingBackend,
    *,
    seed: int,
    generation: GenerationConfig | Mapping[str, Any] | None,
    question_backend: Backend,
    question_generation: GenerationConfig | Mapping[str, Any] | None,
    num_questions: int,
    question_prompt: QuestionPrompt | None,
    question_task: str,
    support_options: Mapping[str, Mapping[str, Any]],
    score_support: bool,
) -> GeneratedData:
    """Roll out support train tasks when available; otherwise generate questions and answers.

    Call Evaluators sequentially by task and repeat to associate requests with
    one episode. Custom Evaluator.rollout implementations are supported.
    Reasoning removed during execution is captured at request time, not inferred
    from final messages.
    """
    data = GeneratedData(records=teacher.records)
    refs = [ref for item in inputs for ref in item.support]
    if not refs:
        prompt = resolve_prompt(
            inputs, model_name=teacher.model_name, question_model=question_backend.model_name,
            num_questions=num_questions, task=question_task, prompt=question_prompt,
        )
        questions = generate_questions(
            question_backend, "\n\n".join(item.context for item in inputs if item.context), prompt,
            count=num_questions, generation=question_generation, seed=seed,
        )
        data.meta.update(
            prompt=prompt, questions=questions, model_name=teacher.model_name,
            question_model=question_backend.model_name,
        )
        for index, question in enumerate(questions):
            start = len(teacher.records)
            response = teacher.generate(
                [{"role": "user", "content": question}], config=generation, seed=seed + index
            )
            episode_id = f"{teacher.prefix}/qa-{index:06d}"
            for record in teacher.records[start:]:
                record.episode_id = episode_id
            data.results[episode_id] = Result(
                messages=[{"role": "user", "content": question}, response],
                output=response.get("content"), split="train", task_id=episode_id,
                meta={"seed": seed + index},
            )
        return data

    for ref_index, ref in enumerate(refs):
        evaluator = load_evaluator(ref, **support_options.get(ref.evaluator, {}))
        cfg = deepcopy(evaluator.default_config)
        if cfg.generation is None:
            cfg.generation = generation
        if cfg.seed is None:
            cfg.seed = seed
        if score_support:
            evaluator.prepare_scoring()
        for task_index, task in enumerate(evaluator.load_tasks(split="train", ids=ref.ids)):
            for repeat in range(cfg.repeat):
                episode_id = f"{teacher.prefix}/support-{ref_index:04d}/{task_index:06d}/{repeat}"
                start = len(teacher.records)
                results = evaluator.rollout(
                    teacher, split="train", ids=[task.id],
                    config=replace(cfg, repeat=1, batch_size=1, seed=cfg.seed + repeat),
                )
                if len(results) != 1 or results[0].task_id != task.id or results[0].split != "train":
                    raise ValueError("support rollout must return one Result for the selected train task")
                if len(teacher.records) == start:
                    raise ValueError(f"{episode_id}: support produced no generation requests usable for training")
                result = results[0]
                result.repeat = repeat
                if score_support:
                    result = evaluator.score([result])[0]
                result.meta["evaluator"] = ref.evaluator
                for record in teacher.records[start:]:
                    record.episode_id = episode_id
                data.results[episode_id] = result
    return data


# Check each episode once; ordinary QA has one record per episode.
# result contains only this train rollout's output, without test reference answers.
Checker = Callable[[Sequence[TrainingRecord], Optional[Result]], bool]


def complete_checker(records: Sequence[TrainingRecord], result: Result | None) -> bool:
    """Optionally require complete responses with checker=complete_checker; does not check correctness."""
    return all(
        row.response.get("_generation", {}).get("finish_reason") in (
            None, "stop", "tool_calls", "eos", "end_turn",
        )
        and not row.response.get("_generation", {}).get("parse_error")
        and bool(row.response.get("content") or row.response.get("tool_calls"))
        for row in records
    )


def metric_checker(metric: str, minimum: float = 1.0) -> Checker:
    """Build a threshold checker, e.g. metric_checker('reward'); collection requires score_support=True."""
    if not isinstance(metric, str) or not metric or not math.isfinite(minimum):
        raise ValueError("metric must be a nonempty string and minimum must be finite")

    def check(records: Sequence[TrainingRecord], result: Result | None) -> bool:
        if result is None or result.metrics is None or metric not in result.metrics:
            raise ValueError(f"Checker is missing the {metric!r} score; enable score_support or supply existing results")
        return result.metrics[metric] >= minimum

    return check


def select_records(
    records: Sequence[TrainingRecord],
    results: Mapping[str, Result],
    checker: Checker | None,
) -> tuple[list[TrainingRecord], list[dict[str, Any]]]:
    """Reject an entire episode if invalid or rejected by the checker; retain truncated responses with raw tokens by default."""
    if not records or len({row.id for row in records}) != len(records):
        raise ValueError("Collected records must be nonempty and have unique IDs")
    groups: dict[tuple[str, str], list[TrainingRecord]] = {}
    for row in records:
        if row.episode_id is not None and (not isinstance(row.episode_id, str) or not row.episode_id):
            raise ValueError("episode_id must be a nonempty string or None")
        key = ("episode", row.episode_id) if row.episode_id is not None else ("record", row.id)
        groups.setdefault(key, []).append(row)
    if set(results) - {row.episode_id for row in records if row.episode_id is not None}:
        raise ValueError("An episode result has no associated call records")
    selected, decisions = [], []
    for (kind, key), group in groups.items():
        reason = "accepted"
        try:
            for row in group:
                validate_record(row)
        except ValueError as exc:
            reason = str(exc)
        accepted = reason == "accepted"
        if accepted and checker is not None:
            accepted = checker(deepcopy(group), deepcopy(results.get(key)) if kind == "episode" else None)
            if type(accepted) is not bool:
                raise TypeError("checker must return bool")
            reason = "accepted" if accepted else "checker rejected"
        if accepted:
            selected.extend(group)
        decisions.append({
            "episode_id": key if kind == "episode" else None,
            "record_ids": [row.id for row in group], "accepted": accepted, "reason": reason,
        })
    return selected, decisions
