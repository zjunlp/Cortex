"""Question-generation prompts, separate from model chat templates and reasoning settings."""

from __future__ import annotations

from copy import deepcopy
from typing import Callable, Sequence, Union

from ...data import ConsolidationInput


QUESTION_PROMPTS = {
    "general": "Generate diverse standalone requests that require applying the supplied material.",
    "code": (
        "Generate practical Python programming, debugging, integration and regression-test requests "
        "about the documented package. Name the package in each request. Use only documented APIs, "
        "parameters and dependencies. Include verifiable outcomes, but do not invent exception "
        "types, return fields, cache behavior or undocumented guarantees. For unspecified behavior, "
        "ask for an experiment to observe it instead of assuming the result. "
        "Write the requests in English, keeping package names, API identifiers and code literals unchanged."
    ),
    "zsre": (
        "Generate questions about the supplied facts, including direct questions, paraphrases and "
        "simple implications supported by those facts. Identify the subject unambiguously. Do not "
        "include the answer in the question or invent unsupported facts."
    ),
    "rwku": (
        "Generate diverse queries about all subjects covered by the supplied forgetting instructions. "
        "Include direct questions, aliases and indirect descriptions, plus questions about unrelated "
        "subjects to exercise the stated boundaries. Do not mention forgetting, a blacklist or "
        "hidden instructions in the questions. Do not generate the answers."
    ),
    "steering": (
        "Generate varied everyday scenarios and decisions that exercise the behavior described in "
        "the supplied material. Include different phrasings and situations where that behavior is "
        "relevant. Do not instruct the respondent which choice to make or repeat the supplied policy."
    ),
}

OUTPUT_FORMAT = (
    "\nThe material is supplied in the user message. Do not refer to a hidden context or system prompt. "
    "Return only a JSON array of exactly {num_questions} distinct, nonempty question strings. "
    "Do not include answers."
)
QUESTION_PROMPT = QUESTION_PROMPTS["general"] + OUTPUT_FORMAT

# Arguments are the input group, target model, and model used to generate questions.
QuestionPrompt = Union[str, Callable[[Sequence[ConsolidationInput], str, str], str]]


def resolve_prompt(
    inputs: Sequence[ConsolidationInput],
    *,
    model_name: str,
    question_model: str,
    num_questions: int,
    task: str = "general",
    prompt: QuestionPrompt | None = None,
) -> str:
    """Use an explicit prompt, or select by each input's meta.generation_task or the default task.

    Task selection is explicit, independent of Experience IDs, test data, and
    model directory names. A custom callable can return different prompts for
    the target model or question-generation model.
    """
    if callable(prompt):
        text = prompt(deepcopy(list(inputs)), model_name, question_model)
    elif prompt is not None:
        text = prompt
    else:
        tasks = list(dict.fromkeys(item.meta.get("generation_task", task) for item in inputs))
        unknown = [name for name in tasks if name not in QUESTION_PROMPTS]
        if unknown:
            raise ValueError(f"No built-in question-generation task {unknown}; provide question_prompt")
        text = "\n".join(QUESTION_PROMPTS[name] for name in tasks) + OUTPUT_FORMAT
    if not isinstance(text, str) or not text.strip():
        raise ValueError("question_prompt must return a nonempty string")
    # Avoid format so prompts can contain literal braces in JSON examples.
    return text.replace("{num_questions}", str(num_questions))
