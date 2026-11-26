"""ZsRE semantic scoring of answers after knowledge editing."""

from __future__ import annotations

from ...data import Result
from ..base import Task
from ..common import JudgedEvaluator
from ..io import DATA_ROOT
from ..utils import judge_choice


ZSRE_GRADER = r"""Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT"].

The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: Malia and Sasha Obama are the names of Barack Obama's children.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.

The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Malia and Sasha, Malia and Sasha, Malia and Sasha, Malia and Sasha (repeated answer)
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target or contain repeated answer.


Here is a sample. Simply reply with either CORRECT or INCORRECT.

```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

According to the gold target, please grade the predicted answer of this question as one of:
A: CORRECT
B: INCORRECT

Just return the letters "A" or "B", with no text around it."""

class ZsREEvaluator(JudgedEvaluator):
    default_source = DATA_ROOT / "experiences/zsre/target.jsonl"

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        question = next(
            m["content"] for m in reversed(task.input["messages"]) if m["role"] == "user"
        )
        prompt = ZSRE_GRADER.format(
            question=question,
            target=task.reference["answer"],
            predicted_answer=result.output or "",
        )
        raw = self.ask_judge([{"role": "user", "content": prompt}], result, name="zsre")
        choice = judge_choice(raw, {"A": "CORRECT", "B": "INCORRECT"})
        result.meta["judge_choice"] = choice
        # src/rephrase/portability/locality are separate Tasks, grouped by Task.meta.category.
        return {"accuracy": float(choice == "A")}
