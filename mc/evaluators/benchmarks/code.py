"""Extract code and run reference tests through an explicitly enabled executor."""

from __future__ import annotations

from collections import deque
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from threading import Thread
from typing import Any, Callable, Mapping

from ...agents import Agent
from ...data import Result
from ..common import ChatEvaluator
from ..io import DATA_ROOT
from ..base import EvalConfig, Task


def extract_code(text: str) -> str:
    blocks = re.findall(r"```([^\n`]*)\n(.*?)```", text, flags=re.S)
    python_blocks = [
        body for language, body in blocks if language.strip().lower() in {"python", "py", "python3"}
    ]
    candidates = python_blocks or [body for _, body in blocks]
    return max(candidates, key=len).strip() if candidates else text.strip()


def _kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _run_python(
    code: str,
    tests: str,
    *,
    python: str,
    runner: str,
    timeout: float,
    root: str | None,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Run local POSIX subprocesses; callers provide the isolated execution environment."""
    with tempfile.TemporaryDirectory(prefix="mc-code-", dir=root) as directory:
        path = Path(directory)
        (path / "submission.py").write_text(code, encoding="utf-8")
        (path / "test_submission.py").write_text(tests, encoding="utf-8")
        command = (
            [python, "test_submission.py"]
            if runner == "script"
            else [
                python,
                "-m",
                "pytest",
                "-q",
                "--disable-warnings",
                "test_submission.py",
            ]
        )
        process_env = {**os.environ, **env, "PYTHONDONTWRITEBYTECODE": "1"}
        process = subprocess.Popen(
            command,
            cwd=directory,
            env=process_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        # Drain output continuously and retain its tail to avoid blocked pipes or unbounded logs.
        tail: deque[bytes] = deque(maxlen=4)

        def read_output() -> None:
            while chunk := process.stdout.read(4096):
                tail.append(chunk)

        reader = Thread(target=read_output, daemon=True)
        reader.start()
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            # Clean up process-group children and inherited output pipes even after the parent exits.
            _kill_group(process)
            process.wait()
            reader.join(timeout=2)
            if reader.is_alive():
                raise RuntimeError("Output pipes remain open after code execution exits; use an isolated executor")
            process.stdout.close()
        log = b"".join(tail)[-6000:].decode("utf-8", errors="replace")
        if not timed_out and runner == "pytest" and process.returncode in (3, 4, 5):
            raise RuntimeError(
                f"pytest could not run the reference tests (exit code {process.returncode}):\n{log}"
            )
        return {
            "passed": process.returncode == 0 and not timed_out,
            "returncode": process.returncode,
            "timed_out": timed_out,
            "output": log,
        }


class CodeEvaluator(ChatEvaluator):
    """Execute code when scoring.enabled=True; executor can use a container or remote sandbox.

    A custom executor(code, tests) returns {"passed": bool, ...}; other fields
    are saved as diagnostics. The built-in executor expects an isolated POSIX
    environment with the task dependencies installed.
    """

    default_source = DATA_ROOT / "experiences/code/target.jsonl"
    primary_metric = "pass"

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        scoring: Mapping[str, Any] | None = None,
        executor: Callable[[str, str], Mapping[str, Any]] | None = None,
        agent: Agent | Mapping[str, Any] | None = None,
        default_config: EvalConfig | None = None,
    ) -> None:
        options = dict(scoring or {})
        self.enabled = options.pop("enabled", False)
        self.runner = options.pop("runner", "script")
        self.python = str(options.pop("python", sys.executable))
        self.timeout = float(options.pop("timeout", 10))
        self.root = options.pop("root", None)
        self.env = dict(options.pop("env", {}))
        if options:
            raise ValueError(f"Unknown Code scoring parameters: {sorted(options)}")
        if type(self.enabled) is not bool or self.runner not in {"script", "pytest"}:
            raise ValueError("scoring requires enabled: bool and runner=script/pytest")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be a finite positive number")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in self.env.items()):
            raise TypeError("scoring.env keys and values must be strings")
        self.executor = executor
        super().__init__(source, agent=agent, default_config=default_config)

    def prepare_scoring(self) -> None:
        if not self.enabled:
            raise ValueError("Code scoring requires scoring={'enabled': True}; use rollout() for generation alone")
        if self.executor is not None:
            return
        if os.name != "posix":
            raise RuntimeError("The built-in Code executor requires POSIX; supply an executor on other platforms")
        executable = shutil.which(self.python)
        if executable is None:
            raise FileNotFoundError(f"Code execution Python is missing or not executable: {self.python}")
        self.python = str(Path(executable).resolve())
        if self.runner == "pytest":
            check = subprocess.run(
                [self.python, "-c", "import pytest"],
                env=dict(os.environ, **self.env),
                capture_output=True,
                timeout=self.timeout,
            )
            if check.returncode:
                raise RuntimeError(f"Code execution Python does not have a working pytest installation: {self.python}")

    def score_one(self, task: Task, result: Result) -> dict[str, float]:
        if not self.enabled:
            self.prepare_scoring()
        tests = task.reference["tests"]
        if not isinstance(tests, str) or not tests.strip():
            raise ValueError(f"{task.id}: code tasks require nonempty reference.tests")
        code = extract_code(result.output or "")
        if self.executor is None:
            record = _run_python(
                code,
                tests,
                python=self.python,
                runner=self.runner,
                timeout=self.timeout,
                root=self.root,
                env=self.env,
            )
        else:
            record = dict(self.executor(code, tests))
        if type(record.get("passed")) is not bool:
            raise ValueError("Code executors must return passed: bool; an empty result does not indicate failure")
        result.meta["execution"] = record
        return {"pass": float(record["passed"])}
