"""ALFWorld text interaction with a separate environment lifecycle for each task."""

from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..backends import Backend, Message
from ..data import Result
from .base import Agent

if TYPE_CHECKING:
    from transformers import GenerationConfig


DEFAULT_PROMPT = (
    "You are an agent in a household environment. Complete the task described in the observation. "
    "At each turn, reply with <thought>your reasoning</thought><action>one command</action>. "
    "Use the object and location names exactly as observed. "
    "Commands include: look; inventory; go to LOCATION; open OBJECT; close OBJECT; "
    "take OBJECT from LOCATION; move OBJECT to LOCATION; use OBJECT; "
    "clean OBJECT with OBJECT; heat OBJECT with OBJECT; cool OBJECT with OBJECT."
)


class AlfworldAgent(Agent):
    def __init__(
        self,
        *,
        data_root: str | Path | None = None,
        max_steps: int = 100,
        system_prompt: str = DEFAULT_PROMPT,
    ) -> None:
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string")
        default_root = os.environ.get("ALFWORLD_DATA", str(Path.home() / ".cache/alfworld"))
        self.data_root = (
            Path(data_root if data_root is not None else default_root).expanduser().resolve()
        )
        self.max_steps = max_steps
        self.system_prompt = system_prompt

    def _open_environment(self, gamefile: Path) -> Any:
        """Open one game with the official wrappers and a local environment instance."""
        try:
            import textworld
            from alfworld.agents.environment.alfred_tw_env import (
                AlfredDemangler,
                AlfredInfos,
            )
            from textworld.gym.envs import TextworldBatchGymEnv
        except ImportError as exc:
            raise ImportError("ALFWorld requires alfworld, textworld, and downloaded game assets") from exc
        return TextworldBatchGymEnv(
            gamefiles=[str(gamefile)],
            batch_size=1,
            asynchronous=False,
            auto_reset=False,
            request_infos=textworld.EnvInfos(won=True, extras=["gamefile"]),
            max_episode_steps=self.max_steps,
            wrappers=[AlfredDemangler(shuffle=False), AlfredInfos],
        )

    def run(
        self,
        backend: Backend,
        task_input: Mapping[str, Any],
        *,
        generation: GenerationConfig | Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> Result:
        native = task_input.get("native")
        if not isinstance(native, Mapping) or not isinstance(native.get("gamefile"), str):
            raise ValueError("ALFWorld requires input.native.gamefile")
        gamefile = (self.data_root / native["gamefile"]).resolve()
        if self.data_root not in gamefile.parents or not gamefile.is_file():
            raise ValueError(f"gamefile must point to an existing file inside data_root: {gamefile}")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("ALFWorld seed must be an integer in [0, 2**32)")
        messages: list[Message] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        environment = self._open_environment(gamefile)
        try:
            if seed is not None:
                environment.seed(seed)
            observations, _ = environment.reset()
            # Use the environment observation as input; the dataset goal is for inspection.
            messages.append(
                {"role": "user", "content": f"<observation>{observations[0]}</observation>"}
            )
            success, done, score = False, False, 0.0
            output = ""
            actions = []
            for step in range(self.max_steps):
                response = backend.generate(
                    deepcopy(messages),
                    config=generation,
                    seed=None if seed is None else seed + step,
                )
                if response.get("role") != "assistant" or response.get("tool_calls"):
                    raise ValueError("ALFWorld accepts text <action> commands, not API tool_calls")
                output = response.get("content") or ""
                if not isinstance(output, str):
                    raise TypeError("ALFWorld response content must be a string")
                messages.append(response)
                matches = re.findall(r"<action>(.*?)</action>", output, flags=re.S)
                action = matches[0].strip() if len(matches) == 1 else ""
                if not action or "\n" in action:
                    observation = "Return exactly one command inside <action>...</action>. The task is not completed."
                    actions.append(None)
                else:
                    observations, scores, dones, infos = environment.step([action])
                    score, done = float(scores[0]), bool(dones[0])
                    success = bool(infos["won"][0])
                    observation = observations[0]
                    actions.append(action)
                messages.append(
                    {"role": "user", "content": f"<observation>{observation}</observation>"}
                )
                if done or success:
                    break
            return Result(
                messages=messages,
                output=output,
                meta={
                    "success": success,
                    "score": score,
                    "steps": len(actions),
                    "actions": actions,
                    "termination": "success"
                    if success
                    else "environment_done"
                    if done
                    else "max_steps",
                    "gamefile": native["gamefile"],
                    "max_steps": self.max_steps,
                    "data_root": str(self.data_root),
                    "seed": seed,
                },
            )
        finally:
            environment.close()
