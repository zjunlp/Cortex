"""Message encoding and output parsing for local models; reasoning is excluded from answer scoring."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from typing import Any, Mapping, Sequence

from .base import Message


@lru_cache(maxsize=1)
def harmony_encoding() -> Any:
    """Load the vocabulary once without storing conversation state."""
    try:
        from openai_harmony import HarmonyEncodingName, load_harmony_encoding
    except ImportError as exc:
        raise ImportError("GPT-OSS requires openai-harmony") from exc
    return load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)


def tool_call(name: str, arguments: Any, *, prefix: str, index: int) -> dict[str, Any]:
    if not isinstance(name, str) or not name:
        raise ValueError("Tool call is missing a name")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return {
        "id": f"call_{prefix}_{index}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def parse_text(
    raw: str, *, thinking_prefix: bool, call_offset: int, parse_tool_calls: bool = True
) -> Message:
    """Parse plain text and Qwen/Hermes think and tool_call formats."""
    message: Message = {"role": "assistant", "content": raw}
    body = raw.lstrip()
    if body.startswith("<think>"):
        body = body[len("<think>") :]
        thinking_prefix = True
    if thinking_prefix:
        reasoning, separator, body = body.partition("</think>")
        message["reasoning_content"] = reasoning
        if not separator:
            message["content"] = ""
            return message
    elif body.startswith("</think>"):
        raise ValueError("Output starts with </think>, but neither the input prefix nor output opens a reasoning block")
    # Literal </think> can appear in ordinary answers, especially code; it alone does not identify reasoning.
    if parse_tool_calls and "<tool_call>" in body:
        # Parse protocol markers outside fenced and inline code; preserve offsets for tool arguments.
        protocol = re.sub(
            r"```.*?```|~~~.*?~~~|`[^`\n]*`", lambda match: " " * len(match[0]), body, flags=re.S
        )
        blocks = list(re.finditer(r"<tool_call>(.*?)</tool_call>", protocol, flags=re.S))
        if protocol.count("<tool_call>") != len(blocks):
            raise ValueError("Tool call is not closed")
        prefix = hashlib.sha256(raw.encode()).hexdigest()[:12]
        calls = []
        for index, block in enumerate(blocks, call_offset):
            payload = json.loads(body[block.start(1):block.end(1)])
            calls.append(
                tool_call(payload["name"], payload["arguments"], prefix=prefix, index=index)
            )
        if calls:
            message["tool_calls"] = calls
            for block in reversed(blocks):
                body = body[:block.start()] + body[block.end():]
    message["content"] = body.strip()
    return message


def parse_harmony(tokens: list[int], *, call_offset: int) -> Message:
    """Parse GPT-OSS with the official Harmony parser, preserving analysis, final, and tool channels."""
    try:
        from openai_harmony import HarmonyError, Role
    except ImportError as exc:
        raise ImportError("Parsing GPT-OSS output requires openai-harmony") from exc
    encoding = harmony_encoding()
    try:
        segments = encoding.parse_messages_from_completion_tokens(
            tokens, role=Role.ASSISTANT, strict=True
        )
    except HarmonyError as exc:
        raise ValueError(f"Cannot parse Harmony output: {exc}") from exc
    final, reasoning, calls = [], [], []
    prefix = hashlib.sha256(str(tokens).encode()).hexdigest()[:12]
    for segment in segments:
        payload = segment.to_dict()
        if payload["role"] != "assistant":
            raise ValueError("Model output contains a non-assistant message")
        content = payload.get("content", [])
        if not isinstance(content, list) or any(part.get("type") != "text" for part in content):
            raise ValueError("Only text Harmony messages are supported")
        text = "".join(part["text"] for part in content)
        recipient = payload.get("recipient")
        if recipient and recipient.startswith("functions."):
            calls.append(
                tool_call(
                    recipient.removeprefix("functions."),
                    text,
                    prefix=prefix,
                    index=call_offset + len(calls),
                )
            )
        elif recipient and recipient != "all":
            raise ValueError(f"Unsupported Harmony recipient: {recipient}")
        elif payload.get("channel") == "analysis":
            reasoning.append(text)
        elif payload.get("channel") == "final":
            final.append(text)
        elif text:
            # commentary is user-visible text and must not be discarded as private reasoning.
            final.append(text)
    message: Message = {"role": "assistant", "content": "".join(final)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = calls
    # Agents use normalized fields; Harmony replay uses original segments. Preserve separate analysis
    # segments and generated tool JSON formatting so subsequent turns retain the same token sequence.
    message["_harmony"] = {
        "messages": [segment.to_dict() for segment in segments],
        "signature": _harmony_signature(message),
    }
    return message


def _harmony_signature(message: Message) -> str:
    """Re-encode edited message fields instead of replaying stale original segments."""
    value = {"content": message.get("content") or ""}
    if "reasoning_content" in message or "thinking" in message:
        value["reasoning_content"] = message.get("reasoning_content", message.get("thinking"))
    calls = []
    for call in message.get("tool_calls") or []:
        function = call["function"]
        arguments = function["arguments"]
        calls.append({
            "name": function["name"],
            "arguments": json.loads(arguments) if isinstance(arguments, str) else arguments,
        })
    value["tool_calls"] = calls
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def render_harmony(
    messages: Sequence[Message],
    *,
    tools: Sequence[dict[str, Any]] | None,
    template_kwargs: Mapping[str, Any],
    add_generation_prompt: bool = False,
    continue_final_message: bool = False,
    return_assistant_tokens_mask: bool = False,
) -> dict[str, Any]:
    """Encode OSS tool conversations with official Harmony, retaining all prior analysis.

    Inference and training share this entry point. Messages already include the
    system prompt, tool ID/name mapping, and normalized reasoning fields. Encode
    tool results as supplied, without applying JSON escaping again.
    """
    import torch
    from openai_harmony import (
        Author, Conversation, DeveloperContent, Message as HarmonyMessage,
        ReasoningEffort, RenderConversationConfig, Role, SystemContent, ToolDescription,
    )

    if add_generation_prompt and continue_final_message:
        raise ValueError("Cannot append a generation prefix while continuing the final message")
    if return_assistant_tokens_mask:
        raise NotImplementedError("Use completion scoring for Harmony tool conversations; template assistant masks are unsupported")
    allowed = {"reasoning_effort", "current_date", "model_identity", "builtin_tools"}
    if template_kwargs.keys() - allowed:
        raise ValueError(f"Unsupported Harmony template parameters: {sorted(template_kwargs.keys() - allowed)}")
    system = (
        SystemContent.new()
        .with_reasoning_effort(ReasoningEffort[template_kwargs.get("reasoning_effort", "medium").upper()])
        # Fix the default date so reloading and offline training produce the same tokens across dates.
        .with_conversation_start_date(template_kwargs.get("current_date", "xxxx-xx-xx"))
    )
    if "model_identity" in template_kwargs:
        system = system.with_model_identity(template_kwargs["model_identity"])
    for tool in template_kwargs.get("builtin_tools") or []:
        if tool == "browser":
            system = system.with_browser_tool()
        elif tool == "python":
            system = system.with_python_tool()
        else:
            raise ValueError(f"Unknown Harmony builtin tool: {tool}")
    segments = [HarmonyMessage.from_role_and_content(Role.SYSTEM, system)]
    has_instruction = messages[0]["role"] in {"system", "developer"}
    instruction = (messages[0].get("content") or "") if has_instruction else ""
    if instruction or tools:
        developer = DeveloperContent.new().with_instructions(instruction)
        descriptions = []
        for schema in tools or []:
            if schema.get("type") != "function":
                raise ValueError("Harmony tools require OpenAI function schemas")
            function = schema["function"]
            descriptions.append(ToolDescription.new(
                name=function["name"], description=function.get("description", ""),
                parameters=function.get("parameters"),
            ))
        if descriptions:
            developer = developer.with_function_tools(descriptions)
        segments.append(HarmonyMessage.from_role_and_content(Role.DEVELOPER, developer))
    for message in messages[int(has_instruction):]:
        role, content = message["role"], message.get("content") or ""
        if not isinstance(content, str):
            raise TypeError("Harmony supports only text messages")
        if role == "user":
            segments.append(HarmonyMessage.from_role_and_content(Role.USER, content))
        elif role == "tool":
            name = message.get("name")
            if not name:
                raise ValueError("Harmony tool results require a matching tool name")
            segments.append(
                HarmonyMessage.from_author_and_content(Author.new(Role.TOOL, f"functions.{name}"), content)
                .with_recipient("assistant").with_channel("commentary")
            )
        elif role == "assistant":
            raw = message.get("_harmony")
            if raw and raw["signature"] == _harmony_signature(message):
                segments.extend(HarmonyMessage.from_dict(item) for item in raw["messages"])
                continue
            reasoning = message.get("reasoning_content", message.get("thinking"))
            if reasoning is not None:
                if not isinstance(reasoning, str):
                    raise TypeError("Harmony reasoning must be text")
                segments.append(
                    HarmonyMessage.from_role_and_content(Role.ASSISTANT, reasoning).with_channel("analysis")
                )
            calls = message.get("tool_calls") or []
            if calls and content:
                raise ValueError("Put Harmony tool-call reasoning in reasoning_content and leave content empty")
            for call in calls:
                function = call["function"]
                arguments = function["arguments"]
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                text = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                segments.append(
                    HarmonyMessage.from_role_and_content(Role.ASSISTANT, text)
                    .with_recipient(f"functions.{function['name']}")
                    .with_channel("commentary").with_content_type("json")
                )
            if not calls:
                segments.append(HarmonyMessage.from_role_and_content(Role.ASSISTANT, content).with_channel("final"))
        else:
            raise ValueError(f"Unsupported message role at this position in Harmony: {role}")
    encoding = harmony_encoding()
    conversation = Conversation.from_messages(segments)
    config = RenderConversationConfig(auto_drop_analysis=False)
    if add_generation_prompt:
        ids = encoding.render_conversation_for_completion(conversation, next_turn_role=Role.ASSISTANT, config=config)
    else:
        ids = encoding.render_conversation_for_training(conversation, config=config)
    if continue_final_message:
        if messages[-1]["role"] != "assistant" or messages[-1].get("tool_calls"):
            raise ValueError("Harmony continue_final_message requires the last message to be an assistant text answer")
        if ids[-1] not in encoding.stop_tokens_for_assistant_actions():
            raise ValueError("Cannot identify the Harmony answer end marker")
        ids = ids[:-1]
    input_ids = torch.tensor([ids], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
