"""LLM interface used by the agent core, with an Anthropic implementation and a scripted fake.

The agent only needs one operation: stream a turn given system blocks, message
history and tools, yielding text deltas and then a final result holding the
assistant content blocks (kept verbatim for the next request) and tool calls.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class TurnResult:
    text: str
    tool_calls: list[ToolCall]
    content: list[dict[str, Any]]  # assistant content blocks to append to history verbatim
    stop_reason: str = "end_turn"
    usage: dict[str, int] = field(default_factory=dict)
    first_token_ms: float | None = None


@dataclass
class TextDelta:
    text: str


StreamItem = TextDelta | TurnResult


class LLM(Protocol):
    def stream_turn(
        self, system: list[dict[str, Any]], messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AsyncIterator[StreamItem]: ...


class LLMError(RuntimeError):
    pass


class AnthropicLLM:
    """Claude via the Anthropic Python SDK, streaming with tool use and prompt caching."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        effort: str = "low",
        fast: bool = False,
        timeout_s: float = 8.0,
        max_tokens: int = 1024,
    ) -> None:
        import anthropic

        self._anthropic = anthropic
        kwargs: dict[str, Any] = {"timeout": timeout_s, "max_retries": 0}
        if api_key:
            kwargs["api_key"] = api_key
        self.client = anthropic.AsyncAnthropic(**kwargs)
        self.model = model
        self.effort = effort
        self.fast = fast
        self.max_tokens = max_tokens

    async def stream_turn(self, system, messages, tools):  # type: ignore[override]
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "tools": [{**t, "strict": True} for t in tools],
            "output_config": {"effort": self.effort},
        }
        if self.fast:
            params["speed"] = "fast"
        started = time.perf_counter()
        first_ms: float | None = None
        try:
            async with self.client.messages.stream(**params) as stream:
                async for event in stream:
                    if event.type == "text":
                        if first_ms is None:
                            first_ms = (time.perf_counter() - started) * 1000
                        yield TextDelta(event.text)
                final = await stream.get_final_message()
        except self._anthropic.APIError as exc:  # connection, status and timeout errors
            raise LLMError(str(exc)) from exc

        if final.stop_reason == "refusal":
            raise LLMError("model refused")
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in final.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(block.id, block.name, dict(block.input or {})))
        if final.stop_reason == "max_tokens":
            calls = []  # a truncated tool input must not run
        usage = final.usage
        yield TurnResult(
            text="".join(text_parts),
            tool_calls=calls,
            content=[b.model_dump(exclude_none=True) for b in final.content],
            stop_reason=final.stop_reason or "end_turn",
            usage={
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
                "cache_write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
            },
            first_token_ms=first_ms,
        )


# ---------------------------------------------------------------- fakes


ScriptFn = Callable[[list[dict[str, Any]]], tuple[str, list[tuple[str, dict[str, Any]]]]]


class ScriptedLLM:
    """Deterministic stand-in for tests and CI. Never touches the network.

    `script` receives the message history and returns (spoken text, [(tool, input), ...]).
    """

    def __init__(self, script: ScriptFn, delay_s: float = 0.0, fail_times: int = 0,
                 chunk_delay_s: float = 0.0) -> None:
        self.script = script
        self.delay_s = delay_s
        self.chunk_delay_s = chunk_delay_s
        self.fail_times = fail_times
        self.calls = 0
        self._n = 0

    async def stream_turn(self, system, messages, tools):  # type: ignore[override]
        self.calls += 1
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise LLMError("scripted failure")
        text, tool_specs = self.script(messages)
        for word in text.split(" "):
            if self.chunk_delay_s:
                await asyncio.sleep(self.chunk_delay_s)
            yield TextDelta(word + " ")
        content: list[dict[str, Any]] = []
        if text:
            content.append({"type": "text", "text": text})
        calls = []
        for name, inp in tool_specs:
            self._n += 1
            tid = f"toolu_fake_{self._n}"
            calls.append(ToolCall(tid, name, inp))
            content.append({"type": "tool_use", "id": tid, "name": name, "input": inp})
        yield TurnResult(text=text, tool_calls=calls, content=content,
                         stop_reason="tool_use" if calls else "end_turn", first_token_ms=1.0)


def last_user_text(messages: list[dict[str, Any]]) -> str:
    """Plain caller text of the latest user message, without system notes in brackets."""
    for msg in reversed(messages):
        if msg["role"] != "user":
            continue
        content = msg["content"]
        if isinstance(content, str):
            return content
        texts = [b.get("text", "") for b in content if b.get("type") == "text"]
        return " ".join(t for t in texts if not t.startswith("["))
    return ""
