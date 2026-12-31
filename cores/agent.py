"""A single agent with private history and text-based tool calls."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model import ModelClient, ModelClientError, TokenUsage, add_usage
from .protocol import ParsedTurn, ProtocolError, format_tool_result, parse_turn
from .tools import ToolExecutor, ToolRegistry


_PROTOCOL_PROMPT = """For each response, choose exactly one of the two formats below:
a single <tool_call>...</tool_call> block or a single <takeaway>...</takeaway>
block. Never include both formats or multiple blocks in the same response.

When you need to call a tool, output the call in the following format:
<tool_call>
{
  "name": "tool_name",
  "arguments": {
    "YOUR_PARAMETER_NAME": "YOUR_PARAMETER_VALUE"
  }
}
</tool_call>

Use a tool listed above and include all required arguments as valid JSON.

After completing the task, output the final answer required by your instructions in the following format:
<takeaway>
YOUR REQUIRED OUTPUT.
</takeaway>
"""

_FORMAT_REMINDER = """<system_reminder>
{json_error}

Your previous response could not be parsed. No tool call in that response
was executed.

Choose exactly one of the two formats below:

If you need to call a tool, send the call again using valid JSON:
<tool_call>
{
  "name": "tool_name",
  "arguments": {
    "YOUR_PARAMETER_NAME": "YOUR_PARAMETER_VALUE"
  }
}
</tool_call>

If you have finished, output the final answer required by your instructions in the following format:
<takeaway>
YOUR REQUIRED OUTPUT.
</takeaway>
Do not claim that actions in the rejected response were executed.
</system_reminder>
"""

_TURN_REMINDER = """<system_reminder>
Your interaction turns are running low. You have {remaining_turns} response
turns remaining before you must provide your final answer.
If you cannot complete the task within the remaining turns, promptly save
your work and findings to workspace files, including any code needed to
continue the work. Clearly state incomplete work and limitations in your
final report.
</system_reminder>
"""

_FINAL_REMINDER = """<system_reminder>
The turn limit has been reached. Do not call another tool.
Base your report on work confirmed by earlier tool results.
Output the final answer required by your instructions in the following format:
<takeaway>
YOUR REQUIRED OUTPUT.
</takeaway>
Do not claim that rejected tool calls were executed.
</system_reminder>
"""


class AgentError(RuntimeError):
    """An agent could not complete its current run."""


class AgentProtocolError(AgentError):
    """The model did not follow the agent text protocol."""


class AgentTurnLimitError(AgentError):
    """The forced final turn still requested a tool."""


@dataclass
class AgentSession:
    messages: list[dict[str, str]] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=lambda: TokenUsage(0, 0, 0))
    model_attempts: int = 0
    session_key: str | None = None
    task_root: Path | None = None
    _owner: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.task_root is not None:
            self.task_root = Path(self.task_root)
        if self.session_key is not None:
            parts = self.session_key.split(".", 1)
            if len(parts) != 2 or parts[0] not in {"decompose", "plan", "execute", "merge"}:
                raise ValueError(
                    "session_key must start with decompose., plan., execute., or merge."
                )
            if not parts[1] or "/" in parts[1] or "\\" in parts[1]:
                raise ValueError("session_key must contain a non-empty name")
        if (self.session_key is None) != (self.task_root is None):
            raise ValueError("session_key and task_root must be provided together")

    def record(
        self,
        *,
        message: dict[str, str] | None = None,
        usage: TokenUsage | None = None,
        model_attempts: int = 0,
    ) -> None:
        """Append one session event and persist the updated session statistics."""
        if message is not None:
            if set(message) != {"role", "content"}:
                raise ValueError("message must contain role and content")
            self.messages.append(message)
            if self.task_root is not None:
                path = self._messages_path()
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(message, ensure_ascii=False) + "\n")

        if usage is not None:
            self.usage = add_usage(self.usage, usage)
        if type(model_attempts) is not int or model_attempts < 0:
            raise ValueError("model_attempts must be a non-negative integer")
        self.model_attempts += model_attempts
        if usage is not None or model_attempts:
            self._write_usage()

    def _messages_path(self) -> Path:
        assert self.task_root is not None and self.session_key is not None
        category, name = self.session_key.split(".", 1)
        return self.task_root / "logs" / category / f"{name}.jsonl"

    def _write_usage(self) -> None:
        if self.task_root is None:
            return
        assert self.session_key is not None
        category, name = self.session_key.split(".", 1)
        path = self.task_root / "usage.json"
        data: dict[str, Any]
        if path.exists():
            with path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        else:
            data = {}
        data.setdefault(category, {})[name] = {
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "total_tokens": self.usage.total_tokens,
            },
            "model_attempts": self.model_attempts,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")


@dataclass(frozen=True)
class AgentResult:
    takeaway: str
    usage: TokenUsage
    model_attempts: int


class Agent:
    def __init__(
        self,
        instructions: str,
        model: ModelClient,
        tool_registry: ToolRegistry,
        allowed_tools: set[str],
        max_turns: int = 8,
        turn_reminder_threshold: int = 0,
    ) -> None:
        if not instructions.strip():
            raise ValueError("Agent instructions cannot be empty")
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("max_turns must be positive")
        if type(turn_reminder_threshold) is not int or turn_reminder_threshold < 0:
            raise ValueError("turn_reminder_threshold must be a non-negative integer")
        self._model = model
        self._allowed_tools = set(allowed_tools)
        self._executor = ToolExecutor(tool_registry)
        self._owner = object()
        try:
            descriptions = tool_registry.describe(self._allowed_tools)
        except KeyError as exc:
            raise ValueError(f"Unregistered allowed tool: {exc.args[0]}") from exc
        tools_section = (
            "## Available Tools\n\nYou have access to the following tools:\n"
            + json.dumps(descriptions, ensure_ascii=False, sort_keys=True)
            if descriptions
            else "## Available Tools\n\nNo tools are available."
        )
        self._system_message = {
            "role": "system",
            "content": "\n\n".join(
                (
                    "## Instructions\n\n" + instructions.strip(),
                    tools_section,
                    "## Output Protocol\n\n" + _PROTOCOL_PROMPT,
                )
            ),
        }
        self.max_turns = max_turns
        self.turn_reminder_threshold = turn_reminder_threshold

    def run(self, user_input: str, session: AgentSession | None = None) -> AgentResult:
        if not isinstance(user_input, str):
            raise TypeError("user_input must be a string")
        session = session if session is not None else AgentSession()
        if session._owner is None:
            if session.messages:
                raise AgentError("A non-empty session must belong to this Agent")
            session._owner = self._owner
            session.record(message=self._system_message.copy())
        elif session._owner is not self._owner:
            raise AgentError("This session belongs to a different Agent")
        session.record(message={"role": "user", "content": user_input})

        usage = TokenUsage(0, 0, 0)
        attempts = 0
        format_errors = 0

        def generate() -> str:
            nonlocal usage, attempts
            try:
                response = self._model.generate(session.messages.copy())
            except ModelClientError as exc:
                session.record(model_attempts=exc.attempts)
                raise
            attempts += response.attempts
            usage = add_usage(usage, response.usage)
            session.record(
                message={"role": "assistant", "content": response.text},
                usage=response.usage,
                model_attempts=response.attempts,
            )
            return response.text

        def finish(turn: ParsedTurn) -> AgentResult:
            if turn.tool_name is not None or turn.takeaway is None:
                raise AgentProtocolError("Expected a final response without a tool call")
            return AgentResult(turn.takeaway, usage, attempts)

        def append_turn_reminder(content: str, turn_number: int) -> str:
            remaining_turns = self.max_turns - turn_number
            if 0 < remaining_turns < self.turn_reminder_threshold:
                content += "\n\n" + _TURN_REMINDER.format(
                    remaining_turns=remaining_turns,
                )
            return content

        def force_final() -> AgentResult:
            session.record(message={"role": "user", "content": _FINAL_REMINDER})
            raw = generate()
            try:
                turn = parse_turn(raw)
            except ProtocolError as exc:
                raise AgentProtocolError("Invalid forced final response") from exc
            if turn.tool_name is not None:
                raise AgentTurnLimitError("Tool requested after the final-turn limit")
            return finish(turn)

        for turn_number in range(1, self.max_turns + 1):
            raw = generate()
            try:
                turn = parse_turn(raw)
            except ProtocolError as exc:
                cause = exc.__cause__
                is_json_error = isinstance(cause, json.JSONDecodeError)
                if not is_json_error:
                    format_errors += 1
                if turn_number == self.max_turns:
                    return force_final()
                if not is_json_error and format_errors > 2:
                    raise AgentProtocolError("Model repeatedly violated the protocol") from exc
                json_error = ""
                if is_json_error:
                    json_error = (
                        f"JSON parsing error: {cause.msg} "
                        f"(line {cause.lineno}, column {cause.colno})."
                    )
                reminder = _FORMAT_REMINDER.replace("{json_error}", json_error)
                reminder = append_turn_reminder(reminder, turn_number)
                session.record(message={"role": "user", "content": reminder})
                continue

            if turn.tool_name is None:
                return finish(turn)

            result = self._executor.execute(
                turn.tool_name, turn.arguments or {}, self._allowed_tools
            )
            content = format_tool_result(result)
            content = append_turn_reminder(content, turn_number)
            session.record(message={"role": "user", "content": content})
            if turn_number == self.max_turns:
                return force_final()

        raise AssertionError("Agent turn loop did not return or raise")
