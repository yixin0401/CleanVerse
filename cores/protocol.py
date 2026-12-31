"""The text protocol used between an agent and its model."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from xml.sax.saxutils import escape

from json_repair import repair_json


class ProtocolError(ValueError):
    """The model did not produce a valid agent turn."""


@dataclass(frozen=True)
class ParsedTurn:
    tool_name: str | None
    arguments: dict[str, Any] | None
    takeaway: str | None


def parse_turn(raw: str) -> ParsedTurn:
    """Extract one tool call or takeaway, ignoring surrounding text."""
    elements = re.findall(r"<(tool_call|takeaway)>(.*?)</\1>", raw, re.DOTALL)
    if len(elements) != 1:
        raise ProtocolError("Expected one complete tool_call or takeaway element")
    tag, content = elements[0]
    if tag == "takeaway":
        return ParsedTurn(None, None, content)

    call_text = content.strip()
    if not call_text:
        raise ProtocolError("tool_call cannot be empty")

    def reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON constant: {value}")

    try:
        try:
            call = json.loads(call_text, parse_constant=reject_constant)
        except json.JSONDecodeError:
            repaired_text = repair_json(call_text)
            call = json.loads(repaired_text, parse_constant=reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ProtocolError("tool_call must contain valid JSON") from exc
    if not isinstance(call, dict):
        raise ProtocolError("tool_call must contain a JSON object")
    name = call.get("name")
    arguments = call.get("arguments")
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        raise ProtocolError("tool_call requires a name and object arguments")
    return ParsedTurn(name, arguments, None)


def format_tool_result(result: str) -> str:
    """Keep tool data from becoming protocol tags in the user message."""
    return f"<tool_result>{escape(result)}</tool_result>"
