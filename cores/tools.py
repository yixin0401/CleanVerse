"""Tool registration, argument validation, and execution."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable


_LOG = logging.getLogger(__name__)
_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}
_SCHEMA_KEYS = {"type", "properties", "required", "items", "enum"}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not isinstance(tool.name, str) or not tool.name.strip() or tool.name in self._tools:
            raise ValueError(f"Invalid or duplicate tool name: {tool.name!r}")
        if not isinstance(tool.description, str):
            raise TypeError("Tool description must be a string")
        if not callable(tool.handler):
            raise TypeError("Tool handler must be callable")
        _check_schema(tool.parameters, root=True)
        try:
            json.dumps(tool.parameters, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Tool parameter schema must be JSON serializable") from exc
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def describe(self, names: set[str]) -> list[dict[str, Any]]:
        descriptions = []
        for name in sorted(names):
            tool = self.get(name)
            descriptions.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
            )
        return descriptions


class ToolExecutor:
    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def execute(self, name: str, arguments: dict[str, Any], allowed: set[str]) -> str:
        if name not in allowed:
            return _error("tool_not_allowed", f"Tool {name!r} is not available")
        try:
            tool = self._registry.get(name)
        except KeyError:
            return _error("unknown_tool", f"Unknown tool: {name!r}")
        try:
            _validate(tool.parameters, arguments)
        except ValueError as exc:
            return _error("invalid_arguments", str(exc))
        try:
            result = tool.handler(arguments)
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False, allow_nan=False)
        except Exception:
            _LOG.exception("Tool %s failed", name)
            return _error("tool_error", f"Tool {name!r} failed")


def _error(code: str, message: str) -> str:
    return json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False)


def _check_schema(schema: Any, *, root: bool = False) -> None:
    if not isinstance(schema, dict) or set(schema) - _SCHEMA_KEYS:
        raise ValueError("Unsupported tool parameter schema")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _TYPES or (root and kind != "object"):
        raise ValueError("Tool parameters require supported JSON types and an object root")
    if "enum" in schema:
        options = schema["enum"]
        if not isinstance(options, list) or not options:
            raise ValueError("enum must be a non-empty list")
    if kind == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not all(
            isinstance(key, str) for key in properties
        ):
            raise ValueError("properties must be an object")
        if not isinstance(required, list) or not all(
            isinstance(key, str) and key in properties for key in required
        ):
            raise ValueError("required must list declared properties")
        for child in properties.values():
            _check_schema(child)
    elif "properties" in schema or "required" in schema:
        raise ValueError("properties and required are only valid for objects")
    if kind == "array":
        if "items" in schema:
            _check_schema(schema["items"])
    elif "items" in schema:
        raise ValueError("items is only valid for arrays")


def _validate(schema: dict[str, Any], value: Any, path: str = "arguments") -> None:
    kind = schema["type"]
    matches = {
        "object": lambda: isinstance(value, dict),
        "array": lambda: isinstance(value, list),
        "string": lambda: isinstance(value, str),
        "integer": lambda: type(value) is int,
        "number": lambda: type(value) in (int, float),
        "boolean": lambda: type(value) is bool,
        "null": lambda: value is None,
    }[kind]()
    if not matches:
        raise ValueError(f"{path} must be {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} must be one of {schema['enum']!r}")
    if kind == "object":
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise ValueError(f"{path}.{key} is required")
        for key, item in value.items():
            if key not in properties:
                raise ValueError(f"{path}.{key} is not allowed")
            _validate(properties[key], item, f"{path}.{key}")
    elif kind == "array" and "items" in schema:
        for index, item in enumerate(value):
            _validate(schema["items"], item, f"{path}[{index}]")
