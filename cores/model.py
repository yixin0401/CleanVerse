"""A small model API boundary with usage accounting and bounded retries."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any, Protocol, TypedDict
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import yaml


class Message(TypedDict):
    role: str
    content: str | list[dict[str, Any]]


_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 524}
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


def add_usage(total: TokenUsage, current: TokenUsage | None) -> TokenUsage:
    current = current or TokenUsage()

    def add(left: int | None, right: int | None) -> int | None:
        return left + right if left is not None and right is not None else None

    return TokenUsage(
        add(total.input_tokens, current.input_tokens),
        add(total.output_tokens, current.output_tokens),
        add(total.total_tokens, current.total_tokens),
    )


@dataclass(frozen=True)
class ModelResponse:
    text: str
    usage: TokenUsage | None
    attempts: int


class ModelClientError(Exception):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        attempts: int,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.attempts = attempts
        self.status_code = status_code


class ModelClient(Protocol):
    def generate(self, messages: list[Message]) -> ModelResponse: ...


@dataclass(frozen=True)
class ModelClientConfig:
    base_url: str
    model: str
    api_key: str | None = None
    timeout_seconds: float = 30.0
    max_retries: int = 2
    backoff_seconds: float = 0.5
    max_retry_wait_seconds: float = 30.0
    additional_args: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("base_url is required")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model is required")
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("api_key must be a string or null")
        if not isinstance(self.additional_args, dict):
            raise ValueError("additional_args must be a mapping")
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be a full HTTP(S) URL")
        if "?" in self.base_url or "#" in self.base_url:
            raise ValueError("base_url cannot contain a query or fragment")
        for name in ("timeout_seconds", "backoff_seconds", "max_retry_wait_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if value < 0 or (name == "timeout_seconds" and value == 0):
                raise ValueError(f"{name} must be non-negative; timeout must be positive")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")

    @property
    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        return base if base.endswith("/chat/completions") else base + "/chat/completions"

    @classmethod
    def from_yaml(cls, path: str | Path = _DEFAULT_CONFIG_PATH) -> ModelClientConfig:
        try:
            with Path(path).open(encoding="utf-8") as source:
                data = yaml.safe_load(source)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}") from exc
        if not isinstance(data, dict):
            raise ValueError("config.yaml must contain a mapping")
        if any(not isinstance(key, str) for key in data):
            raise ValueError("Model config keys must be strings")
        data.pop("workspace", None)
        data.pop("system", None)
        data.pop("system_one", None)
        allowed = {
            "base_url",
            "api_key",
            "model",
            "timeout_seconds",
            "max_retries",
            "backoff_seconds",
            "max_retry_wait_seconds",
            "additional_args",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown model config keys: {sorted(unknown)}")
        missing = {"base_url", "api_key", "model"} - set(data)
        if missing:
            raise ValueError(f"Missing model config keys: {sorted(missing)}")
        return cls(**data)


class HttpModelClient:
    """Calls an OpenAI-compatible chat completions endpoint directly."""

    def __init__(self, config: ModelClientConfig) -> None:
        self.config = config

    def generate(self, messages: list[Message]) -> ModelResponse:
        body = json.dumps(
            {
                **self.config.additional_args,
                "model": self.config.model,
                "messages": messages,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "CuratorMAS/1.0",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        for attempts in range(1, self.config.max_retries + 2):
            request = Request(self.config.endpoint, data=body, headers=headers, method="POST")
            try:
                with urlopen(request, timeout=self.config.timeout_seconds) as response:
                    payload = (
                        _read_stream_payload(response)
                        if self.config.additional_args.get("stream") is True
                        else json.load(response)
                    )
                return ModelResponse(_extract_text(payload), _extract_usage(payload), attempts)
            except HTTPError as exc:
                retryable = exc.code in _RETRYABLE_STATUS
                if not retryable or attempts > self.config.max_retries:
                    raise ModelClientError(
                        f"Model API returned HTTP {exc.code}",
                        retryable=retryable,
                        attempts=attempts,
                        status_code=exc.code,
                    ) from exc
                delay = _retry_after(exc.headers.get("Retry-After"))
                self._wait_to_retry(delay, attempts, exc.code)
            except (URLError, OSError, HTTPException) as exc:
                if attempts > self.config.max_retries:
                    raise ModelClientError(
                        "Model API connection failed",
                        retryable=True,
                        attempts=attempts,
                    ) from exc
                self._wait_to_retry(None, attempts, None)
            except (ValueError, TypeError, UnicodeError) as exc:
                raise ModelClientError(
                    "Model API returned an invalid response",
                    retryable=False,
                    attempts=attempts,
                ) from exc

        raise AssertionError("Retry loop did not return or raise")

    def _wait_to_retry(
        self, retry_after: float | None, attempts: int, status_code: int | None
    ) -> None:
        if retry_after is None:
            upper = min(
                self.config.backoff_seconds * 2 ** (attempts - 1),
                self.config.max_retry_wait_seconds,
            )
            delay = random.uniform(0, upper)
        else:
            delay = retry_after
        if delay > self.config.max_retry_wait_seconds:
            raise ModelClientError(
                "Model API requested a retry delay above the configured limit",
                retryable=True,
                attempts=attempts,
                status_code=status_code,
            )
        time.sleep(delay)


def _sse_events(response: Iterable[bytes]) -> Iterator[str]:
    data: list[str] = []
    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            yield "\n".join(data)
            data.clear()
    if data:
        yield "\n".join(data)


def _read_stream_payload(response: Iterable[bytes]) -> dict[str, Any]:
    """Assemble chat deltas; reject streams that end before [DONE]."""
    parts: list[str] = []
    usage = None
    for data in _sse_events(response):
        if data.strip() == "[DONE]":
            if not parts:
                raise ValueError("Missing assistant text in model stream")
            return {"choices": [{"message": {"content": "".join(parts)}}], "usage": usage}
        chunk = json.loads(data)
        if not isinstance(chunk, dict) or "error" in chunk:
            raise ValueError("Model stream returned an invalid or error event")
        if chunk.get("usage") is not None:
            usage = chunk["usage"]
        choices = chunk.get("choices", [])
        if not isinstance(choices, list):
            raise ValueError("Invalid choices in model stream")
        for choice in choices:
            if not isinstance(choice, dict):
                raise ValueError("Invalid choice in model stream")
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                raise ValueError("Invalid delta in model stream")
            content = delta.get("content")
            if content is not None:
                if not isinstance(content, str):
                    raise ValueError("Invalid assistant text in model stream")
                parts.append(content)
    raise HTTPException("Model stream closed before [DONE]")


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_text(payload: object) -> str:
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Missing choices")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("Missing assistant text")
    return message["content"]


def _extract_usage(payload: object) -> TokenUsage | None:
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    usage = payload.get("usage")
    if usage is None:
        return None
    if not isinstance(usage, dict):
        raise ValueError("Invalid usage")

    def count(*names: str) -> int | None:
        for name in names:
            if name in usage:
                value = usage[name]
                if value is None:
                    return None
                if type(value) is not int or value < 0:
                    raise ValueError(f"Invalid usage field: {name}")
                return value
        return None

    input_tokens = count("prompt_tokens", "input_tokens")
    output_tokens = count("completion_tokens", "output_tokens")
    total_tokens = count("total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return TokenUsage(input_tokens, output_tokens, total_tokens)
