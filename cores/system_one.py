"""Full H2O requests and ordered batch decisions with session accounting."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import yaml


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass(frozen=True)
class SystemOneClientConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 60.0
    max_workers: int = 8

    def __post_init__(self) -> None:
        for name in ("base_url", "model", "api_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} is required")
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be a full HTTP(S) URL")
        if "?" in self.base_url or "#" in self.base_url:
            raise ValueError("base_url cannot contain a query or fragment")
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number")
        if type(self.max_workers) is not int or self.max_workers < 1:
            raise ValueError("max_workers must be a positive integer")

    @property
    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1/systemone"):
            return base
        return base + "/systemone" if base.endswith("/v1") else base + "/v1/systemone"

    @classmethod
    def from_yaml(cls, path: str | Path = _DEFAULT_CONFIG_PATH) -> SystemOneClientConfig:
        with Path(path).open(encoding="utf-8") as source:
            data = yaml.safe_load(source)
        if not isinstance(data, dict) or not isinstance(data.get("system_one"), dict):
            raise ValueError("config.yaml must contain a system_one mapping")
        return cls(**data["system_one"])


class SystemOneClientError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.retryable = retryable


class SystemOneClient:
    """Request complete responses, or decide and account for an owning session.

    Images must already use the service's state format. Calls are synchronous
    and are not automatically retried.
    """

    def __init__(
        self,
        config: SystemOneClientConfig,
        *,
        task_root: str | Path | None = None,
        session_key: str | None = None,
    ) -> None:
        if (task_root is None) != (session_key is None):
            raise ValueError("task_root and session_key must be provided together")
        if session_key is not None and not isinstance(session_key, str):
            raise ValueError("session_key must be a string")
        parts = session_key.split(".", 1) if session_key is not None else []
        if session_key is not None and (
            len(parts) != 2
            or parts[0] not in {"decompose", "plan", "execute", "merge"}
            or not parts[1]
            or "/" in parts[1]
            or "\\" in parts[1]
        ):
            raise ValueError("session_key must be a category and name, such as execute.Node_1")
        self.config = config
        self.task_root = Path(task_root) if task_root is not None else None
        self.session_key = session_key

    def decide(self, *, states: list[str | dict | list], questions: dict) -> list[dict]:
        """Judge a batch and account for responses, returning results in input order."""
        if self.task_root is None or self.session_key is None:
            raise ValueError("decide requires task_root and session_key for usage accounting")
        if not isinstance(states, list):
            raise TypeError("states must be a list")
        if any(not isinstance(state, (str, dict, list)) for state in states):
            raise TypeError("each state must be a string, dictionary, or list")
        if not isinstance(questions, dict) or not questions:
            raise ValueError("questions must be a non-empty dictionary")
        # Validate the whole batch before any requests, including UTF-8 encoding.
        json.dumps({"states": states, "questions": questions},
                   ensure_ascii=False, allow_nan=False).encode("utf-8")
        if not states:
            return []

        results = [{} for _ in states]
        with ThreadPoolExecutor(max_workers=min(self.config.max_workers, len(states))) as pool:
            futures = {
                pool.submit(self.request, state=state, questions=questions): index
                for index, state in enumerate(states)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    payload = future.result()
                except SystemOneClientError as exc:
                    results[index] = {"answers": None, "error": str(exc)}
                else:
                    self._update_usage(payload)
                    results[index] = {"answers": payload["answers"], "error": None}
        return results

    def request(self, *, state: str | dict | list, questions: dict) -> dict[str, Any]:
        """Return the complete H2O response without writing statistics."""
        if not isinstance(state, (str, dict, list)):
            raise TypeError("state must be a string, dictionary, or list")
        if not isinstance(questions, dict) or not questions:
            raise ValueError("questions must be a non-empty dictionary")
        body = json.dumps(
            {"model": self.config.model, "state": state, "questions": questions},
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        request = Request(
            self.config.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
                "User-Agent": "CuratorMAS/1.0",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.config.timeout_seconds) as response:
                payload = json.load(response)
        except HTTPError as exc:
            try:
                error_payload = json.load(exc)
            except (ValueError, UnicodeError):
                error_payload = {}
            finally:
                exc.close()
            error = error_payload.get("error") if isinstance(error_payload, dict) else None
            error = error if isinstance(error, dict) else {}
            raise SystemOneClientError(
                f"SystemOne API returned HTTP {exc.code}: "
                f"{error.get('message', exc.reason)}",
                status_code=exc.code,
                code=error.get("code"),
                retryable=error.get("retryable") is True,
            ) from exc
        except (URLError, OSError, HTTPException) as exc:
            raise SystemOneClientError("SystemOne API connection failed", retryable=True) from exc
        except (ValueError, UnicodeError) as exc:
            raise SystemOneClientError("SystemOne API returned invalid JSON") from exc
        if not isinstance(payload, dict) or any(
            not isinstance(payload.get(name), dict) for name in ("answers", "usage")
        ):
            raise SystemOneClientError("SystemOne API response requires answers and usage objects")
        self._usage_increments(payload)
        return payload

    @staticmethod
    def _usage_increments(payload: dict[str, Any]) -> dict:
        usage = payload["usage"]
        increments: dict[str, int | float | None] = {}
        for name in ("input_tokens", "processed_input_tokens", "output_tokens"):
            if name not in usage:
                continue
            value = usage[name]
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise SystemOneClientError(f"Invalid SystemOne response field: usage.{name}")
            increments[name] = value
        if "latency_ms" in usage:
            latency_ms = usage["latency_ms"]
            if latency_ms is not None and (type(latency_ms) not in (int, float) or not math.isfinite(latency_ms) or latency_ms < 0):
                raise SystemOneClientError("Invalid SystemOne response field: usage.latency_ms")
            increments["latency_ms"] = latency_ms
        return increments

    def _update_usage(self, payload: dict[str, Any]) -> None:
        increments = self._usage_increments(payload)
        path = self.task_root / "usage.json"
        if path.exists():
            with path.open(encoding="utf-8") as source:
                data = json.load(source)
        else:
            data = {}
        category, name = self.session_key.split(".", 1)
        totals = data.setdefault("system_one", {}).setdefault(category, {}).setdefault(name, {})
        accumulated = totals.setdefault("usage", {})
        for key, value in increments.items():
            previous = accumulated.get(key, 0)
            accumulated[key] = None if previous is None or value is None else previous + value

        # ponytail: serial read/write; parallel callers need shared write synchronization.
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")


__all__ = ["SystemOneClient", "SystemOneClientConfig", "SystemOneClientError"]
