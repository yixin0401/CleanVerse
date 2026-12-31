"""Contract for converting one CSV cell into a sample value."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class LoadContext:
    manifest_path: Path
    row_index: int
    column_name: str


class Loader(Protocol):
    name: str

    def load(
        self,
        raw_value: str,
        *,
        context: LoadContext,
        options: dict[str, Any],
    ) -> Any: ...

    def describe(self) -> str: ...

    def preview(self, value: Any) -> str:
        """Summarize a loaded value as inline Markdown for a table cell."""
        ...
