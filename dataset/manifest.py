"""CSV manifest with deterministic UUID lookup and on-demand sample conversion."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import yaml

from .loader import LoadContext, Loader
from .loader_registry import registry


@dataclass(frozen=True)
class ColumnConfig:
    type: str
    description: str = ""
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AttachmentConfig:
    path: str
    target: str
    description: str = ""


@dataclass(frozen=True)
class InputConfig:
    columns: dict[str, ColumnConfig]
    attachments: list[AttachmentConfig] = field(default_factory=list)


@dataclass(frozen=True)
class Sample:
    id: str
    values: Mapping[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.id if key == "id" else self.values[key]

    def __contains__(self, key: str) -> bool:
        return key == "id" or key in self.values


class _SampleValues(Mapping[str, Any]):
    def __init__(
        self,
        path: Path,
        row_index: int,
        row: dict[str, str],
        columns: dict[str, ColumnConfig],
        loaders: dict[str, Loader],
    ) -> None:
        self._path = path
        self._row_index = row_index
        self._row = row
        self._columns = columns
        self._loaders = loaders

    def __getitem__(self, name: str) -> Any:
        raw_value = self._row[name]
        column = self._columns[name]
        context = LoadContext(self._path, self._row_index, name)
        try:
            return self._loaders[name].load(
                raw_value, context=context, options=column.options.copy()
            )
        except Exception as exc:
            raise ValueError(
                f"row={self._row_index} column={name} type={column.type} "
                f"value={raw_value!r}: {exc}"
            ) from exc

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._row)

    def __contains__(self, name: object) -> bool:
        return name in self._row


class Manifest:
    def __init__(
        self,
        metadata_path: str | Path,
        config_path: str | Path,
        *,
        encoding: str = "utf-8-sig",
    ) -> None:
        self.metadata_path = Path(metadata_path).resolve()
        self.config_path = Path(config_path).resolve()
        self.encoding = encoding
        # Sample identity is tied to the input snapshot, never to its filesystem path.
        self.dataset_fingerprint = _sha256_file(self.metadata_path)
        self.config = self._read_config()
        self._column_loaders: dict[str, Loader] = {
            name: registry.get(column.type) for name, column in self.config.columns.items()
        }
        self._rows: list[tuple[str, int, dict[str, str]]] = []
        self._positions: dict[str, int] = {}
        self._index_csv()

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[Sample]:
        for sample_id, _, _ in self._rows:
            yield self.get(sample_id)

    def __getitem__(self, index: int | slice) -> Sample | list[Sample]:
        """Read samples by position or slice in CSV row order."""
        if isinstance(index, slice):
            return [self.get(sample_id) for sample_id, _, _ in self._rows[index]]
        return self.get(self._rows[index][0])

    def get(self, sample_id: str) -> Sample:
        try:
            _, row_index, row = self._rows[self._positions[sample_id]]
        except KeyError:
            raise KeyError(f"unknown sample id: {sample_id}") from None

        return Sample(
            sample_id,
            _SampleValues(
                self.metadata_path, row_index, row, self.config.columns, self._column_loaders
            ),
        )

    def describe(self, example_count: int = 3) -> str:
        if type(example_count) is not int or example_count < 0:
            raise ValueError("example_count must be a non-negative integer")
        lines = [
            "### Dataset fields",
            "",
            "| Field | Description | Type | Loading behavior |",
            "| --- | --- | --- | --- |",
        ]
        for name, column in self.config.columns.items():
            lines.append(
                f"| {_markdown_cell(name)} | {_markdown_cell(column.description)} | "
                f"{_markdown_cell(column.type)} | "
                f"{_markdown_cell(self._column_loaders[name].describe())} |"
            )
        if example_count and self._rows:
            names = list(self.config.columns)
            lines.extend([
                "",
                "### Sample examples",
                "",
                "| sample ID | " + " | ".join(_markdown_cell(name) for name in names) + " |",
                "| " + " | ".join(["---"] * (len(names) + 1)) + " |",
            ])
            for sample in islice(self, example_count):
                cells = [_markdown_cell(sample["id"])]
                cells.extend(
                    _markdown_cell(self._column_loaders[name].preview(sample[name]))
                    for name in names
                )
                lines.append("| " + " | ".join(cells) + " |")
        if self.config.attachments:
            lines.extend([
                "",
                "### Additional References",
                "",
                "| Path | Description |",
                "| --- | --- |",
            ])
            for attachment in self.config.attachments:
                lines.append(
                    f"| {_markdown_cell(attachment.target)} | "
                    f"{_markdown_cell(attachment.description)} |"
                )
        return "\n".join(lines)

    def _read_config(self) -> InputConfig:
        with self.config_path.open(encoding="utf-8") as source:
            data = yaml.safe_load(source)
        if not isinstance(data, dict) or not isinstance(data.get("columns"), dict):
            raise ValueError("manifest config must contain a 'columns' mapping")
        if not data["columns"]:
            raise ValueError("manifest config 'columns' cannot be empty")

        columns: dict[str, ColumnConfig] = {}
        for name, value in data["columns"].items():
            if not isinstance(name, str) or not name or name == "id":
                raise ValueError(f"invalid or reserved column name: {name!r}")
            if not isinstance(value, dict):
                raise ValueError(f"column {name!r} must be a mapping")
            loader_type = value.get("type")
            description = value.get("description", "")
            options = value.get("options", {})
            if not isinstance(loader_type, str) or not loader_type:
                raise ValueError(f"column {name!r} requires a non-empty type")
            if not isinstance(description, str):
                raise ValueError(f"column {name!r} description must be a string")
            if not isinstance(options, dict) or any(
                not isinstance(option, str) for option in options
            ):
                raise ValueError(f"column {name!r} options must be a mapping with string keys")
            columns[name] = ColumnConfig(loader_type, description, options)
        raw_attachments = data.get("attachments", [])
        if not isinstance(raw_attachments, list):
            raise ValueError("manifest config 'attachments' must be a list")
        attachments: list[AttachmentConfig] = []
        targets: set[Path] = set()
        for index, value in enumerate(raw_attachments):
            if not isinstance(value, dict):
                raise ValueError(f"attachment {index} must be a mapping")
            path = value.get("path")
            target = value.get("target")
            description = value.get("description", "")
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"attachment {index} requires a non-empty path")
            if not isinstance(target, str) or not target.strip():
                raise ValueError(f"attachment {index} requires a non-empty target")
            if not isinstance(description, str):
                raise ValueError(f"attachment {index} description must be a string")
            target_path = Path(target)
            if (
                target_path.anchor or not target_path.parts
                or ".." in target_path.parts
                or any(part.lower() == ".git" for part in target_path.parts)
            ):
                raise ValueError(f"invalid attachment target: {target!r}")
            if target_path in targets:
                raise ValueError(f"duplicate attachment target: {target!r}")
            targets.add(target_path)
            source_path = (self.config_path.parent / path).resolve()
            attachments.append(AttachmentConfig(str(source_path), target, description))
        return InputConfig(columns, attachments)

    def _index_csv(self) -> None:
        with self.metadata_path.open(encoding=self.encoding, newline="") as source:
            reader = csv.DictReader(source, strict=True)
            headers = reader.fieldnames
            if not headers or len(headers) != len(set(headers)) or any(not h for h in headers):
                raise ValueError("CSV must have non-empty, unique column names")
            if "id" in headers:
                raise ValueError("CSV column 'id' is reserved")
            configured = set(self.config.columns)
            if set(headers) != configured:
                missing = sorted(configured - set(headers))
                unconfigured = sorted(set(headers) - configured)
                raise ValueError(
                    f"CSV columns differ from config: missing={missing}, "
                    f"unconfigured={unconfigured}"
                )

            for row_index, row in enumerate(reader, start=1):
                if None in row:
                    raise ValueError(f"CSV row {row_index} has more cells than its header")
                # Keep the original UUID namespace so existing sample IDs remain stable.
                sample_id = str(
                    uuid5(
                        NAMESPACE_URL,
                        f"curatormas:sample:{self.dataset_fingerprint}:{row_index}",
                    )
                )
                self._positions[sample_id] = len(self._rows)
                self._rows.append(
                    (sample_id, row_index, {name: value or "" for name, value in row.items()})
                )


def _markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
