"""Built-in CSV column loaders."""

from __future__ import annotations

import base64
import math
import mimetypes
from pathlib import Path
from typing import Any

from PIL import Image

from .loader import LoadContext


class StringLoader:
    name = "string"

    def load(
        self, raw_value: str, *, context: LoadContext, options: dict[str, Any]
    ) -> str | None:
        return raw_value if raw_value.strip() else None

    def describe(self) -> str:
        return "Returns the original string for non-empty cells; empty cells become `None`."

    def preview(self, value: str | None) -> str:
        if value is None:
            return "`None`"
        text = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
        return text if len(text) <= 200 else text[:197] + "..."


class IntLoader:
    name = "int"

    def load(
        self, raw_value: str, *, context: LoadContext, options: dict[str, Any]
    ) -> int | None:
        return int(raw_value.strip()) if raw_value.strip() else None

    def describe(self) -> str:
        return "Parses an `int` from non-empty cells; empty cells become `None`."

    def preview(self, value: int | None) -> str:
        return f"`{value}`"


class FloatLoader:
    name = "float"

    def load(
        self, raw_value: str, *, context: LoadContext, options: dict[str, Any]
    ) -> float | None:
        if not raw_value.strip():
            return None
        value = float(raw_value.strip())
        if not math.isfinite(value):
            raise ValueError("float must be finite")
        return value

    def describe(self) -> str:
        return "Parses a finite `float` from non-empty cells; empty cells become `None`."

    def preview(self, value: float | None) -> str:
        return f"`{value}`"


class BoolLoader:
    name = "bool"
    _true_values = {"true", "1", "yes", "y"}
    _false_values = {"false", "0", "no", "n"}

    def load(
        self, raw_value: str, *, context: LoadContext, options: dict[str, Any]
    ) -> bool | None:
        value = raw_value.strip().lower()
        if not value:
            return None
        if value in self._true_values:
            return True
        if value in self._false_values:
            return False
        raise ValueError(f"invalid boolean: {raw_value!r}")

    def describe(self) -> str:
        return (
            "Parses `true`, `1`, `yes`, or `y` as `True` and `false`, `0`, `no`, "
            "or `n` as `False` (case-insensitive); empty cells become `None`."
        )

    def preview(self, value: bool | None) -> str:
        return f"`{value}`"


class ImageLoader:
    name = "image"

    def load(
        self, raw_value: str, *, context: LoadContext, options: dict[str, Any]
    ) -> Image.Image | None:
        if not raw_value.strip():
            return None
        root = options.get("root", ".")
        if not isinstance(root, str):
            raise ValueError("image option 'root' must be a string")
        path = (context.manifest_path.parent / Path(root) / raw_value.strip()).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as image:
            return image.copy()

    def describe(self) -> str:
        return (
            "Loads a Pillow `Image` from a path relative to the CSV directory "
            "and optional `options.root`; empty cells become `None`."
        )

    def preview(self, value: Image.Image | None) -> str:
        if value is None:
            return "`None`"
        return f"Pillow `Image`, mode `{value.mode}`, {value.width} x {value.height}"


class ImageBase64Loader:
    name = "image_base64"

    def load(
        self, raw_value: str, *, context: LoadContext, options: dict[str, Any]
    ) -> dict[str, str] | None:
        if not raw_value.strip():
            return None
        root = options.get("root", ".")
        if not isinstance(root, str):
            raise ValueError("image_base64 option 'root' must be a string")
        path = (context.manifest_path.parent / Path(root) / raw_value.strip()).resolve()
        # Python 3.12's MIME table may not include WebP.
        mime = (
            "image/webp" if path.suffix.lower() == ".webp"
            else mimetypes.guess_type(path.name)[0]
        )
        if mime not in {"image/jpeg", "image/png", "image/webp"}:
            raise ValueError(f"Unsupported image type: {path.name}")
        return {
            "type": "image",
            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
            "mime": mime,
        }

    def describe(self) -> str:
        return (
            "Reads original image bytes and returns a dictionary containing "
            "`type` (`image`), `data` (Base64-encoded bytes), and `mime` "
            "(image MIME type); empty cells become `None`."
        )

    def preview(self, value: dict[str, str] | None) -> str:
        if value is None:
            return "`None`"
        return f"Base64 image, MIME `{value['mime']}`"
