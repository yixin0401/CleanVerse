"""Shared loader registry used by every manifest."""

from __future__ import annotations

from .builtin_loaders import (
    BoolLoader,
    FloatLoader,
    ImageBase64Loader,
    ImageLoader,
    IntLoader,
    StringLoader,
)
from .loader import Loader


class LoaderRegistry:
    def __init__(self) -> None:
        self._loaders: dict[str, Loader] = {}

    def register(self, loader: Loader) -> None:
        if loader.name in self._loaders:
            raise ValueError(f"loader already registered: {loader.name}")
        self._loaders[loader.name] = loader

    def get(self, name: str) -> Loader:
        try:
            return self._loaders[name]
        except KeyError as exc:
            raise ValueError(f"unknown loader type: {name}") from exc


registry = LoaderRegistry()
for _loader_type in (
    StringLoader, IntLoader, FloatLoader, BoolLoader, ImageLoader, ImageBase64Loader,
):
    registry.register(_loader_type())
