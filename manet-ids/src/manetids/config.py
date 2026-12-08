"""Config loading with dotted access, so the sweep runner can override any
leaf value without knowing the schema."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class Config:
    def __init__(self, data: dict):
        self._data = data

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(yaml.safe_load(fh) or {})

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self._data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def copy(self) -> "Config":
        return Config(copy.deepcopy(self._data))

    def as_dict(self) -> dict:
        return copy.deepcopy(self._data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __repr__(self) -> str:
        return f"Config({self._data.get('name', '<unnamed>')})"
