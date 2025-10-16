"""Configuration helpers.

Loads YAML config files and exposes convenience accessors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class Config:
    data: Dict[str, Any]

    def get(self, key: str, default: Any | None = None) -> Any:
        return self.data.get(key, default)


def load_config(config_path: str | Path) -> Config:
    path = Path(config_path)
    data = load_yaml(path)
    return Config(data=data)

