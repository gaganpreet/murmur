from __future__ import annotations

from pathlib import Path

import yaml
from murmur.config.schema import AppConfig


def load_config(path: str | None) -> AppConfig:
    if path is None:
        default_path = Path("configs/default.yaml")
        if default_path.exists():
            return load_config(str(default_path))
        return AppConfig()

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise TypeError("Top-level config must be a YAML mapping")

    return AppConfig.from_dict(raw)
