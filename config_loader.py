"""Configuration loader for DisasterIQ."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve relative paths against project root."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root_dir"] = str(path.resolve().parent)
    return cfg


def resolve_path(cfg: dict[str, Any], rel_or_abs: str | Path | None) -> Path | None:
    """Resolve a path relative to the config root directory."""
    if rel_or_abs is None:
        return None
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return Path(cfg.get("_root_dir", ".")) / p
