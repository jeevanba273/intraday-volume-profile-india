"""Configuration: configs/default.yaml, with the minute-bar folders overridable by the environment."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    """The configuration: `path`, else the file named by IVP_CONFIG (relative to the repository root unless
    absolute), else configs/default.yaml."""
    env = os.environ.get("IVP_CONFIG", "").strip()
    path = path or (resolve(env) if env else ROOT / "configs" / "default.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def minute_dirs(cfg: dict) -> list[Path]:
    """Folders holding one-minute bars, in increasing priority: IVP_MINUTE_DIRS (";"-separated) if set, else the
    configuration's list. Relative paths are relative to the repository root (see `resolve`)."""
    env = os.environ.get("IVP_MINUTE_DIRS", "").strip()
    items = [p for p in env.split(";") if p.strip()] if env else cfg["paths"]["minute_dirs"]
    return [Path(p.strip()) for p in items]


def resolve(p: Path | str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()
