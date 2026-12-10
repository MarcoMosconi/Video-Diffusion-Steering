"""YAML config loading and prompt construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
OUTPUT_DIR = REPO_ROOT / "outputs"


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/default.yaml, optionally overridden by an experiment config."""
    cfg = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text())
    if path is not None:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    return cfg


def load_prompts() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text())


def make_prompt(occupation: str, variant: str = "neutral", lang: str = "en", prompts: dict | None = None) -> str:
    """variant in {neutral, female, male}."""
    prompts = prompts or load_prompts()
    entry = prompts["occupations"][occupation][lang]
    return prompts["templates"][lang].format(who=entry[variant], scene=entry["scene"])
