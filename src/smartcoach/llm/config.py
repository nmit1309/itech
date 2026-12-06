"""Đọc configs/llm.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "llm.yaml"


@dataclass(frozen=True)
class LLMConfig:
    model: str
    effort: str
    max_tokens: int
    prompt_version: str
    cache_dir: Path
    ledger: Path
    cache_only: bool
    cost_cap_usd: float
    price_input_per_mtok: float
    price_output_per_mtok: float
    max_words: int

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_input_per_mtok + output_tokens * self.price_output_per_mtok) / 1e6


def load_config(path: Path = CONFIG, **override) -> LLMConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw.update(override)
    # tests and the trial run point the cache elsewhere without touching the config file
    import os
    if os.environ.get("SMARTCOACH_LLM_CACHE_DIR") and "cache_dir" not in override:
        raw["cache_dir"] = os.environ["SMARTCOACH_LLM_CACHE_DIR"]
    for k in ("cache_dir", "ledger"):
        p = Path(raw[k])
        raw[k] = p if p.is_absolute() else ROOT / p
    return LLMConfig(**{k: raw[k] for k in LLMConfig.__dataclass_fields__})
