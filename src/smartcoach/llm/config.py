"""Đọc configs/llm.yaml: các khóa chung + khối của provider được chọn, trải phẳng vào LLMConfig."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "llm.yaml"
PROVIDERS = ("gemini", "anthropic", "ollama")


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    max_tokens: int
    prompt_version: str
    cache_dir: Path
    ledger: Path
    cache_only: bool
    cost_cap_usd: float
    price_input_per_mtok: float
    price_output_per_mtok: float
    max_words: int
    # anthropic
    effort: Optional[str] = None
    # gemini
    temperature: Optional[float] = None
    thinking_level: Optional[str] = None
    thinking_budget: Optional[int] = None
    daily_request_limit: Optional[int] = None
    # lỗi tạm thời (503, 429 không phải hạn mức ngày): số lần gọi lại tối đa cho một mục
    max_retries_per_item: int = 1
    backoff_initial_s: float = 10.0
    backoff_max_s: float = 120.0
    # ollama
    model_digest: str = ""
    base_url: str = "http://localhost:11434"
    seed: Optional[int] = None
    think: Optional[bool] = None
    timeout_s: float = 300.0
    num_gpu: Optional[int] = None
    num_ctx: Optional[int] = None
    keep_alive: Optional[str] = None
    # ứng viên chưa chốt: tên -> digest (llm_trial.py --model <tên>)
    candidates: Optional[dict] = None
    # sha256 của toàn bộ văn bản prompt khi đóng băng (D46); client so với prompt.PROMPT_SHA256 trước khi gọi
    prompt_sha256: Optional[str] = None

    @property
    def model_id(self) -> str:
        """Định danh model trong khóa cache: Ollama thêm digest (tên tag có thể trỏ sang bản khác)."""
        if self.provider == "ollama":
            return f"{self.model}@{self.model_digest}"
        return self.model

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_input_per_mtok + output_tokens * self.price_output_per_mtok) / 1e6


def load_config(path: Path = CONFIG, **override) -> LLMConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    provider = override.get("provider", raw["provider"])
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}: {provider}")
    flat = {k: v for k, v in raw.items() if k not in PROVIDERS}
    flat.update(raw[provider])
    flat.update(override)
    flat["provider"] = provider
    # tests and the trial run point the cache elsewhere without touching the config file
    if os.environ.get("SMARTCOACH_LLM_CACHE_DIR") and "cache_dir" not in override:
        flat["cache_dir"] = os.environ["SMARTCOACH_LLM_CACHE_DIR"]
    for k in ("cache_dir", "ledger"):
        p = Path(flat[k])
        flat[k] = p if p.is_absolute() else ROOT / p
    flat["model"] = flat.get("model") or ""
    flat["model_digest"] = flat.get("model_digest") or ""
    if flat.get("keep_alive") is not None:
        flat["keep_alive"] = str(flat["keep_alive"])
    return LLMConfig(**{k: flat[k] for k in LLMConfig.__dataclass_fields__ if k in flat})


def with_candidate(cfg: LLMConfig, tag: str) -> LLMConfig:
    """Config của một ứng viên Ollama chưa chốt: model = tag, model_digest = digest ghi trong candidates."""
    import dataclasses
    cands = cfg.candidates or {}
    if tag not in cands:
        raise ValueError(f"configs/llm.yaml: {tag!r} is not in {cfg.provider}.candidates {sorted(cands)}")
    return dataclasses.replace(cfg, model=tag, model_digest=str(cands[tag]))


def api_key(env: Optional[str]) -> Optional[str]:
    """Khóa cho script: None nếu biến môi trường đã có (SDK tự đọc), nếu không thì từ .streamlit/secrets.toml.
    env None (Ollama): không cần khóa."""
    if env is None or os.environ.get(env):
        return None
    p = ROOT / ".streamlit" / "secrets.toml"
    if not p.exists():
        return None
    import tomllib
    return tomllib.loads(p.read_text(encoding="utf-8")).get(env)
