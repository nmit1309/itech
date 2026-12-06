"""Gọi LLM: cache -> (chỉ cache: câu mẫu) -> LLM -> validator -> gọi lại một lần với lỗi -> câu mẫu.

Client thật (Anthropic SDK) chỉ được tạo khi thật sự gọi; với cache_only=true thì không bao giờ tạo.
Mỗi lần gọi thật được ghi vào sổ chi phí; vượt trần cost_cap_usd thì từ chối gọi.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Protocol

from smartcoach.llm import cache
from smartcoach.llm.config import LLMConfig
from smartcoach.llm.facts import Facts, cache_key, facts_json
from smartcoach.llm.prompt import PROMPT_VERSION, SYSTEM_V1, user_message
from smartcoach.llm.templates import template
from smartcoach.llm.validator import validate

SOURCE_CACHE, SOURCE_LLM, SOURCE_TEMPLATE = "cache", "LLM", "mẫu"


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str
    model: str


class LLM(Protocol):
    def generate(self, system: str, user: str) -> Reply: ...


class AnthropicLLM:
    """claude-opus-5-5, effort low (thinking luôn bật trên model này; không đặt được temperature)."""

    def __init__(self, cfg: LLMConfig, api_key: Optional[str] = None):
        import anthropic   # imported only when a real call is wanted

        self.cfg = cfg
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def generate(self, system: str, user: str) -> Reply:
        r = self.client.messages.create(
            model=self.cfg.model, max_tokens=self.cfg.max_tokens, system=system,
            output_config={"effort": self.cfg.effort},
            messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        return Reply(text=text, input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens,
                     stop_reason=r.stop_reason, model=r.model)


def explain(f: Facts, cfg: LLMConfig, make_llm: Optional[Callable[[], LLM]] = None, tag: str = "") -> Dict:
    """Văn bản cho một facts, kèm nguồn hiển thị (cache / LLM / mẫu). Không gọi make_llm khi có cache hoặc cache_only."""
    key = cache_key(f, cfg.prompt_version, cfg.model)
    hit = cache.read(cfg.cache_dir, key)
    if hit is not None:
        return {**hit, "shown_source": SOURCE_CACHE, "key": key}
    if cfg.cache_only or make_llm is None:
        text = template(f)
        return {"text": text, "source": SOURCE_TEMPLATE, "shown_source": SOURCE_TEMPLATE, "key": key,
                "validator": validate(text, f, cfg.max_words).to_dict(), "attempts": [], "cached": False}
    assert cfg.prompt_version == PROMPT_VERSION, "configs/llm.yaml prompt_version differs from prompt.py"
    llm = make_llm()
    attempts, errors, previous = [], None, None
    for i in range(2):
        spent = cache.spent_usd(cfg.ledger)
        if spent >= cfg.cost_cap_usd:
            raise BudgetExceeded(f"cost cap reached: {spent:.4f} USD >= {cfg.cost_cap_usd} USD")
        reply = llm.generate(SYSTEM_V1, user_message(f, errors, previous))
        cost = cfg.cost(reply.input_tokens, reply.output_tokens)
        cache.record(cfg.ledger, {"key": key, "kind": f.kind, "attempt": i + 1, "model": reply.model, "tag": tag,
                                  "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                                  "cost_usd": cost, "stop_reason": reply.stop_reason})
        res = validate(reply.text, f, cfg.max_words)
        if reply.stop_reason != "end_turn":
            res.ok = False
            res.errors.append(f"stop_reason {reply.stop_reason}")
        attempts.append({"text": reply.text, "validator": res.to_dict(), "input_tokens": reply.input_tokens,
                         "output_tokens": reply.output_tokens, "cost_usd": cost, "stop_reason": reply.stop_reason})
        if res.ok:
            text, source, final = reply.text, SOURCE_LLM, res
            break
        errors, previous = res.errors, reply.text
    else:
        text, source = template(f), SOURCE_TEMPLATE
        final = validate(text, f, cfg.max_words)
    entry = {"text": text, "source": source, "validator": final.to_dict(), "attempts": attempts,
             "kind": f.kind, "facts": facts_json(f), "prompt_version": cfg.prompt_version, "model": cfg.model,
             "effort": cfg.effort, "input_tokens": sum(a["input_tokens"] for a in attempts),
             "output_tokens": sum(a["output_tokens"] for a in attempts),
             "cost_usd": sum(a["cost_usd"] for a in attempts), "cached": True}
    cache.write(cfg.cache_dir, key, entry)
    return {**entry, "shown_source": source, "key": key}
