"""Gọi LLM: cache -> (chỉ cache: câu mẫu) -> LLM -> validator -> gọi lại một lần với lỗi -> câu mẫu.

D46: với pha bóng, LLM chỉ viết phần (b) (đặc trưng); câu hiển thị = (a) + (b) + (c), ghép bằng llm/compose.py.
Khóa cache dùng sha256 của toàn bộ văn bản prompt (PROMPT_SHA256), không dùng prompt_version.

Ba nhà cung cấp, chọn bằng `provider` trong configs/llm.yaml: Ollama (model mở chạy trên máy, http://localhost:11434,
không cần khóa, mặc định từ D45), Gemini (gói miễn phí, D43, giữ lại) và Anthropic (giữ lại). Client thật chỉ được tạo
khi thật sự gọi; với cache_only=true thì không bao giờ tạo.
Mọi lượt gửi đi đều được ghi vào sổ gọi, kể cả lượt lỗi (503, 400, 429), vì Google tính cả lượt lỗi vào hạn mức
ngày; lượt thành công ghi token, chi phí (gói miễn phí và Ollama ghi 0 USD) và thời gian chạy. daily_request_limit
đếm theo sổ này (Ollama: không áp); vượt trần cost_cap_usd hoặc daily_request_limit thì từ chối gọi.
Lỗi tạm thời: mỗi mục chỉ được gọi lại tối đa max_retries_per_item lần (tính chung cho cả hai lượt của validator);
hết lượt thì NoAnswer. Với API là 503 quá tải và 429 không phải hạn mức ngày (429 hạn mức ngày: DailyLimitReached,
không gọi lại); với Ollama chỉ là timeout và lỗi kết nối.
Từ chối của model (bộ lọc an toàn chặn, hoặc trả về rỗng): không gọi lại, dùng câu mẫu, đếm riêng (`refused`).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol
from zoneinfo import ZoneInfo

from smartcoach.llm import cache
from smartcoach.llm.config import LLMConfig
from smartcoach.llm.compose import compose
from smartcoach.llm.facts import Facts, PossessionFacts, cache_key, facts_json, payload_json
from smartcoach.llm.prompt import PROMPT_SHA256, PROMPT_VERSION, SYSTEM_V1, user_message
from smartcoach.llm.templates import template_part
from smartcoach.llm.validator import validate

SOURCE_CACHE, SOURCE_LLM, SOURCE_TEMPLATE = "cache", "LLM", "mẫu"
REFUSAL = "refusal"
# lần gọi kết thúc bình thường (Anthropic / Gemini / Ollama)
NORMAL_STOP = {"end_turn", "STOP", "stop"}
# hạn mức theo ngày của Google tính theo giờ Thái Bình Dương
QUOTA_TZ = ZoneInfo("America/Los_Angeles")


class BudgetExceeded(RuntimeError):
    pass


class DailyLimitReached(RuntimeError):
    pass


class ModelNotSet(RuntimeError):
    pass


class ModelDigestMismatch(RuntimeError):
    pass


class NoAnswer(RuntimeError):
    """Lỗi tạm thời (503 / 429 không phải hạn mức ngày) vẫn còn sau lần gọi lại cho phép: mục này không có câu trả lời."""


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str
    model: str
    thinking_tokens: int = 0
    refusal: Optional[str] = None   # lý do từ chối (bộ lọc an toàn, rỗng); None nếu không từ chối


class LLM(Protocol):
    def generate(self, system: str, user: str) -> Reply: ...


def quota_day(now: Optional[dt.datetime] = None) -> str:
    return (now or dt.datetime.now(dt.timezone.utc)).astimezone(QUOTA_TZ).date().isoformat()


# ---------------------------------------------------------------- Anthropic (giữ lại)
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
        refusal = None
        if r.stop_reason == "refusal":
            refusal = "refusal"
        elif not text:
            refusal = f"empty ({r.stop_reason})"
        return Reply(text=text, input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens,
                     stop_reason=r.stop_reason, model=r.model, refusal=refusal)


# ---------------------------------------------------------------- Gemini (gói miễn phí)
# finish_reason coi là bộ lọc an toàn / chính sách chặn câu trả lời
GEMINI_BLOCK_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "MODEL_ARMOR",
                       "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT"}


def gemini_refusal(block_reason: Optional[str], finish_reason: Optional[str], text: str) -> Optional[str]:
    """Lý do từ chối của một phản hồi Gemini, hoặc None. Prompt bị chặn, câu trả lời bị chặn, hay rỗng đều là từ chối."""
    if block_reason:
        return f"prompt blocked ({block_reason})"
    if finish_reason in GEMINI_BLOCK_FINISH:
        return f"blocked ({finish_reason})"
    if not text.strip():
        return f"empty ({finish_reason})"
    return None


def _enum(x) -> Optional[str]:
    if x is None:
        return None
    return getattr(x, "value", None) or str(x)


def is_rate_limit(e: Exception) -> bool:
    return getattr(e, "code", None) == 429


def is_overloaded(e: Exception) -> bool:
    """503 UNAVAILABLE (model quá tải, tạm thời): chờ rồi gọi lại như 429."""
    return getattr(e, "code", None) == 503


def is_timeout_or_connection(e: Exception) -> bool:
    """Timeout hoặc lỗi kết nối (server local chưa chạy, bị ngắt). HTTPError (server đã trả lời 4xx/5xx) không tính."""
    import socket
    import urllib.error
    if isinstance(e, urllib.error.HTTPError):
        return False
    if isinstance(e, urllib.error.URLError):
        return True
    return isinstance(e, (TimeoutError, socket.timeout, ConnectionError))


def is_transient(e: Exception, cfg: LLMConfig) -> bool:
    """Lỗi được gọi lại: Ollama chỉ timeout / lỗi kết nối; API (Gemini, Anthropic) 429 và 503."""
    if cfg.provider == "ollama":
        return is_timeout_or_connection(e)
    return is_rate_limit(e) or is_overloaded(e)


def is_daily_quota(e: Exception) -> bool:
    """429 do hết hạn mức ngày (quota id chứa PerDay): gọi lại trong ngày vô ích."""
    return is_rate_limit(e) and "perday" in str(e).replace("_", "").lower()


def retry_delay(e: Exception) -> Optional[float]:
    """retryDelay (vd. "17s") trong chi tiết lỗi 429 của Google, nếu có."""
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", str(e))
    return float(m.group(1)) if m else None


class GeminiLLM:
    """Gemini API qua gói google-genai: temperature 0, mức thinking thấp nhất của model (configs/llm.yaml)."""

    def __init__(self, cfg: LLMConfig, api_key: Optional[str] = None):
        if not cfg.model:
            raise ModelNotSet("configs/llm.yaml: gemini.model is empty (copy the model ID from AI Studio)")
        from google import genai   # imported only when a real call is wanted

        self.cfg = cfg
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def _config(self, system: str):
        from google.genai import types

        thinking = None
        if self.cfg.thinking_level is not None:
            thinking = types.ThinkingConfig(thinking_level=self.cfg.thinking_level.upper())
        elif self.cfg.thinking_budget is not None:
            thinking = types.ThinkingConfig(thinking_budget=self.cfg.thinking_budget)
        return types.GenerateContentConfig(system_instruction=system, temperature=self.cfg.temperature,
                                           max_output_tokens=self.cfg.max_tokens, thinking_config=thinking)

    def _call(self, system: str, user: str):
        return self.client.models.generate_content(model=self.cfg.model, contents=user, config=self._config(system))

    def generate(self, system: str, user: str) -> Reply:
        """Một request HTTP; gọi lại khi lỗi tạm thời do explain() lo (call_with_backoff)."""
        r = self._call(system, user)
        cand = r.candidates[0] if r.candidates else None
        finish = _enum(cand.finish_reason) if cand is not None else None
        block = _enum(r.prompt_feedback.block_reason) if r.prompt_feedback is not None else None
        parts = (cand.content.parts or []) if cand is not None and cand.content is not None else []
        text = "".join(p.text for p in parts if p.text and not p.thought).strip()
        u = r.usage_metadata
        return Reply(text=text, input_tokens=(u.prompt_token_count or 0) if u else 0,
                     output_tokens=(u.candidates_token_count or 0) if u else 0,
                     thinking_tokens=(u.thoughts_token_count or 0) if u else 0,
                     stop_reason=finish or (f"BLOCKED_{block}" if block else "NONE"),
                     model=r.model_version or self.cfg.model, refusal=gemini_refusal(block, finish, text))


# ---------------------------------------------------------------- Ollama (model local)
class OllamaLLM:
    """Ollama qua HTTP (/api/chat, stream false): temperature 0, seed cố định. Không cần khóa.
    Khi tạo client: đọc /api/tags, model trong config phải có trên máy và digest phải khớp model_digest của config
    (digest nằm trong khóa cache, nên đổi bản model là đổi cache)."""

    def __init__(self, cfg: LLMConfig, api_key: Optional[str] = None, urlopen: Optional[Callable] = None):
        if not cfg.model or not cfg.model_digest:
            raise ModelNotSet("configs/llm.yaml: ollama.model and ollama.model_digest must both be set")
        self.cfg = cfg
        self.urlopen = urlopen or urllib.request.urlopen
        self.check_digest()

    def _request(self, path: str, payload: Optional[Dict] = None) -> Dict:
        url = self.cfg.base_url.rstrip("/") + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if payload is None else "POST")
        with self.urlopen(req, timeout=self.cfg.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def check_digest(self) -> str:
        tags = self._request("/api/tags").get("models", [])
        found = [m for m in tags if self.cfg.model in (m.get("name"), m.get("model"))]
        if not found:
            raise ModelNotSet(f"ollama: model {self.cfg.model!r} not found locally")
        digest, want = found[0].get("digest", ""), self.cfg.model_digest.lower().removeprefix("sha256:")
        if len(want) < 12 or not digest.lower().startswith(want):
            raise ModelDigestMismatch(f"ollama: {self.cfg.model} has digest {digest[:12]}, config says {want[:12]}")
        return digest

    def payload(self, system: str, user: str) -> Dict:
        opts = {"temperature": self.cfg.temperature, "seed": self.cfg.seed, "num_predict": self.cfg.max_tokens}
        if self.cfg.num_gpu is not None:
            opts["num_gpu"] = self.cfg.num_gpu      # 0: CPU only (configs/llm.yaml)
        if self.cfg.num_ctx is not None:
            opts["num_ctx"] = self.cfg.num_ctx
        p = {"model": self.cfg.model, "stream": False,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "options": opts}
        if self.cfg.think is not None:
            p["think"] = self.cfg.think
        if self.cfg.keep_alive is not None:
            p["keep_alive"] = self.cfg.keep_alive
        return p

    def generate(self, system: str, user: str) -> Reply:
        r = self._request("/api/chat", self.payload(system, user))
        msg = r.get("message") or {}
        text = (msg.get("content") or "").strip()   # the separate "thinking" field is never shown
        done = r.get("done_reason") or ("stop" if r.get("done") else "NONE")
        return Reply(text=text, input_tokens=r.get("prompt_eval_count") or 0, output_tokens=r.get("eval_count") or 0,
                     stop_reason=done, model=f"{r.get('model') or self.cfg.model}@{self.cfg.model_digest}",
                     refusal=None if text else f"empty ({done})")


# ---------------------------------------------------------------- gọi lại khi lỗi tạm thời
def call_with_backoff(fn: Callable, cfg: LLMConfig, sleep: Optional[Callable[[float], None]] = None,
                      on_fail: Optional[Callable[[Exception], None]] = None, budget: Optional[list] = None):
    """Gọi fn. Mỗi lần fn ném lỗi thì on_fail(e) (ghi sổ lượt gửi lỗi). Lỗi 429 hoặc 503: chờ (retryDelay của
    server, nếu không thì backoff_initial_s nhân đôi, tối đa backoff_max_s) rồi gọi lại, nếu budget[0] (số lần gọi
    lại còn lại của mục, dùng chung giữa các lượt) còn > 0; hết thì NoAnswer. 429 hạn mức ngày: DailyLimitReached
    ngay. Lỗi khác: ném lại nguyên trạng."""
    budget = budget if budget is not None else [cfg.max_retries_per_item]
    sleep = sleep or time.sleep   # looked up at call time, so tests can patch client.time.sleep
    wait = cfg.backoff_initial_s
    while True:
        try:
            return fn()
        except Exception as e:
            if on_fail is not None:
                on_fail(e)
            if not is_transient(e, cfg):
                raise
            if is_daily_quota(e):
                raise DailyLimitReached(f"server daily quota exhausted: {str(e)[:300]}") from e
            what = getattr(e, "code", None) or type(e).__name__
            if budget[0] <= 0:
                raise NoAnswer(f"{what} after the allowed retries: {str(e)[:200]}") from e
            budget[0] -= 1
            delay = min(retry_delay(e) or wait, cfg.backoff_max_s)
            print(f"{what} from server, waiting {delay:.0f} s (retry left {budget[0]})", flush=True)
            sleep(delay)
            wait = min(wait * 2, cfg.backoff_max_s)


def make_llm(cfg: LLMConfig, api_key: Optional[str] = None) -> LLM:
    if cfg.provider == "gemini":
        return GeminiLLM(cfg, api_key)
    if cfg.provider == "ollama":
        return OllamaLLM(cfg)
    if cfg.provider == "anthropic":
        return AnthropicLLM(cfg, api_key)
    raise ValueError(cfg.provider)


def api_key_env(cfg: LLMConfig) -> Optional[str]:
    """Tên biến môi trường của khóa; None với Ollama (không cần khóa)."""
    return {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "ollama": None}[cfg.provider]


# ---------------------------------------------------------------- explain
def _check_limits(cfg: LLMConfig, day: str) -> None:
    spent = cache.spent_usd(cfg.ledger)
    if spent >= cfg.cost_cap_usd:
        raise BudgetExceeded(f"cost cap reached: {spent:.4f} USD >= {cfg.cost_cap_usd} USD")
    if cfg.daily_request_limit is not None:
        n = cache.calls_on(cfg.ledger, day, cfg.provider)
        if n >= cfg.daily_request_limit:
            raise DailyLimitReached(f"daily request limit reached: {n} calls on {day} >= {cfg.daily_request_limit}")


def key_for(f: Facts, cfg: LLMConfig) -> str:
    """Khóa cache: facts + sha256 của toàn bộ văn bản prompt (D46) + provider + model."""
    return cache_key(f, PROMPT_SHA256, cfg.provider, cfg.model_id)


def shown(f: Facts, part: str) -> str:
    """Câu hiển thị: loại (i) ghép (a) + (b) + (c) bằng code (D46); loại khác là đoạn của LLM / câu mẫu."""
    return compose(f, part) if isinstance(f, PossessionFacts) else part


# D48 (08/12/2026): the cached AI text of both context cells contradicted the facts (C1: sign of a difference;
# C2: a class said to pass the conclusion rule while none passed); the frozen validator does not check signs or
# pass status for kind (ii). Context cells therefore always show the deterministic template; no LLM call.
TEMPLATE_ONLY_KINDS = ("context_cell",)


def entry_matches(entry: Dict, cfg: LLMConfig) -> bool:
    """A cache entry is usable only if it was written under this prompt text and this model (name and digest);
    otherwise the item is treated as not cached (4B, mục 4)."""
    return (entry.get("prompt_sha256") == PROMPT_SHA256 and entry.get("provider") == cfg.provider
            and entry.get("model") == cfg.model and (entry.get("model_digest") or "") == (cfg.model_digest or ""))


def stale_entries(cfg: LLMConfig) -> List[str]:
    """File names of cache entries that do not match the prompt / model of the config (shown in the sidebar)."""
    d = Path(cfg.cache_dir)
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            e = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out.append(p.name)
            continue
        if not entry_matches(e, cfg):
            out.append(p.name)
    return out


def explain(f: Facts, cfg: LLMConfig, make_llm: Optional[Callable[[], LLM]] = None, tag: str = "",
            now: Optional[Callable[[], dt.datetime]] = None, sleep: Optional[Callable[[float], None]] = None,
            read_cache: bool = True, timer: Callable[[], float] = time.perf_counter) -> Dict:
    """Văn bản cho một facts, kèm nguồn hiển thị (cache / LLM / mẫu). Không gọi make_llm khi có cache hoặc cache_only.
    Lỗi tạm thời còn sau max_retries_per_item lần gọi lại: NoAnswer (không ghi cache, mục chạy lại được).
    read_cache=False: luôn gọi LLM, kể cả khi cache_dir đã có mục này (sinh lại trực tiếp; cache_dir lúc đó là thư mục
    live, không phải cache đã chốt). Sổ gọi ghi thời gian chạy (giây) của mỗi request."""
    key = key_for(f, cfg)
    if f.kind in TEMPLATE_ONLY_KINDS:                # D48: never the LLM, never the cache
        part = template_part(f)
        return {"text": shown(f, part), "part": part, "source": SOURCE_TEMPLATE, "shown_source": SOURCE_TEMPLATE,
                "key": key, "validator": validate(part, f, cfg.max_words).to_dict(), "attempts": [],
                "cached": False, "refused": False, "fixed_template": True}
    hit = cache.read(cfg.cache_dir, key) if read_cache else None
    if hit is not None and not entry_matches(hit, cfg):
        hit = None                                   # written under another prompt or model: not cached
    if hit is not None:
        return {**hit, "shown_source": SOURCE_CACHE, "key": key}
    if cfg.cache_only or make_llm is None:
        part = template_part(f)
        return {"text": shown(f, part), "part": part, "source": SOURCE_TEMPLATE, "shown_source": SOURCE_TEMPLATE,
                "key": key, "validator": validate(part, f, cfg.max_words).to_dict(), "attempts": [],
                "cached": False, "refused": False}
    assert cfg.prompt_version == PROMPT_VERSION, "configs/llm.yaml prompt_version differs from prompt.py"
    assert cfg.prompt_sha256 in (None, PROMPT_SHA256), "configs/llm.yaml prompt_sha256 differs from prompt.py (D46)"
    clock = now or (lambda: dt.datetime.now(dt.timezone.utc))
    _check_limits(cfg, quota_day(clock()))
    llm = make_llm()
    attempts, errors, previous, refused = [], None, None, None
    retries = [cfg.max_retries_per_item]   # per item, shared by both validator attempts

    started = [0.0]   # start time of the request in flight (timer seconds)

    def log_failed(e: Exception, attempt: int) -> None:
        if isinstance(e, (DailyLimitReached, BudgetExceeded)):   # our own guard: nothing was sent
            return
        te = clock()
        cache.record(cfg.ledger, {"key": key, "kind": f.kind, "attempt": attempt, "provider": cfg.provider,
                                  "model": cfg.model_id, "tag": tag, "ts": te.isoformat(), "quota_day": quota_day(te),
                                  "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cost_usd": 0.0,
                                  "stop_reason": None, "refusal": None, "http_status": getattr(e, "code", None),
                                  "duration_s": round(timer() - started[0], 3),
                                  "error": f"{type(e).__name__}: {str(e)[:160]}"})

    for i in range(2):
        def send(msg=user_message(f, errors, previous)):
            _check_limits(cfg, quota_day(clock()))   # before every request, retries included
            started[0] = timer()
            return llm.generate(SYSTEM_V1, msg)
        t = clock()
        reply = call_with_backoff(send, cfg, sleep, on_fail=lambda e, a=i + 1: log_failed(e, a), budget=retries)
        duration = round(timer() - started[0], 3)
        cost = cfg.cost(reply.input_tokens, reply.output_tokens)
        cache.record(cfg.ledger, {"key": key, "kind": f.kind, "attempt": i + 1, "provider": cfg.provider,
                                  "model": reply.model, "tag": tag, "ts": t.isoformat(), "quota_day": quota_day(t),
                                  "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                                  "thinking_tokens": reply.thinking_tokens, "cost_usd": cost,
                                  "stop_reason": reply.stop_reason, "refusal": reply.refusal, "duration_s": duration})
        res = validate(reply.text, f, cfg.max_words)
        if reply.refusal:
            res.ok = False
            res.errors.append(f"{REFUSAL}: {reply.refusal}")
        elif reply.stop_reason not in NORMAL_STOP:
            res.ok = False
            res.errors.append(f"stop_reason {reply.stop_reason}")
        attempts.append({"text": reply.text, "validator": res.to_dict(), "input_tokens": reply.input_tokens,
                         "output_tokens": reply.output_tokens, "thinking_tokens": reply.thinking_tokens,
                         "cost_usd": cost, "stop_reason": reply.stop_reason, "refusal": reply.refusal,
                         "duration_s": duration, "retried": retries[0] < cfg.max_retries_per_item})
        if reply.refusal:   # no retry on a refusal: the template is shown, counted separately
            refused = reply.refusal
            break
        if res.ok:
            part, source, final = reply.text, SOURCE_LLM, res
            break
        errors, previous = res.errors, reply.text
    if refused or not attempts[-1]["validator"]["ok"]:
        part, source = template_part(f), SOURCE_TEMPLATE
        final = validate(part, f, cfg.max_words)
    entry = {"text": shown(f, part), "part": part, "source": source, "validator": final.to_dict(), "attempts": attempts,
             "refused": bool(refused), "refusal": refused,
             "kind": f.kind, "facts": facts_json(f), "payload": payload_json(f), "prompt_version": cfg.prompt_version,
             "prompt_sha256": PROMPT_SHA256, "provider": cfg.provider,
             "model": cfg.model, "model_digest": cfg.model_digest, "seed": cfg.seed, "effort": cfg.effort, "temperature": cfg.temperature,
             "thinking_level": cfg.thinking_level, "thinking_budget": cfg.thinking_budget,
             "input_tokens": sum(a["input_tokens"] for a in attempts),
             "output_tokens": sum(a["output_tokens"] for a in attempts),
             "thinking_tokens": sum(a["thinking_tokens"] for a in attempts),
             "cost_usd": sum(a["cost_usd"] for a in attempts),
             "duration_s": round(sum(a["duration_s"] for a in attempts), 3),
             "retried": retries[0] < cfg.max_retries_per_item, "cached": True}
    cache.write(cfg.cache_dir, key, entry)
    return {**entry, "shown_source": source, "key": key}
