"""Chế độ AI trực tiếp (D53): chế độ trình diễn, không ảnh hưởng kết quả đã đóng băng.

Bật bằng biến môi trường lúc khởi động: SMARTCOACH_LLM_LIVE=1. Mặc định (không có biến) dashboard vẫn chỉ đọc cache
(cache_only: true của configs/llm.yaml; file cấu hình không đổi).

Khi bật, trang Possession có nút [Sinh lại bằng AI] cho pha đang xem:
- đúng prompt đã đóng băng (prompt_sha256 của config phải bằng PROMPT_SHA256), đúng model và digest của config
  (OllamaLLM kiểm digest khi tạo), temperature và seed của config; qua validator; trượt 2 lần thì câu mẫu
  (client.explain với read_cache=False);
- không bao giờ ghi vào cache đã đóng băng hay sổ gọi chung: mọi thứ ghi vào outputs/llm_live/ (gitignore): mỗi pha
  một file <key>.json (bản sinh gần nhất, kèm facts, kết quả validator, thời gian sinh) và sổ gọi riêng ledger.jsonl;
- không script đánh giá nào đọc outputs/llm_live/ (test kiểm), nên câu sinh trực tiếp không vào số liệu đánh giá;
- chạy trong luồng nền, chờ tối đa TIMEOUT_S giây; quá hạn thì trang hiện lại câu của cache (hoặc câu mẫu).
Ô bối cảnh C1, C2 luôn là câu mẫu (D48), kể cả ở chế độ này: explain() không gọi AI cho loại đó, và nút chỉ có ở
trang Possession.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional

from smartcoach.llm import cache
from smartcoach.llm import client
from smartcoach.llm import config as llm_config
from smartcoach.llm import local
from smartcoach.llm.config import LLMConfig
from smartcoach.llm.prompt import PROMPT_SHA256

ENV = "SMARTCOACH_LLM_LIVE"
LIVE_DIR = "outputs/llm_live"
LEDGER = "ledger.jsonl"
TIMEOUT_S = 120.0          # wait at most this long in the page; the HTTP request has the same timeout
POLL_S = 0.25

REASON_PROVIDER = "provider của cấu hình không phải ollama"
REASON_PROMPT = "prompt trong code khác bản đã đóng băng"


def enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """True only for SMARTCOACH_LLM_LIVE=1 (read at every page run; set it before `streamlit run`)."""
    env = os.environ if environ is None else environ
    return str(env.get(ENV, "")).strip() == "1"


@dataclass(frozen=True)
class Availability:
    ok: bool
    reason: str = ""


def availability(cfg: LLMConfig) -> Availability:
    """Live generation is offered only when the provider is Ollama, the prompt is the frozen one and Ollama runs the
    configured model with the configured digest. Never raises."""
    if cfg.provider != "ollama":
        return Availability(False, REASON_PROVIDER)
    if cfg.prompt_sha256 != PROMPT_SHA256:
        return Availability(False, REASON_PROMPT)
    s = local.status(cfg)
    return Availability(True) if s.ready else Availability(False, s.reason or local.REASON_DOWN)


def live_dir() -> Path:
    return llm_config.ROOT / LIVE_DIR


def live_config(cfg: LLMConfig) -> LLMConfig:
    """Same prompt, model, digest, temperature and seed; only where it writes and how long it waits differ:
    outputs/llm_live/ for entries and ledger (never the frozen cache), HTTP timeout TIMEOUT_S, no retry after a
    timeout (the page gives up at TIMEOUT_S anyway)."""
    d = live_dir()
    return dataclasses.replace(cfg, cache_dir=d, ledger=d / LEDGER, cache_only=False,
                               timeout_s=min(float(cfg.timeout_s), TIMEOUT_S), max_retries_per_item=0)


@dataclass
class LiveResult:
    status: str                  # "ok" | "timeout" | "error"
    out: Optional[Dict] = None   # explain() result with live=True (status "ok" only)
    error: str = ""
    elapsed_s: float = 0.0


def _record(lc: LLMConfig, out: Dict, started: dt.datetime, wall_s: float) -> Path:
    """The live entry: explain()'s entry (facts, payload, validator, attempts, duration) plus when it was made."""
    entry = {k: v for k, v in out.items() if k != "shown_source"}
    entry.update({"live": True, "mode": "live (D53)", "for_evaluation": False,
                  "generated_at": started.isoformat(), "wall_s": round(wall_s, 3)})
    return cache.write(lc.cache_dir, out["key"], entry)


def generate(f, cfg: LLMConfig, make_llm: Optional[Callable] = None, timeout_s: Optional[float] = None,
             on_tick: Optional[Callable[[float], None]] = None, poll_s: float = POLL_S,
             clock: Callable[[], float] = time.monotonic) -> LiveResult:
    """Generate one text live in a background thread; wait at most timeout_s (default TIMEOUT_S), calling
    on_tick(elapsed) while waiting. On timeout the thread is left to finish on its own (daemon; its entry still goes
    to outputs/llm_live/) and the caller shows the cached text."""
    timeout_s = TIMEOUT_S if timeout_s is None else timeout_s
    lc = live_config(cfg)
    make = make_llm or (lambda: client.make_llm(lc, None))   # looked up at call time: tests patch client.make_llm
    box: Dict = {}

    def work() -> None:
        started, t0 = dt.datetime.now(dt.timezone.utc), time.perf_counter()
        try:
            out = client.explain(f, lc, make_llm=make, tag="live", read_cache=False)
            _record(lc, out, started, time.perf_counter() - t0)
            box["out"] = {**out, "live": True, "generated_at": started.isoformat()}
        except Exception as e:   # digest changed, server gone, HTTP error: the page keeps what it showed
            box["err"] = e

    th = threading.Thread(target=work, name="smartcoach-live", daemon=True)
    t0 = clock()
    th.start()
    while True:
        th.join(poll_s)
        elapsed = clock() - t0
        if not th.is_alive():
            break
        if elapsed >= timeout_s:
            return LiveResult("timeout", error="timeout", elapsed_s=elapsed)
        if on_tick is not None:
            on_tick(elapsed)
    if "err" in box:
        return LiveResult("error", error=type(box["err"]).__name__, elapsed_s=elapsed)
    return LiveResult("ok", out=box["out"], elapsed_s=elapsed)
