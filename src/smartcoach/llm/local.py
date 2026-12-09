"""Trạng thái AI chạy trên máy (Ollama) cho dashboard, và thời gian chạy điển hình lấy từ sổ gọi.

status(): GET /api/tags, timeout 1 s, kết quả giữ 30 s. "Sẵn sàng" khi server trả lời và model trong config có trên
máy với digest khớp; mọi trường hợp khác là "không chạy", kèm lý do (reason, D53: chế độ AI trực tiếp hiện lý do khi
ẩn nút). Không bao giờ ném lỗi (dashboard không báo lỗi đỏ).
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from smartcoach.llm import cache
from smartcoach.llm.config import LLMConfig

STATUS_TIMEOUT_S = 1.0
STATUS_TTL_S = 30.0


@dataclass(frozen=True)
class Status:
    ready: bool
    model: str = ""
    reason: str = field(default="", compare=False)   # why not ready (empty when ready)


REASON_NO_CONFIG = "cấu hình chưa có model hoặc digest"
REASON_DOWN = "Ollama không chạy trên máy"
REASON_NO_MODEL = "model {model} chưa có trong Ollama"
REASON_DIGEST = "digest của {model} trong Ollama khác digest đã chốt"


_memo: Dict[Tuple[str, str, str], Tuple[float, Status]] = {}


def _probe(cfg: LLMConfig, urlopen: Callable) -> Status:
    if not cfg.model or not cfg.model_digest:
        return Status(False, reason=REASON_NO_CONFIG)
    req = urllib.request.Request(cfg.base_url.rstrip("/") + "/api/tags", method="GET")
    try:
        with urlopen(req, timeout=STATUS_TIMEOUT_S) as r:
            tags = json.loads(r.read().decode("utf-8")).get("models", [])
    except Exception:   # not running, refused, timeout, bad JSON: all mean "not running" here
        return Status(False, reason=REASON_DOWN)
    want = cfg.model_digest.lower().removeprefix("sha256:")
    for m in tags:
        if cfg.model in (m.get("name"), m.get("model")):
            ok = len(want) >= 12 and str(m.get("digest", "")).lower().startswith(want)
            return Status(True, cfg.model) if ok else Status(False, reason=REASON_DIGEST.format(model=cfg.model))
    return Status(False, reason=REASON_NO_MODEL.format(model=cfg.model))


def status(cfg: LLMConfig, urlopen: Optional[Callable] = None, clock: Callable[[], float] = time.monotonic) -> Status:
    """Trạng thái Ollama cho model của config; giữ kết quả STATUS_TTL_S giây."""
    k = (cfg.base_url, cfg.model, cfg.model_digest)
    now = clock()
    hit = _memo.get(k)
    if hit is not None and now - hit[0] < STATUS_TTL_S:
        return hit[1]
    s = _probe(cfg, urlopen or urllib.request.urlopen)
    _memo[k] = (now, s)
    return s


def clear() -> None:
    _memo.clear()


def median_duration_s(cfg: LLMConfig) -> Optional[float]:
    """Trung vị thời gian (giây) của các request thành công bằng đúng model này (tên@digest) trong sổ gọi.
    None khi chưa có số liệu."""
    if not cfg.model_digest:
        return None
    xs = [float(r["duration_s"]) for r in cache.rows(Path(cfg.ledger))
          if r.get("provider") == cfg.provider and not r.get("error") and r.get("duration_s") is not None
          and str(r.get("model", "")).endswith("@" + cfg.model_digest)]
    return statistics.median(xs) if xs else None
