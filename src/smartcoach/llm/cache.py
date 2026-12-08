"""Cache theo hash (sha256 của facts sắp xếp khóa + prompt_sha256 (D46) + provider + model) và sổ gọi cộng dồn.

Mỗi mục: outputs/llm/cache/<key>.json (văn bản, nguồn LLM/mẫu, kết quả validator, các lần gọi, usage, chi phí).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional


def read(cache_dir: Path, key: str) -> Optional[Dict]:
    p = Path(cache_dir) / f"{key}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write(cache_dir: Path, key: str, entry: Dict) -> Path:
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{key}.json"
    tmp = d / f"{key}.json.tmp"   # write then rename: an interrupted run never leaves a half-written entry
    tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)
    return p


def spent_usd(ledger: Path) -> float:
    p = Path(ledger)
    if not p.exists():
        return 0.0
    return sum(json.loads(line)["cost_usd"] for line in p.read_text(encoding="utf-8").splitlines() if line.strip())


def rows(ledger: Path) -> list:
    """Mọi dòng của sổ gọi (mỗi dòng là một request đã gửi, thành công hay lỗi)."""
    p = Path(ledger)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def calls_on(ledger: Path, day: str, provider: str) -> int:
    """Requests of one provider sent on one quota day, failed ones included (rows written before the provider field
    count as anthropic)."""
    p = Path(ledger)
    if not p.exists():
        return 0
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(1 for r in rows if r.get("quota_day") == day and r.get("provider", "anthropic") == provider)


def record(ledger: Path, row: Dict) -> None:
    p = Path(ledger)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
