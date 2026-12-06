"""Hằng số dùng chung của dashboard (thứ tự lớp, tên cột xác suất) và sha256 của file. Chỉ đọc, không ghi."""

from __future__ import annotations

import hashlib
from pathlib import Path

TACTICS4 = ["pick_and_roll", "isolation", "motion_offense", "fast_break"]
CLASSES5 = TACTICS4 + ["ambiguous"]
P4_COLS = [f"p4_{t}" for t in TACTICS4]
P5_COLS = [f"p5_{t}" for t in CLASSES5]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
