"""Lọc và tổng hợp cho dashboard. Chỉ đếm chiến thuật model nhận diện; không có chỉ số kết quả."""

from __future__ import annotations

import math
from typing import Tuple

import pandas as pd

from smartcoach.dashboard.data import CLASSES5, P4_COLS, P5_COLS, TACTICS4


def format_clock(seconds) -> str:
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return ""
    s = round(max(0.0, float(seconds)), 1)
    minutes = int(s // 60)
    return f"{minutes}:{s - 60 * minutes:04.1f}"


def filter_by_confidence(df: pd.DataFrame, threshold: float) -> Tuple[pd.DataFrame, int]:
    """Giữ dòng có confidence >= threshold. Trả về (bảng giữ lại, số dòng bị lọc bỏ)."""
    kept = df[df["confidence"] >= threshold]
    return kept, len(df) - len(kept)


def distribution(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Bảng dài: by, tactic, n, share (share tính trong từng nhóm `by`). Lớp không có dòng ghi n = 0."""
    if df.empty:
        return pd.DataFrame(columns=[by, "tactic", "n", "share"])
    counts = (
        df.groupby([by, "tactic"]).size()
        .unstack("tactic").reindex(columns=TACTICS4).fillna(0).astype(int)
    )
    long = counts.stack().rename("n").reset_index()
    long["share"] = long["n"] / long.groupby(by)["n"].transform("sum")
    return long


def game_table(df: pd.DataFrame, game_id: str) -> pd.DataFrame:
    """Bảng possession của một trận, theo thứ tự id."""
    g = df[df["game_id"] == game_id].sort_values("possession_id")
    out = pd.DataFrame({
        "possession_id": g["possession_id"],
        "hiệp": g.get("quarter"),
        "đồng hồ": g["game_clock_start"].map(format_clock) if "game_clock_start" in g else None,
        "đội tấn công": g.get("team"),
        "T (khung)": g.get("T"),
        "chiến thuật ép chọn": g["tactic"],
        "độ tin cậy": g["confidence"],
        **{c: g[c] for c in P4_COLS},
        "p5_ambiguous": g["p5_ambiguous"],
        "nhãn weak (nhãn luật, không phải nhãn người)": g["weak_label"],
        "đã gán tay (loại khỏi fit)": g["excluded_from_fit"],
    })
    return out.reset_index(drop=True)


def possession_probs(row: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(p5 theo 5 lớp, p4 theo 4 lớp) dạng bảng class, prob."""
    p5 = pd.DataFrame({"lớp": CLASSES5, "xác suất": [float(row[c]) for c in P5_COLS]})
    p4 = pd.DataFrame({"lớp": TACTICS4, "xác suất": [float(row[c]) for c in P4_COLS]})
    return p5, p4
