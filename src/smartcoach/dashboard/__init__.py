"""Giai đoạn 4: logic thuần cho dashboard nhận diện chiến thuật (chỉ hiển thị, khám phá).

app/streamlit_app.py chỉ gọi các hàm ở đây. Không huấn luyện, không chạy model, không ghi file dữ liệu.
"""

from smartcoach.dashboard.data import (
    DashboardDataError,
    DashboardPaths,
    P4_COLS,
    P5_COLS,
    TACTICS4,
    check_sha256,
    expected_sha256,
    load_metadata,
    load_oof,
    load_table,
    load_trajectories,
    sha256_of,
    validate_oof,
)
from smartcoach.dashboard.aggregate import (
    distribution,
    filter_by_confidence,
    format_clock,
    game_table,
    possession_probs,
)

__all__ = [
    "DashboardDataError",
    "DashboardPaths",
    "P4_COLS",
    "P5_COLS",
    "TACTICS4",
    "check_sha256",
    "expected_sha256",
    "load_metadata",
    "load_oof",
    "load_table",
    "load_trajectories",
    "sha256_of",
    "validate_oof",
    "distribution",
    "filter_by_confidence",
    "format_clock",
    "game_table",
    "possession_probs",
]
