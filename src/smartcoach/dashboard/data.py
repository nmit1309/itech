"""Nạp và kiểm tra dữ liệu cho dashboard. Mọi file chỉ được đọc, không ghi.

Nguồn:
- outputs/3d/tactic_oof.parquet (dự đoán OOF của M4, 3d-1), sha256 phải khớp reports/3d1/output_sha256.txt.
- data/real/possessions_index.csv: chỉ đọc các cột trong METADATA_COLUMNS (whitelist).
- data/real/possessions_unlabeled.pkl: chỉ lấy tensor quỹ đạo [T, 11, 2].
"""

from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

TACTICS4 = ["pick_and_roll", "isolation", "motion_offense", "fast_break"]
CLASSES5 = TACTICS4 + ["ambiguous"]
P4_COLS = [f"p4_{t}" for t in TACTICS4]
P5_COLS = [f"p5_{t}" for t in CLASSES5]
OOF_COLUMNS = [
    "possession_id", "game_id", "fold", "excluded_from_fit", "weak_label", "tactic", "confidence",
    *P5_COLS, *P4_COLS,
]
OOF_ROWS = 12089
# Whitelist: chỉ các cột này được đọc từ chỉ số possession của pipeline.
METADATA_COLUMNS = ["possession_id", "quarter", "game_clock_start", "T", "offense_team"]
PROB_TOL = 1e-4

# Mã đội NBA (team id của stats.nba.com) -> viết tắt.
TEAM_ABBR = {
    1610612737: "ATL", 1610612738: "BOS", 1610612739: "CLE", 1610612740: "NOP", 1610612741: "CHI",
    1610612742: "DAL", 1610612743: "DEN", 1610612744: "GSW", 1610612745: "HOU", 1610612746: "LAC",
    1610612747: "LAL", 1610612748: "MIA", 1610612749: "MIL", 1610612750: "MIN", 1610612751: "BKN",
    1610612752: "NYK", 1610612753: "ORL", 1610612754: "IND", 1610612755: "PHI", 1610612756: "PHX",
    1610612757: "POR", 1610612758: "SAC", 1610612759: "SAS", 1610612760: "OKC", 1610612761: "TOR",
    1610612762: "UTA", 1610612763: "MEM", 1610612764: "WAS", 1610612765: "DET", 1610612766: "CHA",
}


class DashboardDataError(RuntimeError):
    """Dữ liệu đầu vào không hợp lệ: thiếu file, sha256 sai hoặc sai schema."""


@dataclass(frozen=True)
class DashboardPaths:
    oof: Path
    sha_file: Path
    index: Path
    possessions: Path

    @property
    def is_default(self) -> bool:
        return self.oof == ROOT / "outputs/3d/tactic_oof.parquet"

    @classmethod
    def from_env(cls) -> "DashboardPaths":
        """Mặc định là đường dẫn của repo; biến môi trường SMARTCOACH_* chỉ dùng cho test."""
        def get(name: str, default: str) -> Path:
            return Path(os.environ.get(name, str(ROOT / default)))

        return cls(
            oof=get("SMARTCOACH_OOF", "outputs/3d/tactic_oof.parquet"),
            sha_file=get("SMARTCOACH_SHA_FILE", "reports/3d1/output_sha256.txt"),
            index=get("SMARTCOACH_INDEX", "data/real/possessions_index.csv"),
            possessions=get("SMARTCOACH_POSSESSIONS", "data/real/possessions_unlabeled.pkl"),
        )


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha256(sha_file: Path, name: str = "tactic_oof.parquet") -> str:
    """Đọc hash dạng `<hex> *<tên>` (định dạng sha256sum) cho đúng tên file."""
    sha_file = Path(sha_file)
    if not sha_file.exists():
        raise DashboardDataError(f"Thiếu file sha256: {sha_file}")
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name:
            return parts[0].lower()
    raise DashboardDataError(f"Không có dòng sha256 cho {name} trong {sha_file}")


def check_sha256(path: Path, sha_file: Path) -> str:
    path = Path(path)
    if not path.exists():
        raise DashboardDataError(f"Thiếu file dự đoán: {path}")
    want = expected_sha256(sha_file, path.name)
    got = sha256_of(path)
    if got != want:
        raise DashboardDataError(
            f"sha256 của {path.name} không khớp {Path(sha_file).name}: có {got}, cần {want}. "
            "Không hiển thị dữ liệu này."
        )
    return got


def validate_oof(df: pd.DataFrame, expected_rows: Optional[int] = None) -> pd.DataFrame:
    """Kiểm tra schema của tactic_oof; trả về chính df (không sửa) nếu hợp lệ."""
    missing = [c for c in OOF_COLUMNS if c not in df.columns]
    if missing:
        raise DashboardDataError(f"tactic_oof thiếu cột: {missing}")
    if expected_rows is not None and len(df) != expected_rows:
        raise DashboardDataError(f"tactic_oof có {len(df)} dòng, cần {expected_rows}")
    if df["possession_id"].duplicated().any():
        raise DashboardDataError("possession_id bị trùng trong tactic_oof")
    bad = sorted(set(df["tactic"]) - set(TACTICS4))
    if bad:
        raise DashboardDataError(f"tactic có giá trị ngoài 4 lớp: {bad}")
    probs = df[P5_COLS + P4_COLS].to_numpy(dtype=float)
    if np.isnan(probs).any() or (probs < -PROB_TOL).any() or (probs > 1 + PROB_TOL).any():
        raise DashboardDataError("Xác suất ngoài [0, 1] hoặc bị thiếu")
    for cols, name in ((P5_COLS, "p5"), (P4_COLS, "p4")):
        if not np.allclose(df[cols].sum(axis=1), 1.0, atol=1e-3):
            raise DashboardDataError(f"Tổng xác suất {name}_* khác 1")
    argmax = df[P4_COLS].to_numpy().argmax(axis=1)
    if (np.array(TACTICS4)[argmax] != df["tactic"].to_numpy()).any():
        raise DashboardDataError("tactic không bằng argmax của p4_*")
    if not np.allclose(df[P4_COLS].max(axis=1), df["confidence"], atol=1e-6):
        raise DashboardDataError("confidence không bằng max của p4_*")
    return df


def load_oof(paths: DashboardPaths) -> pd.DataFrame:
    check_sha256(paths.oof, paths.sha_file)
    df = pd.read_parquet(paths.oof)
    return validate_oof(df, OOF_ROWS if paths.is_default else None)


def load_metadata(index_path: Path) -> pd.DataFrame:
    """Chỉ đọc các cột trong METADATA_COLUMNS; các cột khác của file không được nạp."""
    index_path = Path(index_path)
    if not index_path.exists():
        raise DashboardDataError(f"Thiếu chỉ số possession: {index_path}")
    meta = pd.read_csv(index_path, usecols=METADATA_COLUMNS, dtype={"possession_id": str}, encoding="utf-8")
    team = pd.to_numeric(meta.pop("offense_team"), errors="coerce")
    meta["team"] = team.map(lambda v: TEAM_ABBR.get(int(v), str(int(v))) if pd.notna(v) else "?")
    return meta


def load_table(paths: DashboardPaths) -> pd.DataFrame:
    """tactic_oof nối trái với metadata; số dòng giữ nguyên."""
    oof = load_oof(paths)
    meta = load_metadata(paths.index)
    table = oof.merge(meta, on="possession_id", how="left", validate="one_to_one")
    table["team"] = table["team"].fillna("?")
    return table


def load_trajectories(path: Path, ids: Optional[set] = None) -> Dict[str, np.ndarray]:
    """possession_id -> tensor [T, 11, 2] (0-4 tấn công, 5-9 phòng thủ, 10 bóng). Chỉ lấy quỹ đạo."""
    path = Path(path)
    if not path.exists():
        raise DashboardDataError(f"Thiếu file tensor: {path}")
    with path.open("rb") as f:
        possessions = pickle.load(f)
    return {
        p.possession_id: np.asarray(p.trajectory)
        for p in possessions
        if ids is None or p.possession_id in ids
    }
