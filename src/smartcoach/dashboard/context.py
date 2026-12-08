"""Trang Bối cảnh (Giai đoạn 4B): chỉ 8 phép so sánh đã đăng ký ở 3d-2 (configs/3d2_prereg.yaml), không tỉ lệ tuyệt đối.

Trạng thái một phép được tính lại từ đủ ba điều kiện của quy tắc kết luận đã đăng ký (Holm CI loại 0 theo step-down,
bốn dấu a/b/i/iii cùng chiều, feature_overlap = false), không chỉ đọc cột `distinguishable`; hai cách phải khớp.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd

# Chiều hiển thị (không có shot clock: cột không đáng tin, ô < 20 s nằm trong danh sách cấm; không có tỉ số / clutch).
DIMENSIONS: Dict[str, List[str]] = {
    "time_left": ["gt6", "m2_6", "lt2"],
    "quarter": ["q1", "q2", "q3", "q4", "ot"],
    "half": ["first", "second"],
}
DIMENSION_VI = {"time_left": "Thời gian còn lại của hiệp", "quarter": "Hiệp", "half": "Nửa trận"}
CELL_VI = {
    "gt6": "còn trên 6 phút", "m2_6": "còn 2–6 phút", "lt2": "còn dưới 2 phút",
    "q1": "hiệp 1", "q2": "hiệp 2", "q3": "hiệp 3", "q4": "hiệp 4", "ot": "hiệp phụ",
    "first": "nửa đầu", "second": "nửa sau",
}
# Ô của từng phép, theo configs/3d2_prereg.yaml (C1: x "time_left lt2", ref "time_left gt6";
# C2: x "quarter q4 or ot", ref "quarter q1"). Kiểm lại với prereg khi build.
COMPARISON_CELLS: Dict[str, Dict[str, Tuple[str, List[str]]]] = {
    "C1": {"x": ("time_left", ["lt2"]), "ref": ("time_left", ["gt6"])},
    "C2": {"x": ("quarter", ["q4", "ot"]), "ref": ("quarter", ["q1"])},
}
SIGN_COLS = ["sign_a", "sign_b", "sign_i", "sign_iii"]
SIGN_VI = {"sign_a": "ép chọn", "sign_b": "xác suất mềm", "sign_i": "độ tin cậy ≥ 0,6", "sign_iii": "nhãn weak"}

STATUS_PASSED = "passed"
STATUS_CI_ONLY = "ci_excludes_0_rule_failed"
STATUS_INSUFFICIENT = "insufficient"


def parse_prereg_cells(prereg: dict) -> Dict[str, Dict[str, Tuple[str, List[str]]]]:
    """C1/C2 cells from configs/3d2_prereg.yaml (strings 'dim cell' or 'dim a or b')."""
    regs = prereg["comparisons"]["list"]
    out = {}
    for cid in ("C1", "C2"):
        out[cid] = {}
        for side in ("x", "ref"):
            dim, rest = regs[cid][side].split(" ", 1)
            out[cid][side] = (dim, [c.strip() for c in rest.split(" or ")])
    return out


def comparison_status(row: pd.Series) -> Tuple[str, List[str]]:
    """(status, failed condition names) of one comparison row under the registered conclusion rule."""
    signs = [row[c] for c in SIGN_COLS]
    failed = []
    if not bool(row["holm_excludes_0"]):
        failed.append("holm")
    ref = signs[0]
    bad_signs = [c for c, s in zip(SIGN_COLS, signs) if pd.isna(s) or s != ref or s == 0]
    failed += bad_signs
    if bool(row["feature_overlap"]):
        failed.append("feature_overlap")
    if not failed:
        return STATUS_PASSED, []
    if "holm" not in failed:
        return STATUS_CI_ONLY, failed
    return STATUS_INSUFFICIENT, failed


def status_text(status: str, failed: List[str]) -> str:
    if status == STATUS_PASSED:
        return "Đạt quy tắc kết luận"
    if status == STATUS_CI_ONLY:
        if failed == ["sign_iii"]:
            return "CI không chứa 0 nhưng không đạt quy tắc kết luận (kiểm tra dấu với nhãn weak thất bại)"
        what = ", ".join(f"dấu theo {SIGN_VI[f]}" if f in SIGN_VI else f for f in failed)
        return f"CI không chứa 0 nhưng không đạt quy tắc kết luận (kiểm tra thất bại: {what})"
    return "Không đủ bằng chứng"


def build_context_table(comparisons: pd.DataFrame) -> pd.DataFrame:
    """8 registered comparisons, differences x100 (pp); no absolute shares."""
    rows = []
    for _, r in comparisons.sort_values(["comparison", "tactic"]).iterrows():
        status, failed = comparison_status(r)
        if (status == STATUS_PASSED) != bool(r["distinguishable"]):
            raise ValueError(f"{r['comparison']} {r['tactic']}: recomputed status differs from 'distinguishable'")
        cells = COMPARISON_CELLS[r["comparison"]]
        rows.append({
            "comparison": r["comparison"], "tactic": r["tactic"],
            "dimension": cells["x"][0], "x_cells": ",".join(cells["x"][1]), "ref_cells": ",".join(cells["ref"][1]),
            "n_x": int(r["n_x"]), "n_ref": int(r["n_ref"]),
            "diff_pp": float(r["diff_a"]) * 100, "holm_ci_lo_pp": float(r["holm_ci_lo"]) * 100,
            "holm_ci_hi_pp": float(r["holm_ci_hi"]) * 100,
            "holm_excludes_0": bool(r["holm_excludes_0"]), "feature_overlap": bool(r["feature_overlap"]),
            **{c: int(r[c]) for c in SIGN_COLS},
            "status": status, "failed": ",".join(failed), "status_text": status_text(status, failed),
        })
    return pd.DataFrame(rows)


def comparison_for_cell(dimension: str, cell: str) -> Optional[Tuple[str, str]]:
    """(comparison id, 'x' | 'ref') when the cell is a side of a registered comparison, else None."""
    for cid, sides in COMPARISON_CELLS.items():
        for side, (dim, cells) in sides.items():
            if dim == dimension and cell in cells:
                return cid, side
    return None


# ---------------------------------------------------------------- 4B-UI: registration order (never by size)
REGISTERED_ORDER = ["C1", "C2"]       # configs/3d2_prereg.yaml comparisons.list (tier A; C3, C4 not run)


def registered_order(table: pd.DataFrame) -> pd.DataFrame:
    """Rows in registration order: comparison as listed in the prereg, then the four tactics in the project's fixed
    order (data.TACTICS4). Never sorted by the size of the difference, so the page is not a ranking."""
    from smartcoach.dashboard.data import TACTICS4
    key_c = table["comparison"].map({c: i for i, c in enumerate(REGISTERED_ORDER)})
    key_t = table["tactic"].map({t: i for i, t in enumerate(TACTICS4)})
    if key_c.isna().any() or key_t.isna().any():
        raise ValueError("context table has a comparison or tactic outside the registered list")
    return table.assign(_c=key_c, _t=key_t).sort_values(["_c", "_t"]).drop(columns=["_c", "_t"]).reset_index(drop=True)
