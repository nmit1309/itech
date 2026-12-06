"""Giai đoạn 4: dashboard. Dữ liệu giả do test sinh; không đọc dữ liệu thật."""

import hashlib
import pickle
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smartcoach.dashboard import (
    DashboardDataError,
    DashboardPaths,
    P4_COLS,
    P5_COLS,
    TACTICS4,
    check_sha256,
    distribution,
    filter_by_confidence,
    game_table,
    load_metadata,
    load_table,
    validate_oof,
)
from smartcoach.dashboard import text
from smartcoach.schema import LabelSource, Possession

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
DASHBOARD_SOURCES = [APP, *sorted((ROOT / "src/smartcoach/dashboard").glob("*.py"))]
FORBIDDEN = ["points", "ppp", "đề xuất", "tối ưu", "recommend", "nên dùng", "hiệu quả", "điểm",
             "advisor", "explainer"]
# 4B: "điểm" is allowed only as the unit "điểm %" (differences of the registered 3d-2 comparisons); "1c_points"
# is a file name of reports/3.5c (tests/test_dashboard_pages.py holds the extended list for the 4B pages)
_ALLOWED_RE = re.compile(r"điểm\s*%|1c_points")


def make_oof(n_games=3, per_game=8, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        gid = f"00215000{g:02d}"
        for k in range(per_game):
            p5 = rng.dirichlet(np.ones(5))
            p4 = p5[:4] / p5[:4].sum()
            rows.append({
                "possession_id": f"{gid}_{k:04d}", "game_id": gid, "fold": g % 5,
                "excluded_from_fit": k == 0,
                "weak_label": ["ambiguous", *TACTICS4][k % 5],
                "tactic": TACTICS4[int(p4.argmax())], "confidence": float(p4.max()),
                **dict(zip(P5_COLS, p5)), **dict(zip(P4_COLS, p4)),
            })
    return pd.DataFrame(rows)


def write_fixture(tmp_path: Path, oof: pd.DataFrame | None = None) -> DashboardPaths:
    oof = make_oof() if oof is None else oof
    oof_path = tmp_path / "tactic_oof.parquet"
    oof.to_parquet(oof_path, index=False)
    digest = hashlib.sha256(oof_path.read_bytes()).hexdigest()
    sha = tmp_path / "output_sha256.txt"
    sha.write_text(f"{'0' * 64} *other.csv\n{digest} *tactic_oof.parquet\n", encoding="utf-8")
    index = pd.DataFrame({
        "game_id": oof["game_id"].astype(int), "possession_id": oof["possession_id"],
        "quarter": 1, "game_clock_start": np.linspace(720, 30, len(oof)), "T": 50,
        "offense_team": [1610612765.0 if i % 2 else 1610612737.0 for i in range(len(oof))],
        "shot_release_x": 80.0,  # cột ngoài whitelist, không được nạp
    })
    index_path = tmp_path / "possessions_index.csv"
    index.to_csv(index_path, index=False, encoding="utf-8")
    rng = np.random.default_rng(1)
    poss = [Possession(possession_id=p, game_id=g, trajectory=rng.uniform(0, 50, (12, 11, 2)),
                       label_source=LabelSource.unlabeled)
            for p, g in zip(oof["possession_id"], oof["game_id"])]
    pkl = tmp_path / "possessions_unlabeled.pkl"
    with pkl.open("wb") as f:
        pickle.dump(poss, f)
    return DashboardPaths(oof=oof_path, sha_file=sha, index=index_path, possessions=pkl)


# --- schema và sha256 ---

def test_valid_fixture_loads(tmp_path):
    paths = write_fixture(tmp_path)
    table = load_table(paths)
    assert len(table) == 24
    assert set(table["team"]) == {"ATL", "DET"}
    assert "shot_release_x" not in table.columns


def test_metadata_reads_whitelist_only(tmp_path):
    meta = load_metadata(write_fixture(tmp_path).index)
    assert set(meta.columns) == {"possession_id", "quarter", "game_clock_start", "T", "team"}


@pytest.mark.parametrize("col", ["confidence", "p5_ambiguous", "p4_isolation", "excluded_from_fit"])
def test_missing_column_raises(col):
    with pytest.raises(DashboardDataError, match="thiếu cột"):
        validate_oof(make_oof().drop(columns=col))


def test_wrong_row_count_raises():
    with pytest.raises(DashboardDataError, match="dòng"):
        validate_oof(make_oof(), expected_rows=12089)


def test_tactic_not_argmax_raises():
    df = make_oof()
    df.loc[0, "tactic"] = next(t for t in TACTICS4 if t != df.loc[0, "tactic"])
    with pytest.raises(DashboardDataError, match="argmax"):
        validate_oof(df)


def test_probs_not_summing_raise():
    df = make_oof()
    df.loc[0, "p5_ambiguous"] += 0.2
    with pytest.raises(DashboardDataError, match="p5"):
        validate_oof(df)


def test_sha_mismatch_raises(tmp_path):
    paths = write_fixture(tmp_path)
    paths.sha_file.write_text(f"{'a' * 64} *tactic_oof.parquet\n", encoding="utf-8")
    with pytest.raises(DashboardDataError, match="không khớp"):
        load_table(paths)


def test_sha_missing_entry_or_file_raises(tmp_path):
    paths = write_fixture(tmp_path)
    paths.sha_file.write_text(f"{'a' * 64} *other.csv\n", encoding="utf-8")
    with pytest.raises(DashboardDataError, match="Không có dòng sha256"):
        check_sha256(paths.oof, paths.sha_file)
    with pytest.raises(DashboardDataError, match="Thiếu file sha256"):
        check_sha256(paths.oof, tmp_path / "nope.txt")
    with pytest.raises(DashboardDataError, match="Thiếu file dự đoán"):
        check_sha256(tmp_path / "tactic_oof_missing.parquet", paths.sha_file)


# --- lọc và tổng hợp ---

def test_filter_by_confidence():
    df = make_oof()
    kept, dropped = filter_by_confidence(df, 0.5)
    assert (kept["confidence"] >= 0.5).all()
    assert dropped == int((df["confidence"] < 0.5).sum())
    assert len(kept) + dropped == len(df)
    assert filter_by_confidence(df, 0.0)[1] == 0
    assert len(filter_by_confidence(df, 1.01)[0]) == 0


def test_distribution_counts_and_shares():
    df = pd.DataFrame({
        "game_id": ["a", "a", "a", "b"],
        "tactic": ["isolation", "isolation", "fast_break", "pick_and_roll"],
    })
    d = distribution(df, "game_id").set_index(["game_id", "tactic"])
    assert d.loc[("a", "isolation"), "n"] == 2
    assert d.loc[("a", "fast_break"), "n"] == 1
    assert d.loc[("a", "motion_offense"), "n"] == 0
    assert d.loc[("a", "isolation"), "share"] == pytest.approx(2 / 3)
    assert d.loc[("b", "pick_and_roll"), "share"] == 1.0
    assert len(d) == 2 * 4
    assert d.groupby(level=0)["share"].sum().tolist() == pytest.approx([1.0, 1.0])


def test_distribution_after_filter_matches_manual_count():
    df = make_oof(n_games=4, per_game=30)
    kept, _ = filter_by_confidence(df, 0.4)
    d = distribution(kept, "game_id")
    assert d["n"].sum() == len(kept)
    manual = kept.groupby(["game_id", "tactic"]).size()
    for (g, t), n in manual.items():
        assert d[(d.game_id == g) & (d.tactic == t)]["n"].item() == n


def test_format_clock():
    from smartcoach.dashboard import format_clock
    assert format_clock(720.0) == "12:00.0"
    assert format_clock(719.98) == "12:00.0"
    assert format_clock(697.0) == "11:37.0"
    assert format_clock(5.04) == "0:05.0"
    assert format_clock(float("nan")) == ""


def test_distribution_empty():
    assert distribution(make_oof().iloc[0:0], "game_id").empty


def test_game_table_columns(tmp_path):
    table = load_table(write_fixture(tmp_path))
    gt = game_table(table, "0021500001")
    assert len(gt) == 8
    assert "nhãn weak (nhãn luật, không phải nhãn người)" in gt.columns
    assert {"p5_ambiguous", *P4_COLS} <= set(gt.columns)


# --- cấm ---

def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def test_forbidden_strings_not_in_dashboard_source():
    for path in DASHBOARD_SOURCES:
        src = _ALLOWED_RE.sub(" ", _norm(path.read_text(encoding="utf-8")))
        hits = [w for w in FORBIDDEN if w in src]
        assert not hits, f"{path.name}: {hits}"


def test_dashboard_does_not_import_advisor():
    for path in DASHBOARD_SOURCES:
        assert not re.search(r"^\s*(from|import)\s+smartcoach\.(advisor|inference|training|models)",
                             path.read_text(encoding="utf-8"), re.M), path.name


def _displayed_text(at) -> str:
    parts = []
    for kind in ("title", "header", "subheader", "caption", "markdown", "warning", "info", "error"):
        parts += [str(e.value) for e in getattr(at, kind)]
    for e in at.dataframe:
        parts += [str(c) for c in e.value.columns] + e.value.astype(str).agg(" ".join, axis=1).tolist()
    for e in list(at.selectbox) + list(at.slider) + list(at.checkbox):
        parts.append(str(e.label))
    parts += [str(e.proto) for e in at.get("plotly_chart")]
    return "\n".join(parts)


# --- smoke: AppTest ---

def _app(monkeypatch, paths):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("SMARTCOACH_OOF", str(paths.oof))
    monkeypatch.setenv("SMARTCOACH_SHA_FILE", str(paths.sha_file))
    monkeypatch.setenv("SMARTCOACH_INDEX", str(paths.index))
    monkeypatch.setenv("SMARTCOACH_POSSESSIONS", str(paths.possessions))
    return AppTest.from_file(str(APP), default_timeout=60)


def test_app_smoke(tmp_path, monkeypatch):
    at = _app(monkeypatch, write_fixture(tmp_path)).run()
    assert not at.exception
    assert [w.value for w in at.warning] == text.CAVEATS
    assert not at.error
    at.selectbox(key="game").set_value("0021500002").run()
    at.selectbox(key="possession").set_value("0021500002_0003").run()
    at.checkbox(key="show_traj").check().run()
    at.slider(key="threshold").set_value(0.5).run()
    assert not at.exception and not at.error
    assert any("bị lọc bỏ" in m.value for m in at.markdown)
    assert len(at.get("plotly_chart")) == 5  # p5, p4, quỹ đạo, theo trận, theo đội
    shown = _norm(_displayed_text(at))
    hits = [w for w in FORBIDDEN if w in shown]
    assert not hits, hits


def test_app_stops_on_bad_sha(tmp_path, monkeypatch):
    paths = write_fixture(tmp_path)
    paths.sha_file.write_text(f"{'b' * 64} *tactic_oof.parquet\n", encoding="utf-8")
    at = _app(monkeypatch, paths).run()
    assert not at.exception
    assert at.error and "không khớp" in at.error[0].value
    assert not at.dataframe
