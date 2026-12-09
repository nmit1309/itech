"""Giai đoạn 4B-3: các trang Streamlit (AppTest) trên bundle dựng tạm từ artifact thật.

- mọi số trên text đã render nằm trong numbers.json (sổ số liệu), trong một artifact có khai báo (bundle / file
  tracked có sha256 trong manifest), hoặc là hằng thiết kế có lý do (STRUCTURE);
- trang Bối cảnh đánh dấu "đạt" đúng 2 phép;
- từ cấm (v0 + danh sách 4c) không có trong text đã render và mã nguồn của các trang mới.
Bỏ qua khi máy không có input khóa (gitignore).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smartcoach import numbers as nb
from smartcoach.dashboard import bundle as bd
from smartcoach.dashboard import context as ctx
from smartcoach.dashboard import text
from smartcoach.dashboard import view
from smartcoach.dashboard.ui.components import visible_text
from smartcoach.dashboard.view import fmt

ROOT = Path(__file__).resolve().parents[1]
PAGES = {"home": "app/Home.py", "poss": "app/pages/1_Possession.py", "ctx": "app/pages/2_Boi_canh.py",
         "model": "app/pages/3_Mo_hinh.py"}
REAL = all(bd.BundlePaths().p(r).exists() for r in (bd.BundlePaths.pkl, bd.BundlePaths.oof, bd.BundlePaths.joined))
pytestmark = pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")

# Design constants that may print as numbers, each with its reason (like reports/numbers_ignore.csv).
STRUCTURE = {
    "1": "hiệp 1 / hạng 1 (ô của prereg 3d-2, thứ hạng)",
    "2": "ô 'còn dưới 2 phút', 'còn 2–6 phút' (prereg 3d-2)",
    "3": "hiệp 3 (prereg 3d-2)",
    "4": "hiệp 4 (prereg 3d-2)",
    "5": "hạng 5 (bảng top 5 SHAP theo lớp)",
    "6": "ô 'còn trên 6 phút', 'còn 2–6 phút' (prereg 3d-2)",
    "13": "số đặc trưng ngoài top 8 của waterfall (21 − 8)",
}
# v0 list + list 4c of prompt 4B; 'điểm' only as the unit 'điểm %'
FORBIDDEN = ["points", "ppp", "đề xuất", "tối ưu", "recommend", "nên dùng", "nên chạy", "hiệu quả", "advisor",
             "explainer", "gây ra", "dẫn đến", "dự báo chiến thuật", "khuyến nghị", "đáng tin cậy cao",
             "tần suất thật"]
FORBIDDEN_RE = [re.compile(r"điểm(?!\s*%)"), re.compile(r"đội\s+(dùng|sử dụng|chạy)")]


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def forbidden_hits(s: str):
    s = _norm(s)
    plain = _strip_accents(s)
    hits = [w for w in FORBIDDEN if w in s or _strip_accents(w) in plain]
    hits += [r.pattern for r in FORBIDDEN_RE if r.search(s)]
    return hits


@pytest.fixture(autouse=True)
def ollama_not_running(monkeypatch):
    """The sidebar status line must not depend on whether Ollama runs on the test machine (D45)."""
    from smartcoach.llm import local
    monkeypatch.setattr(local, "status", lambda c, **k: local.Status(False))


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("bundle")
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    return d


SEGMENTED = ("dim", "cell")      # 4B-UI: the context page uses segmented buttons (same keys as the former selectboxes)


def _run(bundle_dir, page, monkeypatch, **widgets):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(bundle_dir))
    monkeypatch.setenv("SMARTCOACH_LLM_CACHE_DIR", str(bundle_dir / "llm_cache_empty"))   # no cached LLM text
    at = AppTest.from_file(str(ROOT / PAGES[page]), default_timeout=120).run()
    for key, value in widgets.items():
        w = at.button_group(key=key) if key in SEGMENTED else at.selectbox(key=key)   # 4B-UI: dim/cell segmented
        w.set_value(value).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def _shown(at) -> str:
    parts = []
    for kind in ("title", "header", "subheader", "caption", "markdown", "warning", "info", "error"):
        parts += [str(e.value) for e in getattr(at, kind)]
    for e in at.get("html"):                 # 4B-UI: st.html blocks (hero, bar lists, tiles, notes) are scanned too
        parts.append(visible_text(e.proto.body))
    for e in at.dataframe:
        v = e.value
        shown_index = [str(i) for i in v.index] if v.index.dtype == object else []   # hide_index tables: no index
        parts += [str(c) for c in v.columns] + shown_index + v.astype(str).agg(" ".join, axis=1).tolist()
    return "\n".join(parts)


def _formatted(values) -> set:
    """Every way the pages print an artifact value: fmt with 0-3 decimals (signed or not), integers."""
    out = set()
    for v in values:
        if v is None or isinstance(v, (bool, np.bool_)) or (isinstance(v, float) and np.isnan(v)):
            continue
        if isinstance(v, (int, float, np.integer, np.floating)):
            for d in range(4):
                out |= {fmt(float(v), d), fmt(float(v), d, sign=True), fmt(float(v) * 100, d, pct=True)}
            if float(v).is_integer():
                out.add(str(int(v)))
        elif isinstance(v, str) and re.fullmatch(r"\d+", v):
            out.add(v)
    return {t.printed for s in out for t in nb.extract_tokens(s)}


def _numeric_cells(df: pd.DataFrame):
    return [x for c in df.columns for x in df[c].tolist() if not isinstance(x, (list, np.ndarray))]


def _registry(bundle_dir) -> set:
    nums = json.loads((bundle_dir / "numbers.json").read_text(encoding="utf-8"))
    return {v["printed"] for v in nums.values()}


def _unexplained(shown: str, allowed: set):
    return sorted({t.printed for t in nb.extract_tokens(shown)} - allowed - set(STRUCTURE))


# ---------------------------------------------------------------- pages
def test_home(bundle_dir, monkeypatch):
    at = _run(bundle_dir, "home", monkeypatch)
    nums = json.loads((bundle_dir / "numbers.json").read_text(encoding="utf-8"))
    assert at.warning[0].value == text.banner(lambda k: nums[k]["printed"])
    shown = _shown(at)
    for key in ("r3_m4_macro_f1", "r3_m4_minus_m3", "r4_m3_ambiguous_n", "r5_gap_human", "r6_spearman_all",
                "c1_isolation_diff_pp", "c1_motion_diff_pp"):
        assert nums[key]["printed"] in shown, key
    # D54: the LSTM example reads the M6 rank cells and the row count of 1c_points.csv (sha256 in the manifest)
    pts = pd.read_csv(ROOT / view.RANK_FILE)
    m6 = pts[pts["model"].str.startswith("M6_")]
    ranks = {str(int(v)) for v in list(m6["rank_weak"]) + list(m6["rank_emain"])} | {str(len(pts))}
    assert view.lstm_rank_example(view._load(str(bundle_dir))) in " ".join(shown.split())
    assert _unexplained(shown, _registry(bundle_dir) | ranks) == []
    assert all(x in shown for x in text.LIMITATIONS + text.LIMITATIONS_HOME_ONLY)   # D51
    assert not forbidden_hits(shown)


@pytest.mark.parametrize("which", ["D1", "D3", "nonshap"])
def test_possession(bundle_dir, monkeypatch, which):
    P = pd.read_parquet(bundle_dir / "possessions.parquet")
    if which == "nonshap":
        row = P[~P["has_shap"] & (P["interp_ratio"] > 0)].iloc[0]
        widgets = {"game": row["game_id"], "possession": row["possession_id"]}
        scope = "Tất cả"
    else:
        row = P[P["demo_group"] == which].iloc[0]
        widgets = {"game": row["game_id"], "possession": row["possession_id"]}
        scope = "Demo"
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(bundle_dir))
    monkeypatch.setenv("SMARTCOACH_LLM_CACHE_DIR", str(bundle_dir / "llm_cache_empty"))   # no cached LLM text
    at = AppTest.from_file(str(ROOT / PAGES["poss"]), default_timeout=120).run()
    at.radio(key="scope").set_value(scope).run()
    for k, v in widgets.items():
        at.selectbox(key=k).set_value(v).run()
    assert not at.exception and not at.error
    shown = _shown(at)
    assert "Được model phân loại là" in shown and "Nguồn dự đoán:" in shown
    assert ("M4 B0" in shown) == bool(row["has_shap"]) and ("OOF" in shown) == (not row["has_shap"])
    if row["has_shap"]:
        assert text.SHAP_NOTE in shown
        feat_table = [e.value for e in at.dataframe if text.LEVEL_COLUMN in e.value.columns]
        assert len(feat_table) == 1 and set(feat_table[0][text.LEVEL_COLUMN]) <= {"thấp", "trung bình", "cao"}
        assert text.LEVEL_HELP in (ROOT / PAGES["poss"]).read_text(encoding="utf-8") or \
            "text.LEVEL_HELP" in (ROOT / PAGES["poss"]).read_text(encoding="utf-8")   # tooltip on the column
    else:
        assert text.SHAP_NONE in shown
    if isinstance(row["human_label"], str):
        assert "Nhãn người" in shown
    else:
        assert "Nhãn người" not in shown
    assert (text.POSS_DIRECTION in shown) == bool(json.loads(
        (bundle_dir / "manifest.json").read_text(encoding="utf-8"))["attack_direction"]["normalized"])
    sd = pd.read_parquet(bundle_dir / "shap_detail.parquet")
    allowed = _registry(bundle_dir) | _formatted(_numeric_cells(P[P["possession_id"] == row["possession_id"]]))
    allowed |= _formatted(_numeric_cells(sd[sd["possession_id"] == row["possession_id"]]))
    allowed.add(row["game_id"])
    assert _unexplained(shown, allowed) == []
    assert not forbidden_hits(shown)


@pytest.mark.parametrize("dim,cell", [(d, c) for d, cells in ctx.DIMENSIONS.items() for c in cells])
def test_context_page(bundle_dir, monkeypatch, dim, cell):
    at = _run(bundle_dir, "ctx", monkeypatch, dim=dim)
    at.button_group(key="cell").set_value(cell).run()
    assert not at.exception and not at.error
    shown = _shown(at)
    hit = ctx.comparison_for_cell(dim, cell)
    if hit is None:
        assert text.CTX_NO_COMPARISON in shown
        assert not at.dataframe
    else:
        df = at.dataframe[0].value
        n_pass = int((df["kết luận"] == "Đạt quy tắc kết luận").sum())
        assert n_pass == (2 if hit[0] == "C1" else 0)
        if hit[0] == "C2":
            fb = df[df["lớp được model phân loại"] == "fast break"]["kết luận"].iloc[0]
            assert fb == "CI không chứa 0 nhưng không đạt quy tắc kết luận (kiểm tra dấu với nhãn weak thất bại)"
            assert (df["kết luận"] == "Không đủ bằng chứng").sum() == 3
    c = pd.read_parquet(bundle_dir / "context.parquet")
    assert _unexplained(shown, _registry(bundle_dir) | _formatted(_numeric_cells(c))) == []
    assert "tỉ lệ" not in " ".join(at.dataframe[0].value.columns) if at.dataframe else True
    assert not forbidden_hits(shown)


def test_context_page_passes_exactly_two_overall(bundle_dir, monkeypatch):
    seen = {}
    for dim, cell in (("time_left", "lt2"), ("quarter", "q1")):
        at = _run(bundle_dir, "ctx", monkeypatch, dim=dim)
        at.button_group(key="cell").set_value(cell).run()
        df = at.dataframe[0].value
        for t, s in zip(df["lớp được model phân loại"], df["kết luận"]):
            seen[(ctx.comparison_for_cell(dim, cell)[0], t)] = s
    assert sorted(k for k, s in seen.items() if s == "Đạt quy tắc kết luận") == [("C1", "isolation"),
                                                                                 ("C1", "motion offense")]


def test_model_page(bundle_dir, monkeypatch):
    at = _run(bundle_dir, "model", monkeypatch)
    shown = _shown(at)
    man = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    vals = []
    for rel in man["model_page_artifacts_sha256"]:
        if rel.endswith(".csv"):
            vals += _numeric_cells(pd.read_csv(ROOT / rel))
        elif rel.endswith(".json"):
            vals += [v for _, v in nb.flatten(json.loads((ROOT / rel).read_text(encoding="utf-8")))]
    assert _unexplained(shown, _registry(bundle_dir) | _formatted(vals)) == []
    assert "Giải thích bằng lời" not in shown       # no LLM cell on this page
    assert text.LLM_TITLE_AI not in shown
    assert not forbidden_hits(shown)


def test_model_page_refuses_changed_artifact(bundle_dir, tmp_path):
    from smartcoach.dashboard import view
    b = view._load(str(bundle_dir))
    b.manifest["model_page_artifacts_sha256"]["reports/3.5c/run1/1c_points.csv"] = "0" * 64
    try:
        with pytest.raises(bd.BundleError):
            view.model_page_file(b, "reports/3.5c/run1/1c_points.csv")
    finally:
        view._load.cache_clear()


# ---------------------------------------------------------------- sources
def test_new_page_sources_have_no_forbidden_words_and_no_typed_numbers():
    files = [ROOT / p for p in PAGES.values()] + [ROOT / "src/smartcoach/dashboard" / f
                                                  for f in ("__init__.py", "data.py", "plots.py", "text.py", "view.py",
                                                            "ui/__init__.py", "ui/theme.py", "ui/components.py",
                                                            "context.py", "bundle.py")]
    for f in files:
        src = f.read_text(encoding="utf-8").replace("1c_points", "")   # a file name, not wording
        assert not forbidden_hits(src), f.name
    # strings of the 4B part of text.py: no number token (numbers go through {key} or fmt)
    src = (ROOT / "src/smartcoach/dashboard/text.py").read_text(encoding="utf-8")
    part = src.split("Giai đoạn 4B (multipage)", 1)[1]
    strings = re.findall(r'"((?:[^"\\]|\\.)*)"', part)
    typed = [x for x in strings if nb.extract_tokens(re.sub(r"\{[a-z0-9_]+\}", " ", x))]
    assert not typed, typed
    assert not forbidden_hits(part)


# ---------------------------------------------------------------- 4B-UI (mockup): wording of the new look
# Words of the mockup's recommendation tool that must never appear on the dashboard (D41: no PPP, no recommendation).
UI_FORBIDDEN = ["khuyến nghị", "gợi ý", "nên làm", "nên chọn", "điểm / lượt", "điểm/lượt", "kỳ vọng",
                "xếp hạng chiến thuật", "phương án", "trợ lý chiến thuật", "đồng hồ tấn công", "chênh lệch tỉ số"]
UI_FORBIDDEN_RE = [re.compile(r"\bEV\b")]                        # case-sensitive: 'level' is not 'EV'
# Mandatory wording that already existed before 4B-UI and may not change (banner, limitations): negation or a term.
UI_ALLOWED_PHRASES = ["không gợi ý chiến thuật", "nhãn gợi ý"]


def ui_forbidden_hits(s: str):
    low = _norm(s)
    for p in UI_ALLOWED_PHRASES:
        low = low.replace(p, " ")
    plain = _strip_accents(low)
    hits = [w for w in UI_FORBIDDEN if w in low or _strip_accents(w) in plain]
    return hits + [r.pattern for r in UI_FORBIDDEN_RE if r.search(s)]


def test_ui_forbidden_scan_catches_mockup_words():
    for w in UI_FORBIDDEN:
        assert ui_forbidden_hits(f"x {w} y"), w
        assert ui_forbidden_hits(f"x {_strip_accents(w)} y"), w          # without accents too
    assert ui_forbidden_hits("1,21 EV") and not ui_forbidden_hits("mức level")
    assert not ui_forbidden_hits("Chỉ mô tả: không gợi ý chiến thuật.")


def _all_pages_shown(bundle_dir, monkeypatch):
    P = pd.read_parquet(bundle_dir / "possessions.parquet")
    out = {p: _shown(_run(bundle_dir, p, monkeypatch)) for p in ("home", "model", "ctx")}
    for which in ("D1", "nonshap"):
        row = P[P["demo_group"] == "D1"].iloc[0] if which == "D1" else P[~P["has_shap"]].iloc[0]
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / PAGES["poss"]), default_timeout=120).run()
        at.radio(key="scope").set_value("Demo" if which == "D1" else "Tất cả").run()
        at.selectbox(key="game").set_value(row["game_id"]).run()
        at.selectbox(key="possession").set_value(row["possession_id"]).run()
        assert not at.exception and not at.error
        out[f"poss_{which}"] = _shown(at)
    return out


def _raw_html(at) -> str:
    return "\n".join(e.proto.body for e in at.get("html"))


def test_ui_text_has_no_mockup_words_on_any_page(bundle_dir, monkeypatch):
    for page, shown in _all_pages_shown(bundle_dir, monkeypatch).items():
        assert not ui_forbidden_hits(shown), (page, ui_forbidden_hits(shown))
    src = (ROOT / "src/smartcoach/dashboard/text.py").read_text(encoding="utf-8").split("4B-UI (chỉ hình thức)", 1)[1]
    assert not ui_forbidden_hits(src) and not forbidden_hits(src)     # every new UI string


NET = re.compile(r"https?://|fonts\.googleapis|fonts\.gstatic|cdn\.", re.I)


def test_nothing_is_loaded_from_the_network(bundle_dir, monkeypatch):
    from smartcoach.dashboard.ui import theme
    assert not NET.search(theme.css())
    for f in list((ROOT / "app").rglob("*.py")) + list((ROOT / "src/smartcoach/dashboard/ui").glob("*.py")) + \
            [ROOT / ".streamlit/config.toml"]:
        assert not NET.search(f.read_text(encoding="utf-8")), f
    for page in ("home", "ctx", "model", "poss"):
        at = _run(bundle_dir, page, monkeypatch)
        assert not NET.search(_raw_html(at)), page
        assert not NET.search("\n".join(str(m.value) for m in at.markdown)), page


def test_source_chip_on_every_demo_possession(bundle_dir, monkeypatch):
    """4B-UI: the hero always carries the prediction source chip (M4 B0 or OOF), on all 40 demo possessions."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(bundle_dir))
    monkeypatch.setenv("SMARTCOACH_LLM_CACHE_DIR", str(bundle_dir / "llm_cache_empty"))
    P = pd.read_parquet(bundle_dir / "possessions.parquet")
    demo = P[P["in_demo"]]
    assert len(demo) == 40
    at = AppTest.from_file(str(ROOT / PAGES["poss"]), default_timeout=120).run()
    for pid, game, src in zip(demo["possession_id"], demo["game_id"], demo["pred_source"]):
        at.selectbox(key="game").set_value(game).run()
        at.selectbox(key="possession").set_value(pid).run()
        assert not at.exception and not at.error, pid
        chips = re.findall(r'<span class="sc-chip">([^<]*)</span>', _raw_html(at))
        assert chips == [src] and src in ("M4 B0", "OOF"), (pid, chips)



def test_context_bars_in_registration_order_with_exactly_two_passing(bundle_dir, monkeypatch):
    """4B-UI: the eight registered comparisons as diverging bars, in registration order (C1, C2; tactics in the fixed
    order), never by size; exactly the two passing ones (C1 isolation, C1 motion offense) marked 'ok'."""
    from smartcoach.dashboard.data import TACTICS4
    for dim, cell in (("time_left", "gt6"), ("quarter", "q2"), ("quarter", "q4")):
        at = _run(bundle_dir, "ctx", monkeypatch, dim=dim, cell=cell)
        bars = re.findall(r'<li class="([^"]*)" data-cmp="(C\d)" data-tactic="([a-z_]+)"', _raw_html(at))
        assert [(c, t) for _, c, t in bars] == [(c, t) for c in ("C1", "C2") for t in TACTICS4]
        passed = [(c, t) for k, c, t in bars if "pass" in k.split()]
        assert passed == [("C1", "isolation"), ("C1", "motion_offense")]
        status = re.findall(r'<li class="([^"]*)"[^>]*>.*?<span class="sc-status">([^<]*)</span></li>', _raw_html(at))
        assert [s for k, s in status if "pass" in k.split()] == ["Đạt quy tắc kết luận"] * 2
        assert all(s != "Đạt quy tắc kết luận" for k, s in status if "pass" not in k.split())
    c = pd.read_parquet(bundle_dir / "context.parquet")
    by_size = c.reindex(c["diff_pp"].abs().sort_values(ascending=False).index)
    assert list(ctx.registered_order(c)["tactic"]) != list(by_size["tactic"])    # the order is not the size order
