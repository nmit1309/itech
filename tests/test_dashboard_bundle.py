"""Giai đoạn 4B-2: bundle dashboard (tái lập, gói mù, nhãn người, số dự đoán theo lớp), trạng thái 8 phép 3d-2, guard.

Test dùng dữ liệu thật bị bỏ qua khi máy không có input (gitignore); test còn lại chạy trên file tracked hoặc giả.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smartcoach.dashboard import bundle as bd
from smartcoach.dashboard import context as ctx

ROOT = Path(__file__).resolve().parents[1]
SNAP = {"commit": "test", "dirty": False, "state": "test"}
REAL_INPUTS = [bd.BundlePaths().p(r) for r in (bd.BundlePaths.pkl, bd.BundlePaths.oof, bd.BundlePaths.joined,
                                                bd.BundlePaths.blind_key, bd.BundlePaths.shap_dir)]
needs_real = pytest.mark.skipif(not all(p.exists() for p in REAL_INPUTS), reason="locked inputs not on this machine")


def _files(d: Path):
    return {f.relative_to(d).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(d.rglob("*")) if f.is_file()}


@pytest.fixture(scope="module")
def two_builds(tmp_path_factory):
    if not all(p.exists() for p in REAL_INPUTS):
        pytest.skip("locked inputs not on this machine")
    outs = []
    for name in ("b1", "b2"):
        d = tmp_path_factory.mktemp(name)
        bd.build_bundle(d, SNAP)
        outs.append(d)
    return outs


# ---------------------------------------------------------------- real bundle
@needs_real
def test_bundle_is_reproducible(two_builds):
    a, b = two_builds
    fa, fb = _files(a), _files(b)
    assert fa == fb
    assert len([k for k in fa if k.startswith("traj/")]) == 40


@needs_real
def test_bundle_holds_no_blind_pack_id(two_builds):
    out = two_builds[0]
    paths = bd.BundlePaths()
    stage1 = bd.blind_stage1_ids(paths)
    pipe = set(bd.blind_pipe_ids(paths))
    assert len(pipe) == 60
    needles = [x.encode("utf-8") for x in pipe]
    for f in out.rglob("*"):
        if f.is_file():
            data = f.read_bytes()      # parquet is written uncompressed, so ids would appear as bytes
            assert not any(n in data for n in needles), f.name
            assert f.stem not in pipe
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["blind_pack_excluded_sha256"] == sorted(hashlib.sha256(x.encode()).hexdigest() for x in pipe)
    assert man["counts"]["blind_dropped"] == 60
    assert man["counts"]["possessions"] == man["counts"]["oof_rows"] - 60
    # Stage 1 id strings of the key that equal a pipe_id name a DIFFERENT possession (reviewer: keep, 06/12/2026)
    poss = pd.read_parquet(out / "possessions.parquet")
    collide = set(poss["possession_id"]) & stage1
    assert not (collide & pipe)
    assert man["blind_stage1_string_collisions"]["n"] == len(collide)


@needs_real
def test_human_labels_only_on_the_160_allowed(two_builds):
    out = two_builds[0]
    j = pd.read_parquet(ROOT / bd.BundlePaths.joined, columns=["pipe_id", "in_E-main"])
    allowed = set(j.loc[j["in_E-main"], "pipe_id"]) - set(bd.blind_pipe_ids(bd.BundlePaths()))
    assert len(allowed) == 160
    poss = pd.read_parquet(out / "possessions.parquet")
    assert set(poss.loc[poss["human_label"].notna(), "possession_id"]) == allowed
    demo = pd.read_parquet(out / "demo_detail.parquet")
    assert set(demo.loc[demo["human_label"].notna(), "possession_id"]) <= allowed
    for name in ("shap_detail.parquet", "context.parquet"):
        assert "human_label" not in pd.read_parquet(out / name).columns


@needs_real
def test_bundle_contents(two_builds):
    out = two_builds[0]
    man = bd.load_manifest(out)
    poss = pd.read_parquet(out / "possessions.parquet")
    assert man["git"]["dirty"] is False
    assert len(poss) == man["counts"]["possessions"] and poss["possession_id"].is_unique
    assert "shot_clock_start" not in poss.columns
    assert set(poss["pred_source"]) == {bd.PRED_SOURCE_B0, bd.PRED_SOURCE_OOF}
    assert (poss["has_shap"] == (poss["pred_source"] == bd.PRED_SOURCE_B0)).all()
    assert man["m4b0_checks"]["set_a_pred_counts_equal_shap_info"] is True
    assert man["m4b0_checks"]["set_b_max_abs_diff_shap_vs_locked"] <= 1e-4
    p5 = poss.loc[poss["has_shap"], [f"m4b0_p5_{c}" for c in bd.CLASSES5]].to_numpy()
    assert np.allclose(p5.sum(axis=1), 1.0, atol=1e-6)
    demo = pd.read_parquet(out / "demo_detail.parquet")
    assert len(demo) == 40 and demo["has_shap"].all()
    assert demo.groupby("demo_group").size().to_dict() == bd.DEMO_PLAN
    assert man["demo"]["shortfall"] == {}
    t = np.load(out / "traj" / f"{demo['possession_id'].iloc[0]}.npy", allow_pickle=False)
    assert t.ndim == 3 and t.shape[1:] == (11, 2) and len(demo["holder_track"].iloc[0]) == t.shape[0]
    assert isinstance(man["attack_direction"]["normalized"], bool)
    nums = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    assert nums["r3_m4_macro_f1"]["printed"] == "0,491"


@needs_real
def test_pred_count_mismatch_stops_the_build(tmp_path, monkeypatch):
    real = bd.check_shap_info

    def tampered(paths):
        info = real(paths)
        info["seeds"]["42"]["checks"]["a"]["pred_counts"][0] += 1
        return info

    monkeypatch.setattr(bd, "check_shap_info", tampered)
    with pytest.raises(bd.BundleError, match="predicted counts"):
        bd.build_bundle(tmp_path, SNAP)


def test_dirty_snapshot_is_refused(tmp_path):
    with pytest.raises(bd.BundleError, match="dirty=false"):
        bd.build_bundle(tmp_path, {"commit": "x", "dirty": True, "state": "x-dirty"})


# ---------------------------------------------------------------- demo selection (synthetic)
def test_demo_selection_records_shortfall_without_refill():
    rows = []
    for i in range(30):
        rows.append({"possession_id": f"g_{i:04d}", "human_label": "isolation" if i < 3 else None,
                     "m4b0_pred5": "isolation", "shap_set": "b" if i < 3 else "a",
                     "weak_rule_empty": i % 2 == 0})
    poss = pd.DataFrame(rows)
    demo, rep = bd.select_demo(poss, [])
    assert rep["cells"]["D2|isolation|dung"] == 2
    assert rep["shortfall"]["D2|isolation|sai"] == 2       # no wrong isolation: recorded, not refilled
    assert rep["shortfall"]["D3|pred=pick_and_roll"] == 2
    assert demo["possession_id"].is_unique
    # deterministic order by sha256(id + salt)
    pool = poss[poss["shap_set"] == "a"]
    assert bd.pick(pool, 3) == sorted(pool["possession_id"], key=lambda x: hashlib.sha256(
        (x + bd.DEMO_SALT).encode()).hexdigest())[:3]


# ---------------------------------------------------------------- context (tracked 3d-2 output)
def test_context_exactly_two_comparisons_pass():
    t = ctx.build_context_table(pd.read_csv(ROOT / "reports" / "3d2" / "comparisons.csv"))
    assert len(t) == 8
    passed = t[t["status"] == ctx.STATUS_PASSED]
    assert set(zip(passed["comparison"], passed["tactic"])) == {("C1", "isolation"), ("C1", "motion_offense")}
    fb = t[(t["comparison"] == "C2") & (t["tactic"] == "fast_break")].iloc[0]
    assert fb["status"] == ctx.STATUS_CI_ONLY and fb["failed"] == "sign_iii"
    assert "CI không chứa 0 nhưng không đạt quy tắc kết luận (kiểm tra dấu với nhãn weak thất bại" in fb["status_text"]
    rest = t[~t["status"].isin([ctx.STATUS_PASSED, ctx.STATUS_CI_ONLY])]
    assert len(rest) == 5 and (rest["status_text"] == "Không đủ bằng chứng").all()
    assert not any("share" in c for c in t.columns)     # differences only, no absolute shares


def test_context_cells_match_prereg_and_have_no_shot_clock():
    import yaml
    pre = yaml.safe_load((ROOT / "configs" / "3d2_prereg.yaml").read_text(encoding="utf-8"))
    assert ctx.parse_prereg_cells(pre) == ctx.COMPARISON_CELLS
    assert "shot_clock" not in ctx.DIMENSIONS
    assert ctx.comparison_for_cell("time_left", "lt2") == ("C1", "x")
    assert ctx.comparison_for_cell("quarter", "ot") == ("C2", "x")
    assert ctx.comparison_for_cell("time_left", "m2_6") is None
    assert ctx.comparison_for_cell("half", "first") is None


# ---------------------------------------------------------------- guard: no model code on the dashboard side
BANNED_MODULES = ("smartcoach.training", "smartcoach.models", "smartcoach.inference", "smartcoach.advisor",
                  "xgboost", "torch", "shap")
GUARDED = [ROOT / "app", ROOT / "src" / "smartcoach" / "dashboard", ROOT / "src" / "smartcoach" / "llm"]


def _guarded_files():
    return [f for d in GUARDED if d.exists() for f in sorted(d.rglob("*.py"))]


@pytest.mark.parametrize("path", _guarded_files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_dashboard_side_imports_no_model_code_and_never_predicts(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:   # relative import inside smartcoach.<pkg>
                pkg = path.relative_to(ROOT / "src").parent.as_posix().replace("/", ".") if "src" in path.parts else ""
                mod = f"{pkg.rsplit('.', node.level - 1)[0] if node.level > 1 else pkg}.{mod}".strip(".")
            names = [mod] + [f"{mod}.{a.name}" for a in node.names]
        for n in names:
            assert not any(n == b or n.startswith(b + ".") for b in BANNED_MODULES), f"{path.name}: import {n}"
        if isinstance(node, ast.Attribute) and node.attr in ("predict", "predict_proba"):
            pytest.fail(f"{path.name}: .{node.attr} call")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
            pytest.fail(f"{path.name}: dynamic import")
