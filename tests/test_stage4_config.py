"""Giai đoạn 4B-1: gitignore cho bundle / secrets, từ điển đặc trưng tiếng Việt, ánh xạ số hiển thị -> sổ số liệu."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from smartcoach import numbers as nb

ROOT = Path(__file__).resolve().parents[1]
DASH_DOC = "configs/dashboard_numbers.yaml"


def _load(rel: str):
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- gitignore
@pytest.mark.parametrize("rel", ["outputs/dashboard_bundle/", "outputs/dashboard_bundle/manifest.json",
                                 "outputs/dashboard_bundle/llm_cache/x.json", ".streamlit/secrets.toml"])
def test_stage4_private_paths_are_ignored(rel):
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", rel], cwd=ROOT)
    assert r.returncode == 0, f"{rel} must be gitignored (human labels / API key)"


def test_bundle_dir_ignored_before_it_exists():
    # prepare_output_dir checks the directory BEFORE creating it; a 'dir/' pattern would not match then
    from smartcoach.training.weak_baselines import is_git_ignored
    assert is_git_ignored(ROOT / "outputs" / "dashboard_bundle")


def test_streamlit_config_other_than_secrets_not_ignored():
    # only the secrets file is private; a shared .streamlit/config.toml may be committed
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", ".streamlit/config.toml"], cwd=ROOT)
    assert r.returncode == 1


# ---------------------------------------------------------------- feature dictionary
FIELDS = {"vi_name", "unit", "description", "group", "decimals"}


def test_feature_dictionary_has_21_features_in_model_order():
    d = _load("configs/feature_dictionary_vi.yaml")["features"]
    order = _load("configs/features.yaml")["possession_features"]
    assert len(d) == 21
    assert list(d) == order


def test_feature_dictionary_fields_and_groups():
    d = _load("configs/feature_dictionary_vi.yaml")["features"]
    circ = set(_load("configs/weak_baseline.yaml")["circular14"])
    assert len(circ) == 14
    for name, e in d.items():
        assert set(e) == FIELDS, name
        assert e["vi_name"].strip() and e["unit"].strip() and e["description"].strip(), name
        assert isinstance(e["decimals"], int) and 0 <= e["decimals"] <= 3, name
        assert e["group"] == ("circular14" if name in circ else "noncircular7"), name
    assert sum(e["group"] == "noncircular7" for e in d.values()) == 7


def test_feature_dictionary_matches_shap_columns():
    p = ROOT / "outputs" / "shap" / "run2" / "shap_a_s42.parquet"
    if not p.exists():
        pytest.skip("SHAP parquet not on this machine (gitignored)")
    pd = pytest.importorskip("pandas")
    cols = [c for c in pd.read_parquet(p).columns if c not in ("pipe_id", "set", "seed", "class", "expected_value")]
    assert cols == list(_load("configs/feature_dictionary_vi.yaml")["features"])


# ---------------------------------------------------------------- dashboard numbers -> registry
def _dash():
    return _load(DASH_DOC)["numbers"]


def _registry():
    return {r["id"]: r for r in nb.read_registry(ROOT / "reports" / "numbers_registry.csv")}


def test_dashboard_numbers_in_strict_scope():
    scope = _load("configs/numbers_scope.yaml")["docs"]
    assert scope[DASH_DOC]["scope"] == "strict"


def test_every_dashboard_number_has_its_registry_row():
    reg = _registry()
    entries = _dash()
    assert entries, "empty mapping"
    for key, e in entries.items():
        rid = e["registry_id"]
        assert rid in reg, f"{key}: registry id {rid} not found"
        row = reg[rid]
        assert row["doc"] == DASH_DOC and row["printed"] == e["printed"], key
        assert "review_v2" not in row["source_file"], f"{key}: review_v2 source is not allowed"
        assert nb.check_row(ROOT, row) is None, key


def test_dashboard_number_sources_by_phase():
    reg = _registry()
    allowed = {"r3": ("reports/3.5b/metrics/", "reports/3.5c/"),
               "r4": ("reports/3.5b/metrics/", "reports/3.5c/"),
               "r5": ("reports/3.5b/metrics/", "reports/3.5c/", "reports/derived_numbers.json", "reports/shap/"),
               "r6": ("reports/3.5b/metrics/", "reports/3.5c/"),
               "c1": ("reports/3d2/",),
               "pnr": ("reports/derived_numbers.json",)}
    for key, e in _dash().items():
        prefix = allowed[key.split("_")[0]]
        assert reg[e["registry_id"]]["source_file"].startswith(prefix), key
    # SHAP shares only from SHAP outputs; the derived R5 gap only from the 3.5c points table
    for key in ("r5_shap_circular14_share", "r5_shap_equal_split_share"):
        assert reg[_dash()[key]["registry_id"]]["source_file"].startswith("reports/shap/")
    derived = _load("reports/derived_numbers.json")
    assert derived["weak_test_gap_m4_minus_m5_mean3"]["inputs"] == ["reports/3.5c/run1/1c_points.csv"]


def test_dashboard_numbers_printed_tokens_are_exactly_the_mapped_values():
    text = (ROOT / DASH_DOC).read_text(encoding="utf-8")
    printed = [t.printed for t in nb.extract_tokens(text)]
    assert sorted(printed) == sorted(e["printed"] for e in _dash().values())
    assert len(set(printed)) == len(printed), "one printed value per key (registry is keyed by doc + printed)"
