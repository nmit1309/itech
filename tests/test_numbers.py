"""Numbers registry: token rules, locators and the check, on a fake repo (tmp_path)."""

import importlib.util
import json
from pathlib import Path

import pytest

from smartcoach import numbers as nb

ROOT = Path(__file__).resolve().parents[1]


def _check_mod():
    spec = importlib.util.spec_from_file_location("check_numbers", ROOT / "scripts" / "check_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def printed(text):
    return [t.printed for t in nb.extract_tokens(text)]


def test_tokens_vietnamese_and_signs():
    assert printed("tỉ lệ 42,8 [41,2; 44,4] và −7,68 điểm %, +4,85") == ["42,8", "41,2", "44,4", "−7,68", "+4,85"]
    assert printed("G1 = 84,07% < 90%") == ["84,07%", "90%"]
    assert printed("| 0.491 | [0.443, 0.533] |") == ["0.491", "0.443", "0.533"]
    t = nb.extract_tokens("−7,68")[0]
    assert t.value == -7.68 and t.decimals == 2 and not t.pct


def test_tokens_skip_non_numbers():
    text = ("M4 C1 3d-2 3.5b s42 E-main 2015-16 `c141c6c 123` [link](reports/3d2/x_2.csv) 03/12/2026 16:47\n"
            "## 1. Tiêu đề\n1. mục\n<!-- 99 -->\n```\n77\n```\n")
    assert printed(text) == []


def test_ranges_and_ratios_split():
    assert printed("2–6 phút, 57/217 pha, 1–150") == ["2", "6", "57", "217", "1", "150"]


def test_matches_rounding():
    assert nb.matches(0.4279, 42.8, 1, 100)
    assert not nb.matches(0.4279, 42.7, 1, 100)
    assert nb.matches(-0.0768, -7.68, 2, 100)
    assert nb.matches(-0.0665, 0.067, 3, -1)


def _fake_repo(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "reports").mkdir()
    (tmp_path / "paper").mkdir()
    (tmp_path / "reports" / "t.csv").write_text("tactic,share\npnr,0.428\niso,0.131\n", encoding="utf-8")
    (tmp_path / "reports" / "s.json").write_text(json.dumps({"a": {"n": 12089}}), encoding="utf-8")
    (tmp_path / "paper" / "p.md").write_text("Tỉ lệ 42,8% và 13,1% trên 12089 run, mục 3.\n", encoding="utf-8")
    (tmp_path / "configs" / "numbers_scope.yaml").write_text(
        "docs:\n  paper/p.md: {scope: strict, sources: [reports/t.csv, reports/s.json]}\n", encoding="utf-8")
    rows = [
        {"id": "p-1", "doc": "paper/p.md", "printed": "42,8%", "value": 42.8, "unit": "%", "scale": 100, "decimals": 1,
         "source_file": "reports/t.csv", "locator": "row=0;col=share", "commit": "", "script": "x", "match": "auto_row"},
        {"id": "p-2", "doc": "paper/p.md", "printed": "13,1%", "value": 13.1, "unit": "%", "scale": 100, "decimals": 1,
         "source_file": "reports/t.csv", "locator": "row=1;col=share", "commit": "", "script": "x", "match": "auto_row"},
        {"id": "p-3", "doc": "paper/p.md", "printed": "12089", "value": 12089, "unit": "", "scale": 1, "decimals": 0,
         "source_file": "reports/s.json", "locator": "key=a.n", "commit": "", "script": "x", "match": "manual"},
    ]
    nb.write_rows(tmp_path / "reports" / "numbers_registry.csv", rows, nb.REGISTRY_COLUMNS)
    nb.write_rows(tmp_path / "reports" / "numbers_ignore.csv",
                  [{"doc": "paper/p.md", "printed": "3", "reason": "cấu trúc"}], nb.IGNORE_COLUMNS)
    return tmp_path


def test_check_passes_on_consistent_repo(tmp_path):
    res = _check_mod().run(_fake_repo(tmp_path), check_git=False)
    assert res["ok"], res


def test_check_fails_when_source_changes(tmp_path):
    root = _fake_repo(tmp_path)
    (root / "reports" / "t.csv").write_text("tactic,share\npnr,0.430\niso,0.131\n", encoding="utf-8")
    res = _check_mod().run(root, check_git=False)
    assert not res["ok"] and len(res["value_fail"]) == 1


def test_check_fails_on_unregistered_and_stale(tmp_path):
    root = _fake_repo(tmp_path)
    (root / "paper" / "p.md").write_text("Tỉ lệ 42,8% và 13,2% trên 12089 run, mục 3.\n", encoding="utf-8")
    res = _check_mod().run(root, check_git=False)
    assert not res["ok"]
    assert any("13,2%" in u for u in res["unregistered"]) and any("13,1%" in s for s in res["stale"])


def test_resolve_locators(tmp_path):
    root = _fake_repo(tmp_path)
    assert nb.resolve(root / "reports" / "t.csv", "rowcount") == 2
    assert nb.resolve(root / "reports" / "s.json", "key=a.n") == 12089
    assert nb.resolve(root / "paper" / "p.md", "md_token=13,1%") == 13.1
    with pytest.raises(KeyError):
        nb.resolve(root / "reports" / "s.json", "key=a.missing")


def test_real_registry_check_passes():
    """The committed registry passes on this checkout (values and documents; git history not required)."""
    res = _check_mod().run(ROOT, check_git=False)
    assert res["ok"], {k: res[k][:5] for k in ("value_fail", "unregistered", "stale")}


def test_check_numbers_last_line_is_exit_code(monkeypatch, capsys):
    """D38: the exit status is printed as the last line, so a pipe through tail cannot hide it."""
    mod = _check_mod()
    for ok, code in ((True, 0), (False, 1)):
        res = {"ok": ok, "registry_rows": 0, "ignore_rows": 0, "strict_docs": [], "strict_tokens": 0,
               "strict_distinct": 0, "value_fail": [], "git_fail": [], "unregistered": [], "stale": [],
               "orphan_docs": [], "forbidden_source": [], "git_checked": True, "inventory": {}}
        monkeypatch.setattr(mod, "run", lambda root, check_git=True, r=res: r)
        monkeypatch.setattr("sys.argv", ["check_numbers.py"])
        assert mod.main() == code
        assert capsys.readouterr().out.strip().splitlines()[-1] == f"exit code: {code}"


def test_shell_scripts_fail_fast():
    """D38: every tracked .sh sets -euo pipefail before its first command."""
    scripts = sorted((ROOT / "scripts").rglob("*.sh"))
    assert scripts
    for f in scripts:
        lines = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines()]
        code = [ln for ln in lines if ln and not ln.startswith("#")]
        assert code and code[0] == "set -euo pipefail", f.name


# ---------------------------------------------------------------- D40: float-like keys and context of auto matches
def _builder_mod():
    spec = importlib.util.spec_from_file_location("build_numbers_registry", ROOT / "scripts" / "build_numbers_registry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_float_like_keys_round_trip(tmp_path):
    """D40: a pandas quantile dict {"0.0": ..} gave key=q.0.0, which resolve split into q / 0 / 0 (value_fail)."""
    src = tmp_path / "s.json"
    src.write_text(json.dumps({"q": {"0.0": -1.43, "0.5": 0.0754, "1.0": -0.37}, "a": {"n": 5}, "l": [7, 8]}),
                   encoding="utf-8")
    locs = dict(nb.source_values(src))
    assert locs["key=q.[0.0]"] == -1.43 and locs["key=q.[1.0]"] == -0.37
    assert locs["key=a.n"] == 5 and locs["key=l.1"] == 8          # plain keys and list indices unchanged
    for loc, v in locs.items():
        assert nb.resolve(src, loc) == v
    assert nb.split_key("q.[0.5]") == ["q", "0.5"] and nb.split_key("a.n") == ["a", "n"]
    assert nb.row_key("key=q.[0.5]") == "key=q" and nb.row_key("key=a.n") == "key=a" and nb.row_key("key=a") == "key="
    row = {"source_file": "s.json", "locator": "key=q.[0.5]", "value": "7.54", "decimals": "2", "scale": "100"}
    assert nb.check_row(tmp_path, row) is None
    with pytest.raises(KeyError):
        nb.resolve(src, "key=q.[0.25]")


def _line(text):
    toks = nb.extract_tokens(text)
    return toks


def test_auto_match_skips_record_tables(tmp_path):
    """D40: per-run tables gave coincidental matches (an event number 123, a chance id, a clock diff of one run)."""
    b = _builder_mod()
    (tmp_path / "runs.csv").write_text("possession_id,chance,end_clock_diff\nx_1,123,-7.29\nx_2,40,0.5\n", encoding="utf-8")
    (tmp_path / "s.json").write_text(json.dumps({"n_resolved": 123}), encoding="utf-8")
    assert nb.is_record_table(tmp_path / "runs.csv") and not nb.is_record_table(tmp_path / "s.json")
    idx = b.build_index(["runs.csv"], {}, root=tmp_path)
    assert idx == {}
    out, left = b.match_line(_line("giải được 123 run, lệch −7,29"), idx, False)
    assert out == {} and [t.printed for t in left] == ["123", "−7,29"]
    idx = b.build_index(["runs.csv", "s.json"], {}, root=tmp_path)
    out, _ = b.match_line(_line("giải được 123 run"), idx, False)
    assert out["123"][:2] == ("s.json", "key=n_resolved")


def test_auto_single_refuses_same_value_with_different_labels(tmp_path):
    """D40: 84,07% was taken from an unrelated column (undefined_pct) that happened to print the same value."""
    b = _builder_mod()
    (tmp_path / "a.csv").write_text("group,undefined_pct\nkept,84.07\n", encoding="utf-8")
    (tmp_path / "s.json").write_text(json.dumps({"gate": {"g1": {"value": 0.840707}}}), encoding="utf-8")
    idx = b.build_index(["a.csv", "s.json"], {}, root=tmp_path)
    out, left = b.match_line(_line("Lần 2: G1 84,07%."), idx, False)
    assert out == {} and "84,07%" in [t.printed for t in left]
    # the same label in two files (two runs of one script) is the same quantity: matched, first source wins
    (tmp_path / "t.json").write_text(json.dumps({"gate": {"g1": {"value": 0.840707}}}), encoding="utf-8")
    idx = b.build_index(["s.json", "t.json"], {}, root=tmp_path)
    out, _ = b.match_line(_line("Lần 2: G1 84,07%."), idx, False)
    assert out["84,07%"][:3] == ("s.json", "key=gate.g1.value", 100.0) and out["84,07%"][3] == "auto_single"


def test_row_anchor_refuses_a_cell_that_matches_only_by_rounding(tmp_path):
    """D40: "-0,07" (a period median, -0.0699) was anchored to the Spearman row (-0.066) next to "0,714"."""
    b = _builder_mod()
    (tmp_path / "s.json").write_text(json.dumps({"sp": {"ambiguous": -0.066, "unmatched": 0.714},
                                                 "per_period": {"max": -0.0699}}), encoding="utf-8")
    idx = b.build_index(["s.json"], {}, root=tmp_path)
    out, left = b.match_line(_line("từ −1,815 đến −0,07 s (Spearman 0,714)"), idx, False)
    # −0,07 may not ride on the Spearman row; two labels print it, so it waits for a manual row
    assert "−0,07" not in out and "−0,07" in [t.printed for t in left]
    assert out["0,714"][:2] == ("s.json", "key=sp.unmatched")
    # with no closer cell, the rounded match is still allowed (ordinary rounding is not refused)
    (tmp_path / "u.json").write_text(json.dumps({"sp": {"ambiguous": -0.066, "unmatched": 0.714}}), encoding="utf-8")
    idx = b.build_index(["u.json"], {}, root=tmp_path)
    out, _ = b.match_line(_line("Spearman 0,714 và −0,07"), idx, False)
    assert out["−0,07"][:2] == ("u.json", "key=sp.ambiguous") and out["−0,07"][3] == "auto_row"
