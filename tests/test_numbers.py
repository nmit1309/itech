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
               "orphan_docs": [], "git_checked": True, "inventory": {}}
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
