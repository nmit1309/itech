"""reproduce.sh writes only under repro/; compare_outputs / compare_join_run2 say KHỚP / LỆCH correctly (fake files)."""

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SH = (ROOT / "scripts" / "reproduce.sh").read_text(encoding="utf-8")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _body(target):
    m = re.search(rf"^{target}\(\) \{{(.*?)^\}}", SH, re.S | re.M)
    assert m, target
    return m.group(1)


TARGETS = ["table_3d1", "table_3d2", "supp_3d2", "paper_35b", "figure_confusion", "manual_score_35b",
           "manual_analysis_35c", "manual_audit_35b0", "manual_join_run2", "manual_data", "manual_models_35b"]


@pytest.mark.parametrize("target", TARGETS)
def test_every_output_argument_is_under_the_repro_dir(target):
    body = _body(target)
    assert 'local d="$REPRO/' + target + '/$STAMP"' in body
    for flag, val in re.findall(r"(--(?:out|out-dir|oof-path|usage-json|private-out|report-out|eval-sets-out))\s+(\S+)",
                                body):
        assert val.startswith('"$d') or (target in ("manual_models_35b",) and val.startswith("runs/")), (flag, val)
    # runs/... in manual_models_35b is relative to the clone (cd "$d/clone")
    if target == "manual_models_35b":
        assert 'cd "$d/clone"' in body


def test_models_target_never_predicts_and_has_no_hand_labels():
    body = _body("manual_models_35b")
    assert "predict" not in body.replace("never predict", "")
    assert "evaluate_stage2_single" not in body and "data/annotations" not in body
    assert "excluded_ids_602.csv" in body


def test_repro_dir_is_gitignored():
    assert "repro/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_same_content_json_csv(tmp_path):
    co = _load("compare_outputs")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "x.json").write_text(json.dumps({"commit": "abc", "v": [1, {"time": 3, "k": 2}]}), encoding="utf-8")
    (b / "x.json").write_text(json.dumps({"commit": "def", "v": [1, {"time": 9, "k": 2}]}), encoding="utf-8")
    assert co.same_content(a / "x.json", b / "x.json")[0]
    (b / "x.json").write_text(json.dumps({"commit": "def", "v": [1, {"time": 9, "k": 5}]}), encoding="utf-8")
    assert not co.same_content(a / "x.json", b / "x.json")[0]
    pd.DataFrame({"p": [0.1, 0.2]}).to_csv(a / "t.csv", index=False)
    (b / "t.csv").write_text("p\r\n0.1\r\n0.2\r\n", encoding="utf-8")
    assert co.same_content(a / "t.csv", b / "t.csv") == (True, "trùng bảng (byte khác)")
    pd.DataFrame({"p": [0.1, 0.3]}).to_csv(b / "t.csv", index=False)
    assert not co.same_content(a / "t.csv", b / "t.csv")[0]
    assert co.same_content(a / "t.csv", b / "missing.csv") == (False, "thiếu file")


def test_compare_join_run2(tmp_path, monkeypatch, capsys):
    cj = _load("compare_join_run2")
    co = _load("compare_outputs")
    gate = {"g1_matched_ending": {"value": 0.84, "n": 10163, "of": 12089, "pass": False},
            "g2_games_exact": {"value": 60, "of": 60, "pass": True},
            "g3_offense_mismatch": {"value": 0.0025, "n": 25, "of": 10001, "pass": True}, "all_pass": False}
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "summary.json").write_text(json.dumps({"git": {"commit": "aaa"}, "gate": gate}), encoding="utf-8")
    (locked / "runs_joined.csv").write_text("possession_id\nX\n", encoding="utf-8")
    listing = tmp_path / "listing.txt"
    listing.write_text("".join(f"{co.sha256(locked / n)} *{n}\n" for n in ("runs_joined.csv", "summary.json")),
                       encoding="utf-8")
    monkeypatch.setattr(cj, "LISTING", listing)
    monkeypatch.setattr(cj, "LOCKED_SUMMARY", locked / "summary.json")
    got = tmp_path / "got"
    got.mkdir()
    (got / "runs_joined.csv").write_text("possession_id\nX\n", encoding="utf-8")
    (got / "summary.json").write_text(json.dumps({"git": {"commit": "bbb"}, "gate": gate}), encoding="utf-8")
    assert cj.compare(got) == 0
    assert "KẾT LUẬN: KHỚP" in capsys.readouterr().out
    bad = json.loads(json.dumps(gate))
    bad["g1_matched_ending"]["n"] = 10164
    (got / "summary.json").write_text(json.dumps({"git": {"commit": "bbb"}, "gate": bad}), encoding="utf-8")
    assert cj.compare(got) == 1
    assert "LỆCH gate g1_matched_ending" in capsys.readouterr().out
