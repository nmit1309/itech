"""Gói chấm câu giải thích (4B, mục 5): mẫu, item_id, thứ tự, facts dễ đọc, khóa, không ghi đè."""

from __future__ import annotations

import codecs
import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest

from smartcoach.llm import eval_pack as ep
from tests.test_llm import REAL, poss

ROOT = Path(__file__).resolve().parents[1]


def test_prereg_sample_rule_and_constants():
    pr = ep.load_prereg(ROOT)
    hr = pr["human_rating"]
    assert len(hr["sample"]) == hr["n"] == 30 and len(set(hr["sample"])) == 30
    assert not set(hr["sample"]) & set(pr["items"]["tuning_items"])
    # the recorded sample is sorted by the prereg hash rule
    keys = [hashlib.sha256((p + "llm-eval-v1").encode()).hexdigest() for p in hr["sample"]]
    assert keys == sorted(keys)
    assert list(hr["packs"]["columns"]) == ["item_id", "facts", "explanation", *ep.SCORE_COLUMNS]
    assert hr["packs"]["shuffle_seed"] == {"A": 20261208, "B": 20261209}


def test_sample_ids_drops_tuning_and_sorts_by_hash():
    ids = [f"g_{i:04d}" for i in range(12)]
    got = ep.sample_ids(ids, tuning=ids[:2], n=5)
    assert len(got) == 5 and not set(got) & set(ids[:2])
    assert got == sorted(ids[2:], key=lambda p: hashlib.sha256((p + "llm-eval-v1").encode()).hexdigest())[:5]
    assert ep.sample_ids(list(reversed(ids)), ids[:2], 5) == got   # input order does not matter


def test_item_id_is_8_hex_of_salted_hash():
    pid = "0021500494_0065"
    assert ep.item_id(pid) == hashlib.sha256((pid + "llm-eval-v1-item").encode()).hexdigest()[:8]


def test_orders_follow_numpy_permutation():
    o = ep.orders(30, {"A": 20261208, "B": 20261209})
    assert o["A"] == list(np.random.default_rng(20261208).permutation(30))
    assert sorted(o["B"]) == list(range(30)) and o["A"] != o["B"]


def test_readable_facts_has_listed_fields_and_no_ids():
    f = poss()
    s = ep.readable_facts(f)
    assert f.possession_id not in s and "human" not in s and "possession_id" not in s
    assert f"Lớp được model phân loại: {f.pred_class}" in s
    for ft in f.top_features:
        assert ft.name in s and ft.value in s and ft.shap in s and f"mức {ft.level}" in s
    assert "Cảnh báo lớp:" in s and "Luật gán nhãn tự động:" in s
    probs = s.splitlines()[1]
    assert all(f"{k} {v}" in probs for k, v in f.prob.items())


def _items(n=4):
    return [{"item_id": f"{i:08x}", "possession_id": f"p{i}", "facts": f"facts {i}\nline", "explanation": f"câu {i}",
             "source": "LLM" if i else "mẫu", "demo_group": "D2", "pred_class": "isolation"} for i in range(n)]


def _prereg(tmp):
    return {"human_rating": {"packs": {
        "files": ["out/rating_A.csv", "out/rating_B.csv"], "key": "out/private/key.csv (gitignore)",
        "columns": ["item_id", "facts", "explanation", *ep.SCORE_COLUMNS],
        "shuffle_seed": {"A": 1, "B": 2}}}}


def _read(p):
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_write_packs_blinds_shuffles_and_refuses_overwrite(tmp_path):
    items, pr = _items(), _prereg(tmp_path)
    paths = ep.write_packs(items, pr, tmp_path)
    A, B, K = _read(paths["A"]), _read(paths["B"]), _read(paths["key"])
    assert [r["item_id"] for r in A] == [items[i]["item_id"] for i in np.random.default_rng(1).permutation(4)]
    assert sorted(map(lambda r: tuple(r.values()), A)) == sorted(map(lambda r: tuple(r.values()), B))
    assert all(r["score_dung_facts"] == r["ghi_chu"] == "" for r in A)
    assert all(paths[k].read_bytes()[:3] == codecs.BOM_UTF8 for k in ("A", "B", "key"))   # utf-8-sig
    txt = paths["A"].read_text(encoding="utf-8-sig")
    assert "p1" not in txt and "mẫu" not in txt and "D2" not in txt   # hidden fields only in the key
    assert [k["possession_id"] for k in K] == ["p0", "p1", "p2", "p3"]
    assert all(A[int(k["order_A"]) - 1]["item_id"] == k["item_id"] for k in K)
    with pytest.raises(ep.PackError):
        ep.write_packs(items, pr, tmp_path)
    ep.write_packs(items, pr, tmp_path, overwrite=True)


def test_write_packs_rejects_other_columns(tmp_path):
    pr = _prereg(tmp_path)
    pr["human_rating"]["packs"]["columns"] = ["item_id", "facts"]
    with pytest.raises(ep.PackError):
        ep.write_packs(_items(), pr, tmp_path)


def test_check_entry_needs_cache_and_frozen_identity():
    frozen = {"prompt_sha256": "a", "provider": "ollama", "model": "m", "model_digest": "d"}
    ok = {"shown_source": "cache", **frozen}
    ep._check_entry("p", ok, frozen)
    for bad in ({**ok, "shown_source": "mẫu"}, {**ok, "prompt_sha256": "b"}, {**ok, "model_digest": "x"}):
        with pytest.raises(ep.PackError):
            ep._check_entry("p", bad, frozen)


@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
def test_real_bundle_reproduces_prereg_sample():
    from smartcoach.dashboard.view import load_bundle
    pr = ep.load_prereg(ROOT)
    P = load_bundle().possessions
    ids = list(P.loc[P["in_demo"], "possession_id"])
    assert ep.sample_ids(ids, pr["items"]["tuning_items"], 30) == pr["human_rating"]["sample"]
