"""D54: page wording changed in the display layer only.

- "hậu vệ" -> "người phòng thủ" in feature names shown on the pages (SHAP labels, feature tables); the dictionary
  (configs/feature_dictionary_vi.yaml) keeps "hậu vệ" because its vi_name goes into the facts and the cache key.
- Home: "nhờ" removed, "Test ... xếp hạng model sai" -> "Thứ hạng trên nhãn weak không khớp với nhãn người", with an
  LSTM example whose ranks are read by code from reports/3.5c/run1/1c_points.csv.
- The overview facts read a frozen copy of the old wording, so the 43 cache keys and the overview facts do not change.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from smartcoach.dashboard import bundle as bd
from smartcoach.dashboard import text as t
from smartcoach.dashboard.data import sha256_of
from smartcoach.llm.validator import forbidden_hits

ROOT = Path(__file__).resolve().parents[1]
DICT = ROOT / "configs/feature_dictionary_vi.yaml"
POINTS = ROOT / "reports/3.5c/run1/1c_points.csv"
# sha256 of the overview wording as it was when the cache was generated (text.py at cb9fc09: HOME_MESSAGES and
# the titles/bodies of CARD_R3..CARD_R6), serialised as in _frozen_json below
FROZEN_SHA256 = "34c3a1d209e0b38000e053c8b40ba77cca16a0e6fc8ff9bdf2e540874e3f36ad"

BUNDLE = bd.BUNDLE_DIR
REAL_CACHE = (BUNDLE / "manifest.json").exists() and (ROOT / "outputs/llm/cache").is_dir()


def _frozen_json() -> str:
    return json.dumps([[list(m) for m in t.HOME_MESSAGES_FACTS_V1], [list(c) for c in t.CARDS_FACTS_V1]],
                      ensure_ascii=False)


# ---------------------------------------------------------------- wording (no bundle needed)
def test_overview_facts_read_the_frozen_wording():
    assert hashlib.sha256(_frozen_json().encode("utf-8")).hexdigest() == FROZEN_SHA256
    src = (ROOT / "src/smartcoach/llm/facts.py").read_text(encoding="utf-8")
    assert "text.HOME_MESSAGES_FACTS_V1" in src and "text.CARDS_FACTS_V1" in src
    assert "text.HOME_MESSAGES]" not in src and "text.CARD_R6" not in src


def test_new_page_wording():
    titles = [m[0] for m in t.HOME_MESSAGES] + [t.CARD_R6[0], t.MODEL_RANK]
    for s in titles + [m[1] for m in t.HOME_MESSAGES]:
        assert not re.search(r"\bnhờ\b", s) and "xếp hạng model sai" not in s, s
    assert t.HOME_MESSAGES[1][0] == t.CARD_R6[0] == t.MODEL_RANK == "Thứ hạng trên nhãn weak không khớp với nhãn người"
    new = (titles + [m[1] for m in t.HOME_MESSAGES] + [t.HOME_RANK_EXAMPLE, t.LLM_DEFENDER_NOTE_AI,
                                                         t.LLM_DEFENDER_NOTE, t.OVERVIEW_FACTS_NOTE, t.OVERVIEW_AI_NOTE]
           + list(t.FEATURE_DISPLAY_NAME.values()))
    from tests.test_dashboard_pages import ui_forbidden_hits
    for s in new:
        assert not forbidden_hits(s) and not ui_forbidden_hits(s), s
    from smartcoach import numbers as nb
    assert not nb.extract_tokens(t.OVERVIEW_AI_NOTE)                     # no typed number
    assert t.OVERVIEW_AI_PHRASE in t.OVERVIEW_AI_NOTE
    assert t.LLM_DEFENDER_NOTE_AI == "Trong câu AI, 'hậu vệ' nghĩa là người phòng thủ"
    assert t.OVERVIEW_FACTS_NOTE == ("Đây là dữ liệu đã gửi cho AI khi sinh cache. Câu chữ trên trang đã được sửa "
                                     "sau đó (D54), nên có thể khác.")


def test_display_names_only_in_the_display_layer():
    d = yaml.safe_load(DICT.read_text(encoding="utf-8"))
    feats = d.get("features", d)
    for f, name in t.FEATURE_DISPLAY_NAME.items():
        assert f in feats and "hậu vệ" in feats[f]["vi_name"], f          # the dictionary is unchanged
        assert "hậu vệ" not in name and "người phòng thủ" in name, f
        assert t.feature_name(f, feats[f]["vi_name"]) == name
    other = next(f for f in feats if f not in t.FEATURE_DISPLAY_NAME)
    assert t.feature_name(other, feats[other]["vi_name"]) == feats[other]["vi_name"]
    # facts keep vi_name: the display helper is not used by the LLM layer
    for p in (ROOT / "src/smartcoach/llm").glob("*.py"):
        assert "feature_name(" not in p.read_text(encoding="utf-8"), p.name


class _Stub:
    def __init__(self, sha):
        self.manifest = {"model_page_artifacts_sha256": {"reports/3.5c/run1/1c_points.csv": sha}}


def _expected_example() -> str:
    """Independent of view.lstm_rank_example: csv module, M6 rows by rank on test weak."""
    rows = list(csv.DictReader(POINTS.open(encoding="utf-8")))
    m6 = sorted((r for r in rows if r["model"].startswith("M6_")),
                key=lambda r: (int(r["rank_weak"]), int(r["rank_emain"])))
    assert len(m6) == 3

    def lst(xs):
        return ", ".join(xs[:-1]) + " và " + xs[-1]
    return (f"Ba lượt chạy LSTM (M6) xếp hạng {lst([r['rank_weak'] for r in m6])} trên test weak, nhưng "
            f"{lst([r['rank_emain'] for r in m6])} trên nhãn người (trong {len(rows)} lượt model × seed).")


def test_lstm_example_matches_the_file():
    from smartcoach.dashboard.view import lstm_rank_example
    got = lstm_rank_example(_Stub(sha256_of(POINTS)))
    assert got == _expected_example()
    assert got == ("Ba lượt chạy LSTM (M6) xếp hạng 3, 4 và 6 trên test weak, nhưng 9, 11 và 12 trên nhãn người "
                   "(trong 21 lượt model × seed).")                    # as approved on 09/12/2026
    assert lstm_rank_example(_Stub("0" * 64)) == ""                     # changed file: no example, no crash
    body = t.HOME_MESSAGES[1][1]
    filled = t.fill(body, lambda k: "x", {"lstm_rank_example": ""})
    assert "  " not in filled and "x. Vì vậy" in filled


# ---------------------------------------------------------------- real bundle and frozen cache (local only)
def _items(b):
    items = [("possession", p) for p in b.possessions.loc[b.possessions["in_demo"], "possession_id"]]
    return items + [("context_cell", "C1"), ("context_cell", "C2"), ("overview", "overview")]


@pytest.mark.skipif(not REAL_CACHE, reason="bundle and LLM cache are local only")
def test_43_cache_keys_and_overview_facts_unchanged():
    from smartcoach.dashboard.view import _load
    from smartcoach.llm import cache, client
    from smartcoach.llm.config import load_config
    from smartcoach.llm.facts import build_facts, facts_json

    _load.cache_clear()
    b = _load(str(BUNDLE))
    cfg = load_config()
    items = _items(b)
    assert len(items) == 43
    hit = 0
    for kind, key in items:
        f = build_facts(b, kind, key)
        e = cache.read(cfg.cache_dir, client.key_for(f, cfg))
        assert e is not None, (kind, key)
        assert e["facts"] == facts_json(f), (kind, key)                # byte for byte
        hit += 1
    assert hit == 43 and len(list(Path(cfg.cache_dir).glob("*.json"))) == 43
    _load.cache_clear()


@pytest.mark.skipif(not REAL_CACHE, reason="bundle is local only")
def test_feature_dictionary_sha_unchanged():
    man = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    assert sha256_of(DICT) == man["inputs_sha256"]["configs/feature_dictionary_vi.yaml"]


@pytest.fixture
def no_ollama(monkeypatch):
    """The sidebar asks whether Ollama runs; answer "no" without a socket (tests/conftest.py)."""
    from smartcoach.llm import local
    monkeypatch.setattr(local, "status", lambda c, **k: local.Status(False))


def _page_text(at) -> str:
    from smartcoach.dashboard.ui.components import visible_text
    parts = [str(x.value) for x in list(at.markdown) + list(at.caption)]
    return " ".join(parts + [visible_text(e.proto.body) for e in at.get("html")])


@pytest.mark.skipif(not REAL_CACHE, reason="bundle and LLM cache are local only")
def test_home_shows_new_wording_example_and_overview_note(monkeypatch, no_ollama):
    from streamlit.testing.v1 import AppTest

    from smartcoach.dashboard.view import _load
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(BUNDLE))
    _load.cache_clear()
    at = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    assert not at.exception
    html = " ".join(_page_text(at).split())
    assert "Thứ hạng trên nhãn weak không khớp với nhãn người" in html
    assert _expected_example() in html
    assert "xếp hạng model sai" not in html.replace("Test weak xếp hạng model sai", "")   # only inside facts
    md = [str(m.value) for m in at.markdown]
    ai = [m for m in md if t.OVERVIEW_AI_PHRASE in m]
    assert len(ai) == 1                                                  # the frozen AI sentence, unchanged
    assert [str(c.value) for c in at.caption].count(t.OVERVIEW_AI_NOTE) == 1
    exp = [e for e in at.expander if e.label == t.LLM_FACTS_EXPANDER]
    assert len(exp) == 1 and any(str(c.value) == t.OVERVIEW_FACTS_NOTE for c in exp[0].caption)
    _load.cache_clear()


@pytest.mark.skipif(not REAL_CACHE, reason="bundle and LLM cache are local only")
def test_possession_note_under_text_with_old_term(monkeypatch, no_ollama):
    from streamlit.testing.v1 import AppTest

    from smartcoach.dashboard.view import _load
    from smartcoach.llm import client
    from smartcoach.llm.config import load_config
    from smartcoach.llm.facts import build_facts
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(BUNDLE))
    _load.cache_clear()
    b = _load(str(BUNDLE))
    cfg = load_config()
    P = b.possessions[b.possessions["in_demo"]]
    pick = None
    for pid, game in zip(P["possession_id"], P["game_id"]):
        out = client.explain(build_facts(b, "possession", pid), cfg)
        if "hậu vệ" in out["text"].lower():
            pick = (pid, game, out["source"] == client.SOURCE_LLM)
            break
    assert pick is not None
    pid, game, ai = pick
    at = AppTest.from_file(str(ROOT / "app/pages/1_Possession.py"), default_timeout=120).run()
    at.sidebar.radio(key="scope").set_value("Demo")
    at.sidebar.selectbox(key="game").set_value(game)
    at.run()
    for k in ("cls", "agree"):
        try:
            at.sidebar.selectbox(key=k).set_value("(tất cả)")
        except KeyError:
            pass
    at.run()
    at.sidebar.selectbox(key="possession").set_value(pid)
    at.run()
    assert not at.exception
    caps = [str(c.value) for c in at.caption]
    assert (t.LLM_DEFENDER_NOTE_AI if ai else t.LLM_DEFENDER_NOTE) in caps
    _load.cache_clear()


@pytest.mark.skipif(not REAL_CACHE, reason="bundle is local only")
def test_model_page_rank_title(monkeypatch, no_ollama):
    from streamlit.testing.v1 import AppTest

    from smartcoach.dashboard.view import _load
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(BUNDLE))
    _load.cache_clear()
    at = AppTest.from_file(str(ROOT / "app/pages/3_Mo_hinh.py"), default_timeout=120).run()
    assert not at.exception
    heads = [str(h.value) for h in at.subheader]
    assert t.MODEL_RANK in heads and not any("xếp hạng model sai" in h for h in heads)
    _load.cache_clear()
