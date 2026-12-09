"""D53: chế độ AI trực tiếp (SMARTCOACH_LLM_LIVE=1). Ollama luôn được mock (FakeHTTP / FakeLLM / local.status giả);
tests/conftest.py từ chối mọi kết nối tới cổng 11434, nên không test nào mở socket tới Ollama."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from smartcoach.dashboard import bundle as bd
from smartcoach.dashboard import text
from smartcoach.llm import cache, client, live, local
from smartcoach.llm import config as llm_config
from smartcoach.llm.compose import compose
from smartcoach.llm.config import load_config
from smartcoach.llm.prompt import PROMPT_SHA256
from smartcoach.llm.templates import template_part
from test_llm import DIGEST, GOOD, FakeHTTP, FakeLLM, ctxf, poss

ROOT = Path(__file__).resolve().parents[1]
REAL = all(bd.BundlePaths().p(r).exists() for r in (bd.BundlePaths.pkl, bd.BundlePaths.oof, bd.BundlePaths.joined))
FROZEN_PROMPT = "eb126907d0668e976173c75cc4ec5c800cfa486579a97a08666623dc869c3e65"


def ocfg(tmp_path, **kw):
    """The Ollama config of the dashboard, pointed at a temporary 'frozen' cache; cache_only stays as in llm.yaml."""
    base = dict(provider="ollama", model="m:7b", model_digest=DIGEST[:12],
                cache_dir=str(tmp_path / "frozen"), ledger=str(tmp_path / "ledger.jsonl"))
    return load_config(**{**base, **kw})


def tree_sha(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(d).rglob("*")) if p.is_file()}


class BlockingLLM:
    """Answers only after release() (or never): stands in for a model slower than the page's time limit."""
    def __init__(self):
        self.gate, self.calls = threading.Event(), 0

    def generate(self, system, user):
        self.calls += 1
        self.gate.wait(10)
        return client.Reply(text=GOOD, input_tokens=1, output_tokens=1, stop_reason="stop", model="m:7b")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(live.ENV, raising=False)
    local.clear()
    yield
    local.clear()


# ---------------------------------------------------------------- flag, availability, config
def test_flag_is_off_by_default_and_on_only_for_1():
    assert not live.enabled({})
    assert live.enabled({live.ENV: "1"}) and live.enabled({live.ENV: " 1 "})
    for v in ("0", "", "true", "yes", "2"):
        assert not live.enabled({live.ENV: v}), v
    assert load_config().cache_only is True                          # llm.yaml keeps the cache-only default


def test_live_config_keeps_the_frozen_prompt_model_digest_temperature_and_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_config, "ROOT", tmp_path)
    c = load_config()
    lc = live.live_config(c)
    assert c.prompt_sha256 == PROMPT_SHA256 == FROZEN_PROMPT
    assert (lc.provider, lc.model, lc.model_digest) == ("ollama", "qwen3:8b", c.model_digest)
    assert lc.temperature == 0 and lc.seed == 42 and lc.model_id == c.model_id
    assert lc.cache_dir == tmp_path / "outputs/llm_live" and lc.ledger == tmp_path / "outputs/llm_live/ledger.jsonl"
    assert not lc.cache_only and lc.timeout_s == live.TIMEOUT_S == 120 and lc.max_retries_per_item == 0
    same = {k for k in c.__dataclass_fields__
            if k not in ("cache_dir", "ledger", "cache_only", "timeout_s", "max_retries_per_item")}
    assert all(getattr(c, k) == getattr(lc, k) for k in same)


def test_availability_needs_ollama_frozen_prompt_and_matching_digest(tmp_path, monkeypatch):
    c = ocfg(tmp_path)
    real = local.status
    monkeypatch.setattr(local, "status", lambda cfg, **k: real(cfg, urlopen=FakeHTTP()))
    assert live.availability(c) == live.Availability(True)
    local.clear()
    monkeypatch.setattr(local, "status", lambda cfg, **k: real(cfg, urlopen=FakeHTTP(digest="ff" + DIGEST[2:])))
    a = live.availability(c)
    assert not a.ok and "digest" in a.reason                         # digest drifted: no button, reason shown
    local.clear()

    def down(req, timeout=None):
        import urllib.error
        raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
    monkeypatch.setattr(local, "status", lambda cfg, **k: real(cfg, urlopen=down))
    assert live.availability(c) == live.Availability(False, local.REASON_DOWN)
    assert live.availability(ocfg(tmp_path, prompt_sha256="0" * 64)).reason == live.REASON_PROMPT
    assert live.availability(load_config(provider="gemini")).reason == live.REASON_PROVIDER


# ---------------------------------------------------------------- generate: writes, timeout, errors
def test_live_generation_writes_only_the_live_dir_and_frozen_cache_sha_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_config, "ROOT", tmp_path)
    c = ocfg(tmp_path)
    import dataclasses
    frozen = client.explain(poss(), dataclasses.replace(c, cache_only=False), make_llm=lambda: FakeLLM([GOOD]))
    before, ledger_before = tree_sha(tmp_path / "frozen"), (tmp_path / "ledger.jsonl").read_bytes()
    other = GOOD.replace("7:41", "7:42")
    assert other != GOOD
    res = live.generate(poss(), c, make_llm=lambda: FakeLLM([other]))
    assert res.status == "ok" and res.out["live"] and res.out["source"] == "LLM" and res.out["part"] == other
    assert res.out["key"] == frozen["key"]                           # same facts, prompt and model
    assert tree_sha(tmp_path / "frozen") == before                   # frozen cache: same files, same sha256
    assert (tmp_path / "ledger.jsonl").read_bytes() == ledger_before  # shared ledger untouched
    rec = json.loads((tmp_path / "outputs/llm_live" / f"{frozen['key']}.json").read_text(encoding="utf-8"))
    assert rec["live"] and rec["for_evaluation"] is False and rec["generated_at"] and rec["wall_s"] >= 0
    assert rec["facts"] and rec["validator"]["ok"] and rec["attempts"] and rec["duration_s"] is not None
    assert rec["prompt_sha256"] == PROMPT_SHA256 and rec["model_digest"] == DIGEST[:12]
    assert len(cache.rows(tmp_path / "outputs/llm_live/ledger.jsonl")) == 1
    # a second click calls the model again (no reading of the live dir or the frozen cache)
    again = live.generate(poss(), c, make_llm=lambda: FakeLLM([GOOD]))
    assert again.status == "ok" and again.out["part"] == GOOD and tree_sha(tmp_path / "frozen") == before


def test_live_generation_goes_through_the_validator_and_falls_back_after_two_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_config, "ROOT", tmp_path)
    res = live.generate(poss(), ocfg(tmp_path), make_llm=lambda: FakeLLM(["xác suất 0,99", "đề xuất"]))
    assert res.status == "ok" and res.out["source"] == "mẫu" and len(res.out["attempts"]) == 2
    assert res.out["text"] == compose(poss(), template_part(poss()))


def test_live_generation_times_out_without_hanging(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_config, "ROOT", tmp_path)
    slow, ticks = BlockingLLM(), []
    t0 = time.perf_counter()
    res = live.generate(poss(), ocfg(tmp_path), make_llm=lambda: slow, timeout_s=0.3, poll_s=0.05, on_tick=ticks.append)
    try:
        assert res.status == "timeout" and res.out is None and time.perf_counter() - t0 < 3
        assert ticks and all(0 <= x < 0.3 for x in ticks)            # the progress bar was fed while waiting
    finally:
        slow.gate.set()


def test_live_generation_error_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_config, "ROOT", tmp_path)

    def mismatch():
        raise client.ModelDigestMismatch("digest drifted")
    res = live.generate(poss(), ocfg(tmp_path), make_llm=mismatch)
    assert res.status == "error" and res.error == "ModelDigestMismatch"


def test_context_cells_never_call_the_ai_even_in_live_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_config, "ROOT", tmp_path)
    res = live.generate(ctxf(), ocfg(tmp_path), make_llm=lambda: pytest.fail("AI called for a context cell"))
    assert res.status == "ok" and res.out["fixed_template"] and res.out["attempts"] == []


def test_nothing_that_computes_evaluation_numbers_reads_the_live_dir():
    allowed = {ROOT / "src/smartcoach/llm/live.py", ROOT / "src/smartcoach/dashboard/ui/__init__.py"}   # writer, page
    files = [*ROOT.glob("scripts/*.py"), *ROOT.glob("src/smartcoach/**/*.py"), *ROOT.glob("configs/*.yaml")]
    hits = [f for f in files if f not in allowed and "llm_live" in f.read_text(encoding="utf-8")]
    assert hits == []
    import subprocess
    assert subprocess.run(["git", "check-ignore", "-q", "outputs/llm_live/x.json"], cwd=ROOT).returncode == 0


# ---------------------------------------------------------------- pages (AppTest)
@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    if not REAL:
        pytest.skip("locked inputs not on this machine")
    d = tmp_path_factory.mktemp("bundle")
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    return d


def _setup(bundle_dir, tmp_path, monkeypatch, flag: bool, status: local.Status, make=None):
    from smartcoach.dashboard.view import _load
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(bundle_dir))
    if flag:
        monkeypatch.setenv(live.ENV, "1")
    monkeypatch.setattr(llm_config, "ROOT", tmp_path)
    real = llm_config.load_config
    monkeypatch.setattr(llm_config, "load_config", lambda **kw: real(**{
        **kw, "cache_dir": str(tmp_path / "frozen"), "ledger": str(tmp_path / "ledger.jsonl"), "provider": "ollama",
        "model": "m:7b", "model_digest": DIGEST[:12]}))
    monkeypatch.setattr(local, "status", lambda c, **k: status)
    calls = []

    def fake_make(c, k):
        calls.append(c)
        return make() if make else pytest.fail("client created")
    monkeypatch.setattr(client, "make_llm", fake_make)
    _load.cache_clear()
    return calls


def _row(bundle_dir):
    P = pd.read_parquet(bundle_dir / "possessions.parquet")
    return P[P["in_demo"] & P["has_shap"]].iloc[0]


def _poss_page(bundle_dir):
    from streamlit.testing.v1 import AppTest
    row = _row(bundle_dir)
    at = AppTest.from_file(str(ROOT / "app/pages/1_Possession.py"), default_timeout=120).run()
    at.radio(key="scope").set_value("Demo").run()
    at.selectbox(key="game").set_value(row["game_id"]).run()
    at.selectbox(key="possession").set_value(row["possession_id"]).run()
    assert not at.exception and not at.error, ([e.value for e in at.exception], [e.value for e in at.error])
    return at


def _facts(bundle_dir):
    from smartcoach.dashboard.view import _load, load_bundle
    from smartcoach.llm.facts import build_facts
    _load.cache_clear()
    return build_facts(load_bundle(), "possession", _row(bundle_dir)["possession_id"])


def _live_buttons(at):
    return [b for b in at.button if b.label == text.LLM_LIVE_BUTTON]


def _captions(at):
    return [str(c.value) for c in at.caption]


READY = local.Status(True, "m:7b")


def test_default_mode_has_no_live_button(bundle_dir, tmp_path, monkeypatch):
    _setup(bundle_dir, tmp_path, monkeypatch, flag=False, status=READY)
    at = _poss_page(bundle_dir)
    assert _live_buttons(at) == [] and len(at.button) == 0
    assert not any(text.LIVE_MODE_ON in str(e.value) for e in at.sidebar.info)
    assert not any("Chế độ AI trực tiếp" in s for s in _captions(at) + [str(w.value) for w in at.sidebar.warning])


def test_flag_shows_the_button_and_the_sidebar_says_live_mode(bundle_dir, tmp_path, monkeypatch):
    _setup(bundle_dir, tmp_path, monkeypatch, flag=True, status=READY)
    at = _poss_page(bundle_dir)
    assert len(_live_buttons(at)) == 1
    assert any(text.LIVE_MODE_ON in str(e.value) for e in at.sidebar.info)
    assert text.LLM_LIVE_HELP.format(limit="120") in _captions(at)  # no timing in this ledger: limit only


@pytest.mark.parametrize("reason", [local.REASON_DOWN, local.REASON_DIGEST.format(model="m:7b")])
def test_ollama_down_or_digest_drift_hides_the_button_and_says_why(bundle_dir, tmp_path, monkeypatch, reason):
    _setup(bundle_dir, tmp_path, monkeypatch, flag=True, status=local.Status(False, reason=reason))
    at = _poss_page(bundle_dir)
    assert _live_buttons(at) == []
    assert text.LLM_LIVE_UNAVAILABLE.format(reason=reason) in _captions(at)
    assert any(text.LIVE_MODE_OFF.format(reason=reason) == str(w.value) for w in at.sidebar.warning)


def test_click_shows_live_source_and_leaves_the_frozen_cache_alone(bundle_dir, tmp_path, monkeypatch):
    calls = _setup(bundle_dir, tmp_path, monkeypatch, flag=True, status=READY, make=lambda: FakeLLM([part]))
    f = _facts(bundle_dir)
    part = template_part(f)                                          # passes the validator on these facts
    at = _poss_page(bundle_dir)
    _live_buttons(at)[0].click().run()
    assert not at.exception and not at.error
    assert len(calls) == 1 and calls[0].cache_dir == tmp_path / "outputs/llm_live"
    assert any(compose(f, part) == str(m.value) for m in at.markdown)
    caps = _captions(at)
    assert "Nguồn: AI trực tiếp, chưa được người chấm" in caps and text.LLM_LIVE_NOTE in caps
    assert not _live_buttons(at)[0].disabled                         # unlocked again
    assert not (tmp_path / "frozen").exists()                        # nothing written to the frozen cache
    assert len(list((tmp_path / "outputs/llm_live").glob("*.json"))) == 1


def test_timeout_falls_back_to_the_cached_text(bundle_dir, tmp_path, monkeypatch):
    slow = BlockingLLM()
    _setup(bundle_dir, tmp_path, monkeypatch, flag=True, status=READY, make=lambda: slow)
    f = _facts(bundle_dir)
    part = template_part(f)
    import dataclasses
    frozen_cfg = dataclasses.replace(llm_config.load_config(), cache_only=False)
    client.explain(f, frozen_cfg, make_llm=lambda: FakeLLM([part]))  # the frozen cache entry of this possession
    before = tree_sha(tmp_path / "frozen")
    monkeypatch.setattr(live, "TIMEOUT_S", 1.0)
    try:
        at = _poss_page(bundle_dir)
        assert "Nguồn: cache" in _captions(at)
        t0 = time.perf_counter()
        _live_buttons(at)[0].click().run()
        assert time.perf_counter() - t0 < 30 and slow.calls == 1
        assert not at.exception and not at.error
        caps = _captions(at)
        assert text.LLM_LIVE_TIMEOUT.format(limit="1") in caps and "Nguồn: cache" in caps
        assert any(compose(f, part) == str(m.value) for m in at.markdown)
        assert not any(text.SOURCE_LIVE in c for c in caps)
    finally:
        slow.gate.set()
    assert tree_sha(tmp_path / "frozen") == before


def test_context_cells_c1_c2_use_the_template_in_live_mode(bundle_dir, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from smartcoach.dashboard import context as ctx
    calls = _setup(bundle_dir, tmp_path, monkeypatch, flag=True, status=READY, make=lambda: FakeLLM([GOOD]))
    seen = set()
    for dim, cells in ctx.DIMENSIONS.items():
        for cell in cells:
            hit = ctx.comparison_for_cell(dim, cell)
            if hit is None or hit[0] in seen:
                continue
            seen.add(hit[0])
            at = AppTest.from_file(str(ROOT / "app/pages/2_Boi_canh.py"), default_timeout=120).run()
            at.button_group(key="dim").set_value(dim).run()
            at.button_group(key="cell").set_value(cell).run()
            assert not at.exception and not at.error
            assert any(text.LIVE_MODE_ON in str(e.value) for e in at.sidebar.info)   # live mode is on ...
            assert _live_buttons(at) == []                                          # ... but no button here
            assert text.LLM_FIXED_TEMPLATE_NOTE in _captions(at)
    assert seen == {"C1", "C2"} and calls == []
