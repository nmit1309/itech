"""Giai đoạn 4B-4: lớp LLM (facts, validator, câu mẫu, cache, client giả). Không mở socket nào."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from smartcoach.dashboard import bundle as bd
from smartcoach.llm import cache, client
from smartcoach.llm.config import load_config
from smartcoach.llm.facts import (ContextFacts, ContextRow, Feature, Metric, OverviewFacts, PossessionFacts,
                                  build_facts, cache_key, facts_json, payload_json)
from smartcoach.llm.prompt import PROMPT_SHA256, PROMPT_VERSION, SYSTEM_V1, user_message
from smartcoach.llm.compose import compose
from smartcoach.llm.templates import template, template_part
from smartcoach.llm.validator import validate

ROOT = Path(__file__).resolve().parents[1]
REAL = all(bd.BundlePaths().p(r).exists() for r in (bd.BundlePaths.pkl, bd.BundlePaths.oof, bd.BundlePaths.joined))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any connection outside loopback fails (asyncio's self-pipe on Windows uses a loopback socket pair)."""
    real_connect = socket.socket.connect

    def guarded(self, address, *a, **k):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"network access in a test: {address}")
        return real_connect(self, address, *a, **k)

    def refuse(address, *a, **k):
        raise AssertionError(f"network access in a test: {address}")
    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_network_guard_blocks_outside_connections():
    with pytest.raises(AssertionError):
        socket.create_connection(("api.anthropic.com", 443))
    with socket.socket() as s, pytest.raises(AssertionError):
        s.connect(("160.79.104.10", 443))


def poss(**kw) -> PossessionFacts:
    feats = [Feature(name=f"Đặc trưng {c}", vi_desc="mô tả", value=v, unit="ft", shap=s, direction=d, level=lv,
                     group="circular14")
             for c, v, s, d, lv in [("A", "59", "+0,90", "làm tăng", "cao"), ("B", "6,1", "−0,56", "làm giảm", "thấp"),
                                    ("C", "84", "+0,49", "làm tăng", "trung bình")]]
    base = dict(possession_id="0021500002_0086", pred_class="fast break",
                prob={"pick-and-roll": "0,19", "isolation": "0,00", "motion offense": "0,06",
                      "fast break": "0,38", "ambiguous (không xác định)": "0,37"},
                weak_rule_empty=False, top_features=feats, shap_note="SHAP mô tả, không nhân quả.")
    base.update(kw)
    return PossessionFacts(**base)


def ctxf() -> ContextFacts:
    rows = [ContextRow(tactic=t, diff_pp=d, holm_ci=ci, passed=p, status="x", signs_agree=True)
            for t, d, ci, p in [("isolation", "+4,85", ["2,30", "7,38"], True),
                                ("motion offense", "−7,68", ["−11,26", "−4,16"], True),
                                ("fast break", "+1,80", ["−0,06", "3,73"], False),
                                ("pick-and-roll", "+1,04", ["−1,37", "3,59"], False)]]
    return ContextFacts(comparison="C1", dimension="Thời gian", cell_x="còn dưới 2 phút", cell_ref="còn trên 6 phút",
                        rows=rows, n_x="1772", n_ref="6237", note="mô tả")


# the two features with the largest |SHAP| (D46: the validator wants both, each in its own sentence or same sign)
FEAT2 = (" Đặc trưng A ở mức cao (59 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,90). Đặc trưng B ở "
         "mức thấp (6,1 ft) làm giảm khả năng model chọn lớp này (đóng góp SHAP −0,56).")
# D46: for a possession the LLM writes part (b) only; ids and clocks are still ignored by the number check
GOOD = FEAT2.strip() + " Pha 0021500002_0086 bắt đầu lúc 7:41."


# what may leave the machine for one possession (D43: no human label, no tracking, no blind-pack id)
POSSESSION_KEYS = {"kind", "possession_id", "pred_class", "prob", "prob_source", "weak_rule_empty", "top_features",
                   "shap_note", "class_caveat", "caveat_required"}
FEATURE_KEYS = {"name", "vi_desc", "value", "unit", "shap", "direction", "level", "group"}   # no threshold, no n
TRACKING_WORDS = ("trajectory", "moments", "frames", "player_id", "player_name", "x_loc", "y_loc", "human_label")


def _numbers_in_lists(obj):
    """Longest list of plain numbers anywhere in the JSON: tracking would be long numeric arrays."""
    if isinstance(obj, list):
        own = len(obj) if obj and all(isinstance(v, (int, float)) for v in obj) else 0
        return max([own] + [_numbers_in_lists(v) for v in obj])
    if isinstance(obj, dict):
        return max([0] + [_numbers_in_lists(v) for v in obj.values()])
    return 0


def assert_no_private(sent: str):
    low = sent.lower()
    assert not any(w in low for w in TRACKING_WORDS), sent
    assert _numbers_in_lists(json.loads(sent)) == 0     # every number in facts is a printed string


# ---------------------------------------------------------------- validator
def test_good_text_passes_ids_and_clock_ignored():
    r = validate(GOOD, poss())
    assert r.ok, r.errors


@pytest.mark.parametrize("bad, why", [
    ("Pha được model phân loại là fast break với xác suất 0,42.", "số"),           # invented
    ("Pha được model phân loại là fast break với xác suất 0,4.", "số"),            # rounded differently
    ("Pha được model phân loại là fast break với xác suất 38%.", "số"),            # rescaled
    ("Pha được model phân loại là fast break; 3 đặc trưng lớn nhất.", "số"),       # bare 3 not next to seed/lớp
    ("Pha được model phân loại là fast break, không phải đề xuất.", "từ cấm"),     # negation still counts
    ("Pha được model phân loại là fast break, khong phai de xuat.", "từ cấm"),     # without accents
    ("Pha được model phân loại là fast break, hiệu quả hơn.", "từ cấm"),
    ("Pha được model phân loại là fast break; đội dùng chiến thuật này.", "từ cấm"),
    ("Pha được model phân loại là fast break; tối ưu.", "từ cấm"),
    ("Pha được model phân loại là fast break, nhiều điểm.", "từ cấm"),
    ("Đặc trưng A làm tăng khả năng, với xác suất 0,38.", "câu đầu/câu cuối"),   # D46: (a) owns "xác suất"
    ("Pha được model phân loại là fast break. " + "từ " * 120, "quá dài"),
])
def test_validator_rejects(bad, why):
    r = validate(bad, poss())
    assert not r.ok and any(why in e for e in r.errors), r.errors


def test_exempt_3_and_5_only_next_to_seed_or_lop():
    assert validate("Pha được model phân loại là fast break (trung bình 3 seed, 5 lớp)." + FEAT2, poss()).ok
    assert not validate("Pha được model phân loại là fast break, 5 lần.", poss()).ok


def test_class_not_in_facts_rejected():
    r = validate("Phép C1: isolation +4,85 điểm %; ambiguous không đổi.", ctxf())
    assert not r.ok and any("tên lớp" in e for e in r.errors)
    assert validate("Phép C1: isolation +4,85 điểm % [2,30; 7,38], motion offense giảm 7,68 điểm %.", ctxf()).ok


def test_model_phan_loai_required_only_for_possession():
    assert validate("Phép C1 so hai nhóm; isolation +4,85 điểm %.", ctxf()).ok


def test_system_prompt_v1_has_the_two_added_sentences():
    assert PROMPT_VERSION == "v1" == load_config().prompt_version
    assert "Không nhắc tới đề xuất dưới bất kỳ hình thức nào, kể cả câu phủ định." in SYSTEM_V1
    assert "Không nói về tần suất thật của chiến thuật." in SYSTEM_V1


def test_retry_message_carries_errors():
    m = user_message(poss(), ["có từ cấm: tối ưu"], "bản cũ")
    assert "có từ cấm: tối ưu" in m and "bản cũ" in m and "FACTS:" in m


# ---------------------------------------------------------------- templates
def test_templates_pass_validator_on_synthetic_facts():
    for f in (poss(), poss(class_caveat="Isolation là lớp yếu nhất trên nhãn người.", caveat_required=["yếu nhất"]),
              poss(weak_rule_empty=True),
              ctxf(), OverviewFacts(messages=["A: x", "B: y", "C: z"], metrics=[Metric(name="m", value="0,491",
                                                                                       registry_key="k")],
                                    limitations=["hạn chế"])):
        r = validate(template_part(f), f)          # D46: the template's (b) for a possession
        assert r.ok, (template(f), r.errors)
        assert len(template(f).split()) <= 120


@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
def test_templates_pass_validator_on_every_demo_fact(tmp_path_factory):
    from smartcoach.dashboard.view import _load
    d = tmp_path_factory.mktemp("bundle")
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    b = _load(str(d))
    blind = bd.blind_pipe_ids(bd.BundlePaths())
    items = [("possession", p) for p in b.possessions.loc[b.possessions["in_demo"], "possession_id"]]
    items += [("context_cell", "C1"), ("context_cell", "C2"), ("overview", "overview")]
    assert len(items) == 43
    n_human = n_two = 0
    for kind, key in items:
        f = build_facts(b, kind, key)
        r = validate(template_part(f), f)
        assert r.ok, (key, r.errors)
        assert len(template(f).split()) <= 120, key
        sent = payload_json(f)                                       # D46: what goes to the LLM
        assert not any(i in sent for i in blind), key                # no blind-pack id goes to the API
        assert_no_private(sent)
        if kind == "possession":                                     # the human label is in the bundle, not in facts
            row = b.possessions.set_index("possession_id").loc[key]
            assert "human_label" in b.possessions.columns and set(json.loads(sent)) <= POSSESSION_KEYS, key
            assert not {"weak_rule_empty", "class_caveat", "caveat_required"} & set(json.loads(sent)), key
            for x in json.loads(sent)["top_features"]:                # level, but no threshold or sample size
                assert set(x) == FEATURE_KEYS and x["level"] in ("thấp", "trung bình", "cao"), key
            t = template(f)                                          # the three parts of the template
            assert t.startswith(f"Pha này được model phân loại là {f.pred_class}, với xác suất "), key
            assert ") (" not in t, key                                   # 1b (D46): no nested parentheses
            assert t.count(" ở mức ") in (2, 3) and ("Luật gán nhãn" in t) == f.weak_rule_empty, key
            n_two += t.count(" ở mức ") == 2
            assert (f.class_caveat is None and "Lưu ý" not in t) or t.endswith("Lưu ý: " + f.class_caveat), key
            for tok in f.caveat_required or []:                      # D46: was a validator check
                assert tok in t, key
            if isinstance(row["human_label"], str):
                n_human += 1
    assert n_human > 0                                               # the check above saw labelled possessions
    _load.cache_clear()


# ---------------------------------------------------------------- cache and client (fake LLM)
class FakeLLM:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def generate(self, system, user):
        self.calls.append(user)
        return client.Reply(text=self.answers.pop(0), input_tokens=1500, output_tokens=300, stop_reason="STOP",
                            model="fake-flash", thinking_tokens=7)


def cfg(tmp_path, **kw):
    """API path (Gemini block) unless provider is given: 429/503 retries and the daily limit are tested on it."""
    kw = {"cache_only": False, "provider": "gemini", **kw}
    return load_config(cache_dir=str(tmp_path / "cache"), ledger=str(tmp_path / "ledger.jsonl"), **kw)


def test_cache_key_depends_on_facts_prompt_provider_and_model():
    f = poss()
    assert cache_key(f, "v1", "gemini", "m") == cache_key(poss(), "v1", "gemini", "m")
    assert len({cache_key(f, "v1", "gemini", "m"), cache_key(f, "v2", "gemini", "m"),
                cache_key(f, "v1", "gemini", "n"), cache_key(f, "v1", "anthropic", "m"),
                cache_key(poss(weak_rule_empty=True), "v1", "gemini", "m")}) == 5


def test_cache_only_never_creates_a_client(tmp_path):
    c = cfg(tmp_path, cache_only=True)
    out = client.explain(poss(), c, make_llm=lambda: pytest.fail("client created in cache_only mode"))
    assert out["shown_source"] == "mẫu" and out["validator"]["ok"]
    assert not (tmp_path / "ledger.jsonl").exists()


def test_llm_pass_then_cache_hit(tmp_path):
    c = cfg(tmp_path)
    fake = FakeLLM([GOOD])
    out = client.explain(poss(), c, make_llm=lambda: fake)
    assert out["shown_source"] == "LLM" and out["part"] == GOOD and len(fake.calls) == 1
    assert out["text"] == compose(poss(), GOOD)                      # D46: (a) + (b) + (c)
    again = client.explain(poss(), c, make_llm=lambda: pytest.fail("called despite cache"))
    assert again["shown_source"] == "cache" and again["text"] == compose(poss(), GOOD)
    # Gemini free tier: 0 USD, but tokens are logged for every call
    rows = [json.loads(x) for x in Path(c.ledger).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["cost_usd"] == 0 and cache.spent_usd(c.ledger) == 0
    assert (rows[0]["input_tokens"], rows[0]["output_tokens"], rows[0]["thinking_tokens"]) == (1500, 300, 7)
    assert rows[0]["provider"] == "gemini" and rows[0]["quota_day"]
    a = load_config(provider="anthropic")
    assert a.cost(1500, 300) == pytest.approx((1500 * 4 + 300 * 20) / 1e6)


def test_retry_once_with_errors_then_pass(tmp_path):
    fake = FakeLLM(["Pha là fast break, tối ưu, xác suất 0,99.", GOOD])
    out = client.explain(poss(), cfg(tmp_path), make_llm=lambda: fake)
    assert out["source"] == "LLM" and len(out["attempts"]) == 2
    assert "tối ưu" in fake.calls[1] and "0,99" in fake.calls[1]


def test_two_failures_fall_back_to_template(tmp_path):
    fake = FakeLLM(["xác suất 0,99", "đề xuất"])
    out = client.explain(poss(), cfg(tmp_path), make_llm=lambda: fake)
    assert out["source"] == "mẫu" and out["text"] == template(poss()) and out["validator"]["ok"]
    assert len(json.loads(Path(next((tmp_path / "cache").glob("*.json"))).read_text(encoding="utf-8"))["attempts"]) == 2


@pytest.mark.parametrize("reason", ["blocked (SAFETY)", "empty (STOP)"])
def test_refusal_goes_to_template_without_retry_and_is_counted(tmp_path, reason):
    class Refuser(FakeLLM):
        def generate(self, system, user):
            r = super().generate(system, user)
            r.refusal, r.text = reason, ""
            return r
    fake = Refuser([GOOD, GOOD])
    out = client.explain(poss(), cfg(tmp_path), make_llm=lambda: fake)
    assert out["source"] == "mẫu" and out["text"] == template(poss()) and out["validator"]["ok"]
    assert out["refused"] and out["refusal"] == reason and len(fake.calls) == 1
    row = json.loads(Path(tmp_path / "ledger.jsonl").read_text(encoding="utf-8"))
    assert row["refusal"] == reason


def test_cost_cap_stops_calls(tmp_path):
    c = cfg(tmp_path, cost_cap_usd=0.0001)
    cache.record(c.ledger, {"cost_usd": 0.0002})
    with pytest.raises(client.BudgetExceeded):
        client.explain(poss(), c, make_llm=lambda: FakeLLM([GOOD]))


def test_secrets_file_is_ignored_and_llm_dir_is_ignored():
    import subprocess
    for p in (".streamlit/secrets.toml", "outputs/llm/cache/x.json", "outputs/llm/cost_ledger.jsonl"):
        assert subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT).returncode == 0, p


def test_only_client_imports_an_llm_sdk():
    for f in sorted((ROOT / "src/smartcoach").rglob("*.py")) + sorted((ROOT / "app").rglob("*.py")):
        src = f.read_text(encoding="utf-8")
        if "import anthropic" in src or "from google import genai" in src or "google.genai" in src:
            assert f.name == "client.py", f


# ---------------------------------------------------------------- UI: [Sinh] hidden in cache_only mode
@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
@pytest.mark.parametrize("provider, cache_only, running, buttons", [
    ("gemini", True, False, 0), ("gemini", False, False, 1),                 # API: [Sinh] when no cache
    ("ollama", True, True, 0), ("ollama", True, False, 0),                   # demo default: never a button
    ("ollama", False, True, 1), ("ollama", False, False, 0)])                # live button only if Ollama runs
def test_generate_button_only_without_cache_only(tmp_path, monkeypatch, provider, cache_only, running, buttons):
    from streamlit.testing.v1 import AppTest

    import smartcoach.llm.config as llm_config
    from smartcoach.dashboard.view import _load
    from smartcoach.llm import local

    d = tmp_path / "bundle"
    d.mkdir()
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    real = llm_config.load_config
    monkeypatch.setattr(llm_config, "load_config", lambda **kw: real(cache_dir=str(tmp_path / "c"),
                                                                     ledger=str(tmp_path / "l.jsonl"),
                                                                     cache_only=cache_only, provider=provider,
                                                                     model="m:7b", model_digest=DIGEST[:12]))
    monkeypatch.setattr(client, "make_llm", lambda *a, **k: pytest.fail("client created"))
    monkeypatch.setattr(local, "status", lambda c, **k: local.Status(running, "m:7b" if running else ""))
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(d))
    at = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    assert not at.exception and not at.error
    assert len(at.button) == buttons
    if provider == "ollama":
        side = [str(c.value) for c in at.sidebar.caption]
        assert side == ["AI trên máy: sẵn sàng (m:7b)" if running else "AI trên máy: không chạy"]
        if buttons:
            assert at.button[0].label == "Sinh lại trực tiếp"
            assert any(str(c.value) == "chạy trên máy" for c in at.caption)   # no ledger timing yet: no seconds
    assert any("Nguồn: mẫu" in str(c.value) for c in at.caption)
    # the facts given to the AI are shown under the box, without the human label
    shown = [e for e in at.expander if e.label == "Xem dữ liệu đưa cho AI"]
    assert len(shown) == 1
    code = shown[0].code[0].value
    assert "human_label" not in code and '"kind": "overview"' in code
    _load.cache_clear()


# ---------------------------------------------------------------- D43: what goes over the API
def test_possession_facts_have_no_human_label_field():
    assert "human_label" not in PossessionFacts.model_fields
    with pytest.raises(Exception):
        PossessionFacts(**{**poss().model_dump(), "human_label": "isolation"})


def test_payload_sent_to_the_llm_has_no_human_label_no_blind_id_no_tracking(tmp_path):
    fake = FakeLLM([GOOD])
    client.explain(poss(), cfg(tmp_path), make_llm=lambda: fake)
    sent = fake.calls[0].split("FACTS:\n", 1)[1]
    assert set(json.loads(sent)) <= POSSESSION_KEYS
    assert_no_private(sent)
    assert "human_label" not in fake.calls[0]


@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
def test_payload_for_every_demo_item_has_no_blind_id(tmp_path_factory, tmp_path):
    from smartcoach.dashboard.view import _load
    d = tmp_path_factory.mktemp("bundle2")
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    b = _load(str(d))
    blind = bd.blind_pipe_ids(bd.BundlePaths())
    c = cfg(tmp_path, daily_request_limit=None)
    for pid in b.possessions.loc[b.possessions["in_demo"], "possession_id"]:
        f = build_facts(b, "possession", pid)
        fake = FakeLLM([template_part(f)])
        client.explain(f, c, make_llm=lambda: fake)
        assert not any(i in fake.calls[0] for i in blind) and "human_label" not in fake.calls[0], pid
    _load.cache_clear()


# ---------------------------------------------------------------- D43: config and provider
def test_config_gemini_block_kept_temperature_0_anthropic_kept():
    assert load_config().provider == "ollama"                            # D45
    g = load_config(provider="gemini")
    assert g.provider == "gemini" and g.temperature == 0 and g.price_input_per_mtok == g.price_output_per_mtok == 0
    assert g.daily_request_limit and g.daily_request_limit > 0
    assert (g.thinking_level is None) != (g.thinking_budget is None)    # exactly one way to set the lowest thinking
    a = load_config(provider="anthropic")
    assert a.model == "claude-opus-5-5" and a.effort == "low" and a.temperature is None
    assert client.api_key_env(g) == "GEMINI_API_KEY" and client.api_key_env(a) == "ANTHROPIC_API_KEY"


def test_gemini_without_model_id_refuses_to_build_a_client(tmp_path):
    with pytest.raises(client.ModelNotSet):
        client.make_llm(cfg(tmp_path, model=""))


# ---------------------------------------------------------------- D43: limits
class RateLimited(Exception):
    def __init__(self, msg="429 RESOURCE_EXHAUSTED", code=429):
        super().__init__(msg)
        self.code = code


def _raising(errs, result="ok"):
    def fn():
        if errs:
            raise errs.pop(0)
        return result
    return fn


def test_one_retry_per_item_on_429_or_503_then_no_answer(tmp_path):
    c = cfg(tmp_path, backoff_initial_s=10, backoff_max_s=25, max_retries_per_item=1)
    waits = []
    assert client.call_with_backoff(_raising([RateLimited("429 ... 'retryDelay': '7s' ...")]), c,
                                    sleep=waits.append) == "ok"
    assert waits == [7]                                  # the server's retryDelay
    waits.clear()
    assert client.call_with_backoff(_raising([RateLimited("503 UNAVAILABLE", code=503)]), c, sleep=waits.append) == "ok"
    assert waits == [10]
    with pytest.raises(client.NoAnswer):                 # second transient error: no second retry
        client.call_with_backoff(_raising([RateLimited("503", code=503), RateLimited("503", code=503)]), c,
                                 sleep=waits.append)
    # the retry budget is shared by the calls of one item
    budget, waits = [1], []
    client.call_with_backoff(_raising([RateLimited("503", code=503)]), c, sleep=waits.append, budget=budget)
    with pytest.raises(client.NoAnswer):
        client.call_with_backoff(_raising([RateLimited("503", code=503)]), c, sleep=waits.append, budget=budget)
    assert waits == [10]


def test_400_and_other_errors_are_not_retried_but_reported(tmp_path):
    c = cfg(tmp_path)
    seen, waits = [], []
    with pytest.raises(RateLimited):
        client.call_with_backoff(_raising([RateLimited("400 INVALID_ARGUMENT", code=400)]), c, sleep=waits.append,
                                 on_fail=seen.append)
    with pytest.raises(ValueError):
        client.call_with_backoff(_raising([ValueError("x")]), c, sleep=waits.append, on_fail=seen.append)
    assert waits == [] and len(seen) == 2


def test_429_on_daily_quota_stops_without_waiting(tmp_path):
    msg = "429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    waits = []
    with pytest.raises(client.DailyLimitReached):
        client.call_with_backoff(_raising([RateLimited(msg)]), cfg(tmp_path), sleep=waits.append)
    assert waits == []


class Flaky(FakeLLM):
    """Raises the given errors first (one per request), then answers."""
    def __init__(self, errors, answers):
        super().__init__(answers)
        self.errors, self.requests = list(errors), 0

    def generate(self, system, user):
        self.requests += 1
        if self.errors:
            raise self.errors.pop(0)
        return super().generate(system, user)


def test_every_request_is_in_the_ledger_failed_ones_included(tmp_path):
    c = cfg(tmp_path, max_retries_per_item=1)
    fake = Flaky([RateLimited("503", code=503)], [GOOD])
    out = client.explain(poss(), c, make_llm=lambda: fake, sleep=lambda s: None)
    assert out["source"] == "LLM" and fake.requests == 2
    rows = cache.rows(c.ledger)
    assert len(rows) == 2 and rows[0]["http_status"] == 503 and rows[0]["error"] and rows[1].get("error") is None
    assert cache.calls_on(c.ledger, rows[0]["quota_day"], "gemini") == 2
    # a 400 is logged too, then raised (no retry, no cache entry)
    fake = Flaky([RateLimited("400 INVALID_ARGUMENT", code=400)], [GOOD])
    with pytest.raises(RateLimited):
        client.explain(poss(possession_id="0021500002_0087"), c, make_llm=lambda: fake, sleep=lambda s: None)
    assert fake.requests == 1 and cache.rows(c.ledger)[-1]["http_status"] == 400
    # a daily-quota 429 is logged, then DailyLimitReached
    fake = Flaky([RateLimited("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier")], [GOOD])
    with pytest.raises(client.DailyLimitReached):
        client.explain(poss(possession_id="0021500002_0088"), c, make_llm=lambda: fake, sleep=lambda s: None)
    assert len(cache.rows(c.ledger)) == 4 and cache.rows(c.ledger)[-1]["http_status"] == 429
    assert len(list((tmp_path / "cache").glob("*.json"))) == 1


def test_failed_requests_count_toward_the_daily_limit(tmp_path):
    import datetime as dt
    c = cfg(tmp_path, daily_request_limit=2, max_retries_per_item=1)
    day = dt.datetime(2026, 12, 7, 20, 0, tzinfo=dt.timezone.utc)
    fake = Flaky([RateLimited("503", code=503), RateLimited("503", code=503)], [GOOD])
    with pytest.raises(client.NoAnswer):
        client.explain(poss(), c, make_llm=lambda: fake, now=lambda: day, sleep=lambda s: None)
    with pytest.raises(client.DailyLimitReached):                      # 2 failed requests already used the day
        client.explain(poss(), c, make_llm=lambda: fake, now=lambda: day, sleep=lambda s: None)
    assert fake.requests == 2


def test_retry_budget_is_per_item_across_validator_attempts(tmp_path):
    c = cfg(tmp_path, max_retries_per_item=1)
    # attempt 1: 503 then a bad answer; attempt 2: 503 again -> no retry left for this item
    fake = Flaky([], ["xác suất 0,99"])
    seq = [RateLimited("503", code=503), None, RateLimited("503", code=503)]

    def generate(system, user):
        fake.requests += 1
        e = seq.pop(0) if seq else None
        if e is not None:
            raise e
        return FakeLLM.generate(fake, system, user)
    fake.generate = generate
    with pytest.raises(client.NoAnswer):
        client.explain(poss(), c, make_llm=lambda: fake, sleep=lambda s: None)
    assert fake.requests == 3


def test_daily_request_limit_from_config(tmp_path):
    import datetime as dt
    c = cfg(tmp_path, daily_request_limit=2)
    day1 = dt.datetime(2026, 12, 7, 20, 0, tzinfo=dt.timezone.utc)      # 12:00 in Los Angeles
    fake = FakeLLM([GOOD, GOOD, GOOD])
    client.explain(poss(), c, make_llm=lambda: fake, now=lambda: day1)
    client.explain(poss(possession_id="0021500002_0087"), c, make_llm=lambda: fake, now=lambda: day1)
    with pytest.raises(client.DailyLimitReached):
        client.explain(poss(possession_id="0021500002_0088"), c, make_llm=lambda: fake, now=lambda: day1)
    assert len(fake.calls) == 2
    day2 = day1 + dt.timedelta(hours=12)                                  # past midnight Pacific
    out = client.explain(poss(possession_id="0021500002_0088"), c, make_llm=lambda: fake, now=lambda: day2)
    assert out["source"] == "LLM" and len(fake.calls) == 3


# ---------------------------------------------------------------- D43: Gemini response handling (no network)
def _gemini_response(text=None, finish="STOP", block=None):
    from google.genai import types
    parts = [types.Part(text="nghĩ", thought=True)] + ([types.Part(text=text)] if text is not None else [])
    cands = [] if block else [types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)]
    return types.GenerateContentResponse(
        candidates=cands, model_version="fake-flash",
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block) if block else None,
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=900, candidates_token_count=120,
                                                                  thoughts_token_count=5))


@pytest.mark.parametrize("resp, refusal", [
    (dict(text=GOOD), None),
    (dict(text="", finish="STOP"), "empty (STOP)"),
    (dict(text=None, finish="MAX_TOKENS"), "empty (MAX_TOKENS)"),
    (dict(text="x", finish="SAFETY"), "blocked (SAFETY)"),
    (dict(block="PROHIBITED_CONTENT"), "prompt blocked (PROHIBITED_CONTENT)"),
])
def test_gemini_reply_parsing_and_refusals(tmp_path, resp, refusal):
    llm = object.__new__(client.GeminiLLM)
    llm.cfg = cfg(tmp_path, model="fake-flash")
    llm._call = lambda system, user: _gemini_response(**resp)
    r = llm.generate("sys", "user")
    assert r.refusal == refusal
    assert (r.input_tokens, r.output_tokens) == (900, 120) and r.thinking_tokens == 5
    if refusal is None:
        assert r.text == GOOD and r.stop_reason == "STOP"           # thought parts are not part of the text


def test_gemini_request_config_temperature_and_thinking(tmp_path):
    llm = object.__new__(client.GeminiLLM)
    llm.cfg = cfg(tmp_path, model="fake-flash", thinking_level="minimal", thinking_budget=None)
    gc = llm._config("sys")
    assert gc.temperature == 0 and gc.system_instruction == "sys" and gc.thinking_config.thinking_level.value == "MINIMAL"
    llm.cfg = cfg(tmp_path, model="fake-flash", thinking_level=None, thinking_budget=0)
    assert llm._config("sys").thinking_config.thinking_budget == 0


# ---------------------------------------------------------------- D43: build_llm_cache resumes from the cache
def test_build_llm_cache_resumes_after_interruption(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_llm_cache", ROOT / "scripts/build_llm_cache.py")
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)
    ids = ["0021500002_0086", "0021500002_0087", "0021500002_0088"]
    monkeypatch.setattr(bl, "load_bundle", lambda: None)
    monkeypatch.setattr(bl, "items", lambda b: [("possession", i) for i in ids])
    monkeypatch.setattr(bl, "build_facts", lambda b, k, x: poss(possession_id=x))
    monkeypatch.setattr(bl, "load_config", lambda **kw: cfg(tmp_path, **kw))
    monkeypatch.setattr(bl, "api_key", lambda env: None)
    monkeypatch.setattr(bl.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())

    class Interrupting(FakeLLM):
        def generate(self, system, user):
            if len(self.calls) == 1:
                raise KeyboardInterrupt
            return super().generate(system, user)
    first = Interrupting([GOOD, GOOD, GOOD])
    monkeypatch.setattr(client, "make_llm", lambda c, k: first)
    assert bl.main([]) == 130
    assert len(list((tmp_path / "cache").glob("*.json"))) == 1 and not list((tmp_path / "cache").glob("*.tmp"))
    second = FakeLLM([GOOD, GOOD, GOOD])
    monkeypatch.setattr(client, "make_llm", lambda c, k: second)
    assert bl.main([]) == 0
    assert len(second.calls) == 2                       # only the two missing items were sent
    assert len(list((tmp_path / "cache").glob("*.json"))) == 3
    third = FakeLLM([])
    monkeypatch.setattr(client, "make_llm", lambda c, k: pytest.fail("called with a full cache"))
    assert bl.main([]) == 0 and third.calls == []


def test_build_llm_cache_refuses_without_committed_prereg(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_llm_cache", ROOT / "scripts/build_llm_cache.py")
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)
    monkeypatch.setattr(bl, "load_bundle", lambda: None)
    monkeypatch.setattr(bl, "items", lambda b: [("possession", "0021500002_0086")])
    monkeypatch.setattr(bl, "build_facts", lambda b, k, x: poss(possession_id=x))
    monkeypatch.setattr(bl, "load_config", lambda **kw: cfg(tmp_path, **kw))
    monkeypatch.setattr(bl.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 1})())
    monkeypatch.setattr(client, "make_llm", lambda c, k: pytest.fail("called without prereg"))
    assert bl.main([]) == 2


# ---------------------------------------------------------------- UI: which note goes under the LLM box
AI_NOTE, FALLBACK_NOTE = "Văn bản do AI viết", "Câu mẫu tự động: AI không trả lời được"


def test_llm_captions_follow_the_text_source_not_the_cache_flag():
    from smartcoach.dashboard import text as t
    from smartcoach.dashboard.ui import llm_captions
    ai = llm_captions({"source": "LLM", "shown_source": "cache", "attempts": [{}]})
    assert ai[0] == t.LLM_AI_NOTE and t.LLM_NOTE in ai and t.LLM_FALLBACK_NOTE not in ai
    # a cached template (two validator failures, or a refusal) is not AI text
    for out in ({"source": "mẫu", "shown_source": "cache", "attempts": [{}, {}], "refused": False},
                {"source": "mẫu", "shown_source": "LLM", "attempts": [{}], "refused": True}):
        c = llm_captions(out)
        assert t.LLM_FALLBACK_NOTE in c and t.LLM_AI_NOTE not in c and t.LLM_NOTE not in c
    # no cache yet, AI never asked
    c = llm_captions({"source": "mẫu", "shown_source": "mẫu", "attempts": [], "refused": False})
    assert t.LLM_TEMPLATE_NOTE in c and t.LLM_FALLBACK_NOTE not in c and t.LLM_AI_NOTE not in c


@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
@pytest.mark.parametrize("case", ["ai", "fallback"])
def test_llm_box_note_for_ai_text_and_for_template(tmp_path, monkeypatch, case):
    """The box on Home, served from a seeded cache (cache_only, no client): AI text gets the AI note; a template
    stored after the AI failed gets the fallback note and never the AI note."""
    from streamlit.testing.v1 import AppTest

    import smartcoach.llm.config as llm_config
    from smartcoach.dashboard.view import _load, load_bundle

    d = tmp_path / "bundle"
    d.mkdir()
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(d))
    real = llm_config.load_config
    patched = lambda **kw: real(cache_dir=str(tmp_path / "c"), ledger=str(tmp_path / "l.jsonl"), cache_only=True)
    monkeypatch.setattr(llm_config, "load_config", patched)
    monkeypatch.setattr(client, "make_llm", lambda *a, **k: pytest.fail("client created"))
    c = patched()
    f = build_facts(load_bundle(), "overview", "overview")
    body = "Văn bản giả của AI cho mục tổng quan." if case == "ai" else template(f)
    cache.write(c.cache_dir, client.key_for(f, c),
                {"text": body, "source": "LLM" if case == "ai" else "mẫu", "attempts": [{}, {}],
                 "refused": False, "validator": {"ok": True, "errors": []}, "prompt_sha256": PROMPT_SHA256,
                 "provider": c.provider, "model": c.model, "model_digest": c.model_digest})
    _load.cache_clear()
    at = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    assert not at.exception
    caps = [str(x.value) for x in at.caption]
    assert any(body == str(m.value) for m in at.markdown)
    assert any("Nguồn: cache" in x for x in caps)
    if case == "ai":
        assert any(AI_NOTE in x for x in caps) and not any(FALLBACK_NOTE in x for x in caps)
    else:
        assert any(FALLBACK_NOTE in x for x in caps) and not any(AI_NOTE in x for x in caps)
    _load.cache_clear()


# ---------------------------------------------------------------- 4B-4f: the trial run is not gated by the prereg
def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_llm_trial_runs_without_prereg_and_counts_toward_the_daily_limit(tmp_path, monkeypatch):
    import subprocess
    import sys
    lt = _load_script("llm_trial")
    src = (ROOT / "scripts/llm_trial.py").read_text(encoding="utf-8")
    assert "prereg" not in src.lower() and "subprocess" not in src     # no prereg gate in the trial script
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("trial asked git"))
    ids = ["0021500002_0086", "0021500002_0087", "0021500002_0088"]
    monkeypatch.setattr(lt, "ROOT", tmp_path)
    monkeypatch.setattr(lt, "load_bundle", lambda: None)
    monkeypatch.setattr(lt, "pick", lambda b, n: ids[:n])
    monkeypatch.setattr(lt, "build_facts", lambda b, k, x: poss(possession_id=x))
    monkeypatch.setattr(lt, "load_config", lambda **kw: load_config(**{**kw, "ledger": str(tmp_path / "ledger.jsonl"),
                                                                         "daily_request_limit": 2,
                                                                         "provider": "gemini"}))
    monkeypatch.setattr(lt, "api_key", lambda env: None)
    fake = FakeLLM([GOOD, GOOD, GOOD])
    monkeypatch.setattr(client, "make_llm", lambda c, k: fake)
    monkeypatch.setattr(sys, "argv", ["llm_trial.py", "--n", "3"])
    (tmp_path / "outputs/llm").mkdir(parents=True)
    lt.main()
    assert len(fake.calls) == 2                                          # third item stopped by the daily limit
    rows = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and all(r["tag"] == "4B-4f" and r["provider"] == "gemini" for r in rows)
    assert cache.calls_on(tmp_path / "ledger.jsonl", rows[0]["quota_day"], "gemini") == 2
    rep = json.loads((tmp_path / "outputs/llm/trial_4b4f.json").read_text(encoding="utf-8"))
    assert [i["possession_id"] for i in rep["items"]] == ids[:2]


def test_list_gemini_models_flash_rule():
    lg = _load_script("list_gemini_models")
    gen = ["generateContent", "countTokens"]
    ok = [n for n in ["models/gemini-3.8-flash", "models/gemini-3.10-flash", "models/gemini-3.5-flash-lite",
                      "models/gemini-2.5-pro", "models/gemini-omni-flash-preview", "models/gemini-3.1-flash-image",
                      "models/gemini-2.0-flash-exp", "models/gemma-4-31b-it"] if lg.eligible_flash(n, gen)]
    assert ok == ["models/gemini-3.8-flash", "models/gemini-3.10-flash"]
    assert not lg.eligible_flash("models/gemini-3.8-flash", ["embedContent"])
    assert sorted(ok, key=lg.version, reverse=True)[0] == "models/gemini-3.10-flash"


# ---------------------------------------------------------------- two items in a row without an answer: stop the run
def test_llm_trial_stops_after_two_items_without_answer(tmp_path, monkeypatch):
    import sys
    lt = _load_script("llm_trial")
    ids = ["0021500002_0086", "0021500002_0087", "0021500002_0088", "0021500002_0089"]
    monkeypatch.setattr(lt, "ROOT", tmp_path)
    monkeypatch.setattr(lt, "load_bundle", lambda: None)
    monkeypatch.setattr(lt, "pick", lambda b, n: ids[:n])
    monkeypatch.setattr(lt, "build_facts", lambda b, k, x: poss(possession_id=x))
    monkeypatch.setattr(lt, "load_config", lambda **kw: load_config(**{**kw, "ledger": str(tmp_path / "ledger.jsonl"),
                                                                         "provider": "gemini"}))
    monkeypatch.setattr(lt, "api_key", lambda env: None)
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    e503 = lambda: RateLimited("503 UNAVAILABLE", code=503)
    # item 1 answers after one 503; items 2 and 3 get 503 twice each -> stop before item 4
    fake = Flaky([e503(), None, e503(), e503(), e503(), e503()], [GOOD, GOOD])
    seq = list(fake.errors)
    fake.errors = []

    def generate(system, user):
        fake.requests += 1
        e = seq.pop(0) if seq else None
        if e is not None:
            raise e
        return FakeLLM.generate(fake, system, user)
    fake.generate = generate
    monkeypatch.setattr(client, "make_llm", lambda c, k: fake)
    monkeypatch.setattr(sys, "argv", ["llm_trial.py", "--n", "4"])
    (tmp_path / "outputs/llm").mkdir(parents=True)
    lt.main()
    rep = json.loads((tmp_path / "outputs/llm/trial_4b4f.json").read_text(encoding="utf-8"))
    assert [i["possession_id"] for i in rep["items"]] == ids[:1]
    assert [i["possession_id"] for i in rep["no_answer"]] == ids[1:3]
    assert "liên tiếp" in rep["stopped"] and rep["requests_sent"] == 6 and len(rep["failed_requests"]) == 5


def test_build_llm_cache_stops_after_two_items_without_answer(tmp_path, monkeypatch):
    bl = _load_script("build_llm_cache")
    ids = ["0021500002_0086", "0021500002_0087", "0021500002_0088"]
    monkeypatch.setattr(bl, "load_bundle", lambda: None)
    monkeypatch.setattr(bl, "items", lambda b: [("possession", i) for i in ids])
    monkeypatch.setattr(bl, "build_facts", lambda b, k, x: poss(possession_id=x))
    monkeypatch.setattr(bl, "load_config", lambda **kw: cfg(tmp_path, **kw))
    monkeypatch.setattr(bl, "api_key", lambda env: None)
    monkeypatch.setattr(bl.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    fake = Flaky([RateLimited("503", code=503) for _ in range(6)], [GOOD])
    monkeypatch.setattr(client, "make_llm", lambda c, k: fake)
    assert bl.main([]) == 4
    assert fake.requests == 4 and len(cache.rows(tmp_path / "ledger.jsonl")) == 4


# ---------------------------------------------------------------- Ollama (mocked HTTP, no server needed)
DIGEST = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"


class FakeHTTP:
    """Stands in for urllib.request.urlopen: answers /api/tags and /api/chat, records the requests."""
    def __init__(self, chat=None, digest=DIGEST, error=None):
        self.chat = chat or {"model": "m:7b", "message": {"role": "assistant", "content": GOOD, "thinking": "nghĩ"},
                             "done": True, "done_reason": "stop", "prompt_eval_count": 800, "eval_count": 90}
        self.digest, self.error, self.sent = digest, error, []

    def __call__(self, req, timeout=None):
        import io
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        self.sent.append((req.full_url, req.get_method(), body))
        if req.full_url.endswith("/api/tags"):
            out = {"models": [{"name": "m:7b", "model": "m:7b", "digest": self.digest}]}
        else:
            if self.error:
                raise self.error
            out = self.chat

        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return R(json.dumps(out).encode("utf-8"))


def ocfg(tmp_path, **kw):
    base = dict(provider="ollama", model="m:7b", model_digest=DIGEST[:12])
    return cfg(tmp_path, **{**base, **kw})


def test_ollama_config_block_and_no_key():
    o = load_config(provider="ollama")
    assert o.temperature == 0 and o.seed is not None and o.base_url == "http://localhost:11434"
    assert o.daily_request_limit is None and o.price_input_per_mtok == o.price_output_per_mtok == 0
    assert client.api_key_env(o) is None
    from smartcoach.llm.config import api_key
    assert api_key(None) is None
    assert o.model_id == f"{o.model}@{o.model_digest}"
    g = load_config(provider="gemini")
    assert g.model_id == g.model                                         # gemini: unchanged cache key
    assert o.num_gpu == 0 and o.num_ctx == 4096 and o.think is False and o.timeout_s == 300
    assert o.keep_alive == "30m" and o.max_retries_per_item == 1
    assert set(o.candidates) == {"qwen3:8b", "qwen3:14b"} and all(len(v) == 64 for v in o.candidates.values())


def test_ollama_needs_model_and_digest(tmp_path):
    for kw in ({"model": ""}, {"model_digest": ""}):
        with pytest.raises(client.ModelNotSet):
            client.OllamaLLM(ocfg(tmp_path, **kw), urlopen=FakeHTTP())


def test_ollama_digest_must_match_the_local_model(tmp_path):
    client.OllamaLLM(ocfg(tmp_path), urlopen=FakeHTTP())
    client.OllamaLLM(ocfg(tmp_path, model_digest="sha256:" + DIGEST), urlopen=FakeHTTP())
    with pytest.raises(client.ModelDigestMismatch):
        client.OllamaLLM(ocfg(tmp_path), urlopen=FakeHTTP(digest="ff" + DIGEST[2:]))
    with pytest.raises(client.ModelDigestMismatch):                    # too short to identify a model
        client.OllamaLLM(ocfg(tmp_path, model_digest=DIGEST[:6]), urlopen=FakeHTTP())
    with pytest.raises(client.ModelNotSet):
        client.OllamaLLM(ocfg(tmp_path, model="other:1b"), urlopen=FakeHTTP())


def test_ollama_request_has_temperature_0_and_fixed_seed_and_parses_the_reply(tmp_path):
    http = FakeHTTP()
    llm = client.OllamaLLM(ocfg(tmp_path, seed=42, think=None), urlopen=http)
    r = llm.generate("sys", "user")
    url, method, body = http.sent[-1]
    assert url == "http://localhost:11434/api/chat" and method == "POST"
    assert body["options"]["temperature"] == 0 and body["options"]["seed"] == 42 and body["stream"] is False
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]
    assert "think" not in body                                           # think: null -> model default
    assert r.text == GOOD and r.stop_reason == "stop" and r.refusal is None   # thinking field never shown
    assert (r.input_tokens, r.output_tokens) == (800, 90) and r.model == f"m:7b@{DIGEST[:12]}"
    p = client.OllamaLLM(ocfg(tmp_path), urlopen=http).payload("s", "u")   # config defaults (D45)
    assert p["think"] is False and p["keep_alive"] == "30m"
    assert p["options"]["num_gpu"] == 0 and p["options"]["num_ctx"] == 4096 and p["options"]["seed"] == 42
    empty = client.OllamaLLM(ocfg(tmp_path), urlopen=FakeHTTP(chat={"message": {"content": " "}, "done": True,
                                                                    "done_reason": "stop"}))
    assert empty.generate("s", "u").refusal == "empty (stop)"


def test_ollama_end_to_end_cache_key_has_the_digest_and_only_timeouts_are_retried(tmp_path):
    import urllib.error
    c = ocfg(tmp_path)
    http = FakeHTTP()
    out = client.explain(poss(), c, make_llm=lambda: client.OllamaLLM(c, urlopen=http), sleep=lambda s: None)
    assert out["source"] == "LLM" and out["model_digest"] == DIGEST[:12] and out["seed"] == c.seed
    assert out["key"] == cache_key(poss(), PROMPT_SHA256, "ollama", f"m:7b@{DIGEST[:12]}")
    other = ocfg(tmp_path, model_digest="ff" + DIGEST[2:12])
    assert cache_key(poss(), PROMPT_SHA256, "ollama", other.model_id) != out["key"]
    # HTTP 500/503 from the local server: the server answered, so no retry; the request is in the ledger
    err = urllib.error.HTTPError("http://localhost:11434/api/chat", 503, "busy", {}, None)
    http = FakeHTTP(error=err)
    with pytest.raises(urllib.error.HTTPError):
        client.explain(poss(possession_id="0021500002_0087"), c, make_llm=lambda: client.OllamaLLM(c, urlopen=http),
                       sleep=lambda s: None)
    assert [r["http_status"] for r in cache.rows(c.ledger)[-1:]] == [503] and len(http.sent) == 2   # tags + 1 chat
    # timeout and connection errors: one retry per item, then NoAnswer; both requests are in the ledger
    for e in (TimeoutError("timed out"), urllib.error.URLError(ConnectionRefusedError(10061, "refused"))):
        http = FakeHTTP(error=e)
        n = len(cache.rows(c.ledger))
        with pytest.raises(client.NoAnswer):
            client.explain(poss(possession_id="0021500002_0088"), c,
                           make_llm=lambda: client.OllamaLLM(c, urlopen=http), sleep=lambda s: None)
        rows = cache.rows(c.ledger)[n:]
        assert len(rows) == 2 and all(r["error"] and r["duration_s"] is not None for r in rows)


def test_make_llm_builds_ollama_without_a_key(tmp_path, monkeypatch):
    monkeypatch.setattr(client.urllib.request, "urlopen", FakeHTTP())
    assert isinstance(client.make_llm(ocfg(tmp_path), None), client.OllamaLLM)


# ---------------------------------------------------------------- D45: Ollama on this machine
def test_validator_rejects_think_tags():
    for bad in ("<think>nghĩ</think>" + GOOD, GOOD + " </think>", "<THINK >" + GOOD):
        r = validate(bad, poss())
        assert not r.ok and any("<think>" in e for e in r.errors), bad
    assert validate(GOOD, poss()).ok


def test_ollama_think_tag_in_the_answer_fails_the_validator(tmp_path):
    c = ocfg(tmp_path)
    chat = {"model": "m:7b", "message": {"content": "<think>x</think>" + GOOD}, "done": True, "done_reason": "stop",
            "prompt_eval_count": 1, "eval_count": 1}
    out = client.explain(poss(), c, make_llm=lambda: client.OllamaLLM(c, urlopen=FakeHTTP(chat=chat)))
    assert out["source"] == "mẫu" and len(out["attempts"]) == 2
    assert all(any("<think>" in e for e in a["validator"]["errors"]) for a in out["attempts"])


def test_ollama_has_no_daily_limit_and_the_ledger_has_seconds(tmp_path):
    c = ocfg(tmp_path)
    assert c.daily_request_limit is None
    ticks = iter([10.0, 12.5, 20.0, 21.0, 30.0, 34.0])
    for i in range(3):
        client.explain(poss(possession_id=f"0021500002_008{i}"), c,
                       make_llm=lambda: client.OllamaLLM(c, urlopen=FakeHTTP()), timer=lambda: next(ticks))
    rows = cache.rows(c.ledger)
    assert [r["duration_s"] for r in rows] == [2.5, 1.0, 4.0] and all(r["provider"] == "ollama" for r in rows)
    from smartcoach.llm import local
    assert local.median_duration_s(c) == 2.5
    assert local.median_duration_s(ocfg(tmp_path, model_digest="ff" + DIGEST[2:12])) is None   # other model


def test_with_candidate_picks_name_and_digest():
    from smartcoach.llm.config import with_candidate
    o = load_config()
    a = with_candidate(o, "qwen3:8b")
    assert a.model == "qwen3:8b" and a.model_digest == o.candidates["qwen3:8b"]
    assert a.model_id == f"qwen3:8b@{o.candidates['qwen3:8b']}"
    with pytest.raises(ValueError):
        with_candidate(o, "llama:70b")


def test_local_status_ready_down_and_cached(tmp_path):
    import urllib.error

    from smartcoach.llm import local
    local.clear()
    c = ocfg(tmp_path)
    assert local.status(c, urlopen=FakeHTTP()) == local.Status(True, "m:7b")
    local.clear()
    assert not local.status(c, urlopen=FakeHTTP(digest="ff" + DIGEST[2:])).ready       # another build of the model
    local.clear()

    def down(req, timeout=None):
        assert timeout == 1.0 and req.full_url.endswith("/api/tags")
        raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
    assert local.status(c, urlopen=down) == local.Status(False)
    # kept 30 s: a second probe inside the window does not call the server
    local.clear()
    t = [100.0]
    http = FakeHTTP()
    local.status(c, urlopen=http, clock=lambda: t[0])
    t[0] = 129.0
    local.status(c, urlopen=http, clock=lambda: t[0])
    assert len(http.sent) == 1
    t[0] = 131.0
    local.status(c, urlopen=http, clock=lambda: t[0])
    assert len(http.sent) == 2
    assert local.status(ocfg(tmp_path, model=""), urlopen=lambda *a, **k: pytest.fail("probed")) == local.Status(False)
    local.clear()


def test_live_generation_never_touches_the_locked_cache(tmp_path, monkeypatch):
    from smartcoach.dashboard import text as t
    from smartcoach.dashboard import ui
    c = ocfg(tmp_path)
    locked = client.explain(poss(), c, make_llm=lambda: FakeLLM([GOOD]))              # the locked cache entry
    before = {p.name: p.read_bytes() for p in (tmp_path / "cache").glob("*")}
    monkeypatch.setattr("smartcoach.llm.config.ROOT", tmp_path)
    lc = ui.live_config(c)
    assert lc.cache_dir == tmp_path / "outputs/llm/live" and not lc.cache_only
    other = GOOD.replace("7:41", "7:42")
    assert other != GOOD
    live = client.explain(poss(), lc, make_llm=lambda: FakeLLM([other]), read_cache=False)
    assert live["source"] == "LLM" and live["part"] == other and live["key"] == locked["key"]
    assert {p.name: p.read_bytes() for p in (tmp_path / "cache").glob("*")} == before
    assert (tmp_path / "outputs/llm/live" / f"{locked['key']}.json").exists()
    # read_cache=False: a second click calls the model again
    again = client.explain(poss(), lc, make_llm=lambda: FakeLLM([GOOD]), read_cache=False)
    assert again["part"] == GOOD
    caps = ui.llm_captions({**live, "live": True})
    assert t.LLM_SOURCE.format(source=t.SOURCE_LIVE) in caps and t.LLM_AI_NOTE in caps


@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
def test_live_button_click_writes_live_dir_only(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import smartcoach.llm.config as llm_config
    from smartcoach.dashboard.view import _load
    from smartcoach.llm import local

    d = tmp_path / "bundle"
    d.mkdir()
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(d))
    monkeypatch.setattr(llm_config, "ROOT", tmp_path)
    real = llm_config.load_config
    patched = lambda **kw: real(**{**kw, "cache_dir": str(tmp_path / "locked"), "ledger": str(tmp_path / "l.jsonl"),
                                   "cache_only": False, "provider": "ollama", "model": "m:7b",
                                   "model_digest": DIGEST[:12]})
    monkeypatch.setattr(llm_config, "load_config", patched)
    monkeypatch.setattr(local, "status", lambda c, **k: local.Status(True, "m:7b"))
    _load.cache_clear()
    from smartcoach.dashboard.view import load_bundle
    f = build_facts(load_bundle(), "overview", "overview")
    answer = template(f)                                                 # passes the validator on these facts
    monkeypatch.setattr(client, "make_llm", lambda c, k: FakeLLM([answer]))
    at = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    assert not any("Nguồn: AI (trực tiếp)" in str(c.value) for c in at.caption)
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any(answer == str(m.value) for m in at.markdown)
    assert any("Nguồn: AI (trực tiếp)" in str(c.value) for c in at.caption)
    assert not at.button[0].disabled                                     # unlocked again after generating
    assert not (tmp_path / "locked").exists() and len(list((tmp_path / "outputs/llm/live").glob("*.json"))) == 1
    _load.cache_clear()


# ---------------------------------------------------------------- D45 rev.: levels, 3-part text, 4 new checks
def test_level_thresholds_and_boundaries_are_deterministic():
    import numpy as np
    import pandas as pd

    from smartcoach.dashboard.view import level_of
    df = pd.DataFrame({"x": np.arange(1, 10, dtype=float), "y": [5.0] * 9})
    t = bd.feature_level_thresholds(df, ["x", "y"])
    assert t == bd.feature_level_thresholds(df.sample(frac=1, random_state=0), ["x", "y"])   # order-free
    assert t["x"] == pytest.approx([11 / 3, 19 / 3]) and t["y"] == [5.0, 5.0]
    lo, hi = t["x"]
    assert [level_of(v, t["x"]) for v in (1, lo, lo + 1e-9, hi, hi + 1e-9, 9)] == \
        ["thấp", "thấp", "trung bình", "trung bình", "cao", "cao"]
    assert level_of(5.0, t["y"]) == "thấp" and level_of(5.1, t["y"]) == "cao"           # ties go to the lower level


@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
def test_bundle_manifest_has_the_set_a_tertiles(tmp_path):
    import numpy as np
    import pandas as pd
    d = tmp_path / "bundle"
    d.mkdir()
    m = bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"}).manifest
    lv = m["feature_levels"]
    p = bd.BundlePaths()
    fa = pd.read_parquet(p.p(p.shap_dir) / "features_a.parquet")
    assert lv["set"] == "a" and lv["n"] == len(fa) and len(lv["thresholds"]) == 21
    for f, (q1, q2) in lv["thresholds"].items():
        assert [q1, q2] == [float(x) for x in np.quantile(fa[f].to_numpy(dtype=np.float64), [1 / 3, 2 / 3])]
    assert json.loads((d / "manifest.json").read_text(encoding="utf-8"))["feature_levels"] == lv


CAV_PNR = ("Precision lớp pick-and-roll của M4 trên nhãn người thấp (0,383): nhiều pha motion offense bị phân loại "
           "thành pick-and-roll.")
CAV_ISO = "Isolation là lớp yếu nhất trên nhãn người."


def test_compose_caveat_is_copied_with_the_prefix():
    """D46: the class caveat is part (c), written by code: verbatim after "Lưu ý: ", with every required token."""
    pnr = poss(pred_class="pick-and-roll", class_caveat=CAV_PNR, caveat_required=["0,383"],
               prob={**poss().prob, "pick-and-roll": "0,19"})
    t = compose(pnr, FEAT2)
    assert t.endswith(" Lưu ý: " + CAV_PNR) and "0,383" in t
    iso = poss(pred_class="isolation", class_caveat=CAV_ISO, caveat_required=["yếu nhất"],
               prob={**poss().prob, "isolation": "0,00"})
    t = compose(iso, FEAT2)
    assert t.endswith(" Lưu ý: " + CAV_ISO) and all(x in t for x in iso.caveat_required)
    assert "Lưu ý" not in compose(poss(), FEAT2) and compose(poss(), FEAT2).endswith("(đóng góp SHAP −0,56).")


def test_compose_part_a_and_rule_sentence():
    t = compose(poss(weak_rule_empty=True), FEAT2)
    assert t.startswith("Pha này được model phân loại là fast break, với xác suất 0,38. Luật gán nhãn tự động "
                        "không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model. Đặc trưng A ở mức cao")
    t = compose(poss(), FEAT2)
    assert t.startswith("Pha này được model phân loại là fast break, với xác suất 0,38. Đặc trưng A") and "uật" not in t


def test_validator_no_longer_checks_caveat_or_rule_in_part_b():
    """(b) is validated alone: the caveat and the rule sentence are not its job (and their words are banned)."""
    iso = poss(pred_class="isolation", class_caveat=CAV_ISO, caveat_required=["yếu nhất"], weak_rule_empty=True)
    assert validate(FEAT2, iso).ok, validate(FEAT2, iso).errors
    for w in ("cảnh báo", "Lưu ý", "xác suất", "luật"):
        r = validate(FEAT2 + f" Có {w} ở đây.", iso)
        assert not r.ok and any("câu đầu/câu cuối" in e for e in r.errors), (w, r.errors)


def test_payload_drops_the_fields_written_by_code():
    f = poss(class_caveat=CAV_ISO, caveat_required=["yếu nhất"], weak_rule_empty=True)
    sent = json.loads(payload_json(f))
    assert not {"weak_rule_empty", "class_caveat", "caveat_required"} & set(sent)
    assert {"pred_class", "prob", "top_features", "shap_note"} <= set(sent)
    m = user_message(f)
    assert "yếu nhất" not in m and "weak_rule_empty" not in m and payload_json(f) in m
    assert json.loads(payload_json(ctxf())) == json.loads(facts_json(ctxf()))      # (ii), (iii): unchanged


def test_part_b_limits_80_words_3_features_whole_text_120():
    long_b = FEAT2 + " Đặc trưng C ở mức trung bình (84 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,49)."         + " Thêm" * 40
    r = validate(long_b, poss())
    assert not r.ok and any("phần đặc trưng quá dài" in e for e in r.errors), r.errors
    f4 = poss(top_features=[*poss().top_features,
                            _feat("Đặc trưng D", "3", "lần", "+0,20", "cao")])
    four = FEAT2 + (" Đặc trưng C ở mức trung bình (84 ft) và Đặc trưng D ở mức cao (3 lần) đều làm tăng khả năng "
                    "model chọn lớp này (đóng góp SHAP lần lượt +0,49 và +0,20).")
    r = validate(four, f4)
    assert not r.ok and any("tối đa 3" in e for e in r.errors), r.errors
    assert validate(four.split(" và Đặc trưng D")[0] + " làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,49).",
                    f4).ok
    # (b) under 80 words but (a) + (b) + (c) over 120
    big = poss(weak_rule_empty=True, class_caveat=CAV_PNR + " " + "x " * 40, pred_class="pick-and-roll",
               prob={**poss().prob, "pick-and-roll": "0,19"})
    r = validate(FEAT2, big)
    assert not r.ok and any("câu ghép quá dài" in e for e in r.errors), r.errors


def test_cache_key_changes_with_one_character_of_the_prompt():
    from smartcoach.llm import prompt as pr
    assert pr.PROMPT_SHA256 == pr.prompt_sha256() and len(pr.PROMPT_SHA256) == 64
    flipped = pr.SYSTEM_V1.replace("Tối đa 120 từ", "Tối đa 121 từ")
    assert flipped != pr.SYSTEM_V1 and pr.prompt_sha256(flipped) != pr.PROMPT_SHA256
    task = {**pr.TASK, "possession": pr.TASK["possession"] + " "}
    assert pr.prompt_sha256(task=task) != pr.PROMPT_SHA256
    k = lambda h: cache_key(poss(), h, "ollama", "m@d")
    assert k(pr.prompt_sha256(flipped)) != k(pr.PROMPT_SHA256)


def test_explain_misses_a_cache_written_under_another_prompt(tmp_path, monkeypatch):
    c = ocfg(tmp_path, prompt_sha256=None)      # no frozen hash: the guard tested below would stop the call
    client.explain(poss(), c, make_llm=lambda: FakeLLM([GOOD]))
    monkeypatch.setattr(client, "PROMPT_SHA256", "0" * 64)                  # the prompt text changed
    fake = FakeLLM([GOOD])
    out = client.explain(poss(), c, make_llm=lambda: fake)
    assert out["shown_source"] == "LLM" and len(fake.calls) == 1


@pytest.mark.parametrize("bad", [
    "Pha này được model phân loại là **fast break** (xác suất 0,38).",
    "Pha này được model phân loại là __fast break__ (xác suất 0,38).",
    "# Giải thích\nPha này được model phân loại là fast break (xác suất 0,38).",
    "Pha này được model phân loại là fast break (xác suất 0,38).\n- Đặc trưng A ở mức cao (59 ft).",
    "Pha này được model phân loại là fast break (xác suất 0,38).\n  * Đặc trưng A ở mức cao (59 ft).",
    "Pha này được model phân loại là fast break (xác suất 0,38).\n• Đặc trưng A ở mức cao (59 ft).",
])
def test_check_markdown_rejected(bad):
    r = validate(bad, poss())
    assert not r.ok and any("markdown" in e for e in r.errors), r.errors


def test_check_markdown_allows_plain_prose_with_hyphens_and_minus():
    ok = ("Pha này được model phân loại là fast break (xác suất 0,38). Đặc trưng B ở mức thấp (6,1 ft) làm giảm "
          "khả năng model chọn fast break (đóng góp SHAP −0,56); chỉ số pick-and-roll - một lớp khác - không nêu.")
    r = validate(ok, poss(prob={**poss().prob}))
    assert not any("markdown" in e for e in r.errors), r.errors


@pytest.mark.parametrize("bad", [
    "Đặc trưng A ở mức cao (59 ft) làm tăng khả năng (đóng góp SHAP +0,90 ft).",
    "Đặc trưng B (−0,56 ft) làm giảm khả năng model chọn fast break.",
    "Đặc trưng C đóng góp 0,49ft.",
    "Đặc trưng A đóng góp +0,90 lần.",
    "Đặc trưng A đóng góp +0,90 ft/s.",
])
def test_check_unit_after_shap_rejected(bad):
    r = validate("Pha này được model phân loại là fast break (xác suất 0,38). " + bad, poss())
    assert not r.ok and any("đơn vị gắn vào SHAP" in e for e in r.errors), r.errors


def test_check_unit_after_feature_value_passes():
    ok = FEAT2.strip()
    assert validate(ok, poss()).ok, validate(ok, poss()).errors
    # the printed value of a feature that happens to equal a SHAP keeps its own unit
    f = poss(top_features=[*poss().top_features[:2],
                           poss().top_features[2].model_copy(update={"value": "0,90", "unit": "ft"})])
    assert validate(FEAT2.strip() + " Đặc trưng C (0,90 ft).",
                    f).ok
    assert not validate(FEAT2.strip() + " Đặc trưng C (0,90 lần).",
                        f).ok


def test_template_has_the_three_parts():
    t = template(poss(weak_rule_empty=True, pred_class="isolation", class_caveat=CAV_ISO, caveat_required=["yếu nhất"],
                      prob={**poss().prob, "isolation": "0,00"}))
    assert t.startswith("Pha này được model phân loại là isolation, với xác suất 0,00. Luật gán nhãn tự động")
    assert "Đặc trưng A ở mức cao (59 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,90)." in t
    assert "Đặc trưng B ở mức thấp (6,1 ft) làm giảm khả năng model chọn lớp này (đóng góp SHAP −0,56)." in t
    assert ") (" not in t
    assert t.endswith(CAV_ISO) and "**" not in t and "đầu ra của model" not in t and "đẩy" not in t


def test_system_prompt_asks_only_for_the_features_and_keeps_the_old_rules():
    """D46: (a) and (c) are written by code, so the prompt has no instruction about them any more."""
    for s in ("bạn chỉ viết phần đặc trưng", "tối đa 80 từ", "(đóng góp SHAP <±x>)",
              "Đơn vị chỉ đi với giá trị đặc trưng, không bao giờ đi với SHAP", "không markdown",
              "không gạch đầu dòng", "không in đậm", "\"đầu ra của model\"", "Tối đa 120 từ",
              "Chỉ dùng thông tin và con số có trong khối FACTS",
              "không viết các chữ \"xác suất\", \"luật\", \"cảnh báo\", \"lưu ý\""):
        assert s in SYSTEM_V1, s
    for gone in ("(a)", "(c)", "class_caveat", "weak_rule_empty", "Nếu FACTS có cảnh báo lớp",
                 "luật gán nhãn tự động không đưa ra nhãn"):
        assert gone not in SYSTEM_V1, gone


# ---------------------------------------------------------------- D46: last fixes before the freeze
def _feat(name, value, unit, shap, level):
    return Feature(name=name, vi_desc="mô tả", value=value, unit=unit, shap=shap,
                   direction="làm tăng" if shap.startswith("+") else "làm giảm", level=level, group="circular14")


PROB_R2 = {"ambiguous (không xác định)": "0,28", "fast break": "0,69", "isolation": "0,00", "motion offense": "0,01",
           "pick-and-roll": "0,01"}
# round 2 (trial_4b4f_qwen3_8b.json), phase 1 and phase 4: facts and the text qwen3:8b wrote
R2_P1 = PossessionFacts(
    possession_id="0021500491_0195", pred_class="fast break", prob=PROB_R2, weak_rule_empty=True, shap_note="x",
    top_features=[_feat("Tốc độ bóng trung bình", "16,1", "ft/s", "+1,18", "cao"),
                  _feat("Tốc độ trung bình của người gần bóng", "12,0", "ft/s", "+0,75", "cao"),
                  _feat("Tốc độ lớn nhất của người gần bóng", "18,3", "ft/s", "+0,57", "cao"),
                  _feat("Độ dao động diện tích đội hình tấn công", "104", "ft²", "+0,51", "thấp"),
                  _feat("Khoảng cách tới hậu vệ gần nhất (trung bình)", "9,9", "ft", "+0,28", "cao")])
# D46: only part (b) is validated, so the round-2 texts start at the first feature
R2_P1_TEXT = (
    "Tốc độ bóng trung bình ở mức cao (16,1 ft/s) làm tăng khả năng model chọn fast "
    "break (đóng góp SHAP +1,18). Tốc độ trung bình của người gần bóng ở mức cao (12,0 ft/s) làm tăng khả năng model "
    "chọn fast break (đóng góp SHAP +0,75). Độ dao động diện tích đội hình tấn công ở mức thấp (104 ft²) làm tăng khả "
    "năng model chọn fast break (đóng góp SHAP +0,51).")
R2_P4 = PossessionFacts(
    possession_id="0021500498_0169", pred_class="isolation",
    prob={**PROB_R2, "fast break": "0,00", "isolation": "0,68", "motion offense": "0,00", "pick-and-roll": "0,04"},
    weak_rule_empty=True, shap_note="x", class_caveat=CAV_ISO, caveat_required=["yếu nhất"],
    top_features=[_feat("Tốc độ bóng trung bình", "7,7", "ft/s", "+1,28", "thấp"),
                  _feat("Tốc độ trung bình của người gần bóng", "3,3", "ft/s", "+1,01", "thấp"),
                  _feat("Quãng dịch chuyển dọc sân của bóng", "38", "ft", "+0,89", "thấp"),
                  _feat("Số lần đổi người gần bóng", "2", "lần", "+0,69", "thấp"),
                  _feat("Độ dao động tốc độ người gần bóng", "2,5", "ft/s", "+0,34", "thấp")])
R2_P4_TEXT = (
    "Tốc độ bóng trung bình ở mức thấp (7,7 ft/s) làm tăng khả năng model chọn isolation "
    "(đóng góp SHAP +1,28). Tốc độ trung bình của người gần bóng ở mức thấp (3,3 ft/s) làm tăng khả năng model chọn "
    "isolation (đóng góp SHAP +1,01). Quãng dịch chuyển dọc sân của bóng ở mức thấp (38 ft) làm tăng khả năng model "
    "chọn isolation (đóng góp SHAP +0,89). Class caveat: Isolation là lớp yếu nhất trên nhãn người.")


def test_d46_round2_phase1_fails_rank4_without_rank3():
    r = validate(R2_P1_TEXT, R2_P1)
    assert not r.ok and any("hạng 4–5" in e and "Tốc độ lớn nhất của người gần bóng" in e for e in r.errors), r.errors
    ok = R2_P1_TEXT.replace("Độ dao động diện tích đội hình tấn công ở mức thấp (104 ft²)",
                            "Tốc độ lớn nhất của người gần bóng ở mức cao (18,3 ft/s)").replace("+0,51", "+0,57")
    assert validate(ok, R2_P1).ok, validate(ok, R2_P1).errors
    # 4 and 5 after 3 are fine; 3 alone after the first two is fine
    from smartcoach.llm.validator import feature_order_errors
    assert feature_order_errors(ok + " Độ dao động diện tích đội hình tấn công ở mức thấp.", R2_P1) == []


def test_d46_top_two_features_required_case_insensitive():
    only_a = FEAT2.split(". Đặc trưng B")[0].strip() + "."
    r = validate(only_a, poss())
    assert not r.ok and any("Đặc trưng B" in e and "lớn nhất" in e for e in r.errors), r.errors
    assert validate(FEAT2.lower(), poss()).ok


def test_d46_round2_phase4_fails_on_a_field_name():
    r = validate(R2_P4_TEXT, R2_P4)
    assert not r.ok and any("tên trường" in e and "class caveat" in e for e in r.errors), r.errors
    assert validate(R2_P4_TEXT.replace("Class caveat: Isolation", "Isolation"), R2_P4).ok


@pytest.mark.parametrize("field", ["class caveat", "CLASS_CAVEAT", "Caveat", "weak_rule_empty", "shap_note",
                                   "top_features", "Facts", "level", "pred_class"])
def test_d46_field_names_rejected(field):
    r = validate(GOOD + f" Theo {field}, không có gì thêm.", poss())
    assert not r.ok and any("tên trường" in e for e in r.errors), r.errors


def test_d46_direction_per_sentence():
    base = ""
    wrong = (" Đặc trưng A ở mức cao (59 ft) làm giảm khả năng model chọn lớp này (đóng góp SHAP +0,90). Đặc trưng B "
             "ở mức thấp (6,1 ft) làm giảm khả năng model chọn lớp này (đóng góp SHAP −0,56).")
    r = validate(base + wrong, poss())
    assert not r.ok and any("SHAP dương" in e for e in r.errors), r.errors
    r = validate(base + FEAT2.replace("làm giảm", "làm tăng"), poss())
    assert not r.ok and any("SHAP âm" in e for e in r.errors), r.errors
    # two SHAP of different signs in one sentence fail even with both verbs
    mixed = (" Đặc trưng A ở mức cao (59 ft) làm tăng và đặc trưng B ở mức thấp (6,1 ft) làm giảm khả năng model chọn "
             "lớp này (đóng góp SHAP lần lượt +0,90 và −0,56).")
    r = validate(base + mixed, poss())
    assert not r.ok and any("hai SHAP khác dấu" in e for e in r.errors), r.errors
    # 1c: the combined sentence with two SHAP of the same sign passes
    same = poss(top_features=[*poss().top_features[:1],
                              poss().top_features[1].model_copy(update={"shap": "+0,56", "direction": "làm tăng"}),
                              poss().top_features[2]])
    both = (" Đặc trưng A ở mức cao (59 ft) và Đặc trưng B ở mức thấp (6,1 ft) đều làm tăng khả năng model chọn lớp "
            "này (đóng góp SHAP lần lượt +0,90 và +0,56).")
    assert validate(base + both, same).ok, validate(base + both, same).errors


def test_d46_direction_ignores_a_probability_equal_to_a_shap():
    f = poss(prob={**poss().prob, "fast break": "0,90"})
    # an unsigned 0,90 that is not after "SHAP" is the probability, not a SHAP: no direction check on its sentence
    assert validate(FEAT2 + " Model chọn lớp này ở mức 0,90.", f).ok, validate(FEAT2 + " Model chọn lớp này ở mức 0,90.", f).errors


def test_d46_nested_parentheses_rejected():
    r = validate("Pha này được model phân loại là ambiguous (không xác định) (xác suất 0,37)." + FEAT2,
                 poss(pred_class="ambiguous (không xác định)"))
    assert not r.ok and any("ngoặc lồng" in e for e in r.errors), r.errors


def test_d46_template_has_no_nested_parentheses_for_ambiguous():
    f = poss(pred_class="ambiguous (không xác định)",
             top_features=[x.model_copy(update={"name": x.name + " (trung bình)"}) for x in poss().top_features])
    t = template(f)
    assert ") (" not in t and t.startswith("Pha này được model phân loại là ambiguous (không xác định), với xác suất")
    assert validate(template_part(f), f).ok, validate(template_part(f), f).errors


def test_d46_system_prompt_lines():
    for s in ("model chọn lớp này (đóng góp SHAP <±x>)", "đều làm tăng khả năng model chọn lớp này (đóng góp SHAP lần "
              "lượt +x và +y)", "Không đặt hai SHAP khác dấu trong cùng một câu",
              "Không viết tên trường của FACTS", "không đặt hai cặp ngoặc liền nhau"):
        assert s in SYSTEM_V1, s


@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
def test_possession_page_shows_exactly_the_payload_and_the_composed_note(tmp_path, monkeypatch):
    """D46: under the possession box, the data shown is what was sent to the LLM (no caveat, no rule flag), and the
    page says the first and last sentences are written by the system."""
    from streamlit.testing.v1 import AppTest

    import smartcoach.llm.config as llm_config
    from smartcoach.dashboard import text as t
    from smartcoach.dashboard.view import _load, load_bundle

    d = tmp_path / "bundle"
    d.mkdir()
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(d))
    real = llm_config.load_config
    monkeypatch.setattr(llm_config, "load_config", lambda **kw: real(cache_dir=str(tmp_path / "c"),
                                                                     ledger=str(tmp_path / "l.jsonl"),
                                                                     cache_only=True))
    monkeypatch.setattr(client, "make_llm", lambda *a, **k: pytest.fail("client created"))
    _load.cache_clear()
    at = AppTest.from_file(str(ROOT / "app/pages/1_Possession.py"), default_timeout=120).run()
    assert not at.exception
    shown = [e for e in at.expander if e.label == t.LLM_FACTS_EXPANDER]
    assert len(shown) == 1
    code = shown[0].code[0].value
    sent = json.loads(code)
    assert sent["kind"] == "possession"
    f = build_facts(load_bundle(), "possession", sent["possession_id"])
    assert code == payload_json(f) and not {"weak_rule_empty", "class_caveat", "caveat_required"} & set(sent)
    assert any(t.LLM_COMPOSED_NOTE == str(c.value) for c in at.caption)
    assert any(template(f) == str(m.value) for m in at.markdown)
    _load.cache_clear()


def test_frozen_prompt_sha256_in_config_matches_the_code():
    """D46: prompt v1 frozen on 08/12/2026; changing the prompt text breaks this test (then: D-log, new version)."""
    from smartcoach.llm import prompt as pr
    c = load_config()
    assert c.prompt_version == pr.PROMPT_VERSION == "v1"
    assert c.prompt_sha256 == pr.PROMPT_SHA256 == pr.prompt_sha256()


def test_client_refuses_to_call_with_a_prompt_that_differs_from_the_frozen_hash(tmp_path):
    c = ocfg(tmp_path, prompt_sha256="0" * 64)
    with pytest.raises(AssertionError, match="prompt_sha256"):
        client.explain(poss(), c, make_llm=lambda: FakeLLM([GOOD]))


def test_prereg_matches_the_frozen_config():
    import yaml
    from smartcoach.llm import prompt as pr
    p = yaml.safe_load((ROOT / "configs/llm_eval_prereg.yaml").read_text(encoding="utf-8"))
    c = load_config()
    fz = p["frozen"]
    assert fz["prompt_sha256"] == c.prompt_sha256 == pr.PROMPT_SHA256 and fz["prompt_version"] == c.prompt_version
    assert (fz["provider"], fz["model"], fz["model_digest"]) == (c.provider, c.model, c.model_digest)
    h = p["human_rating"]
    assert h["n"] == len(h["sample"]) == len(set(h["sample"])) == 30
    assert not set(h["sample"]) & set(p["items"]["tuning_items"]) and len(p["items"]["tuning_items"]) == 5


@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
def test_prereg_sample_follows_the_rule():
    import hashlib

    import yaml

    from smartcoach.dashboard.view import load_bundle
    p = yaml.safe_load((ROOT / "configs/llm_eval_prereg.yaml").read_text(encoding="utf-8"))
    b = load_bundle()
    demo = list(b.possessions.loc[b.possessions["in_demo"], "possession_id"])
    tuned = p["items"]["tuning_items"]
    assert len(demo) == 40 and set(tuned) <= set(demo)
    pool = sorted((x for x in demo if x not in tuned),
                  key=lambda x: hashlib.sha256((x + "llm-eval-v1").encode()).hexdigest())
    assert p["human_rating"]["sample"] == pool[:30]


def test_cache_entry_of_another_prompt_or_digest_is_ignored_and_listed(tmp_path):
    c = ocfg(tmp_path)
    out = client.explain(poss(), c, make_llm=lambda: FakeLLM([GOOD]))
    assert client.stale_entries(c) == []
    p = Path(c.cache_dir) / f"{out['key']}.json"
    e = json.loads(p.read_text(encoding="utf-8"))
    for bad in ({"prompt_sha256": "0" * 64}, {"model_digest": "f" * 64}):
        p.write_text(json.dumps({**e, **bad}), encoding="utf-8")
        assert client.stale_entries(c) == [p.name]
        again = client.explain(poss(), ocfg(tmp_path, cache_only=True))
        assert again["shown_source"] == "mẫu"                    # treated as not cached
    p.write_text(json.dumps(e), encoding="utf-8")
    assert client.explain(poss(), ocfg(tmp_path, cache_only=True))["shown_source"] == "cache"


def test_d48_context_cells_always_show_the_template_never_the_ai(tmp_path):
    """D48: the cached AI text of C1/C2 contradicted the facts; context cells never call the LLM or read the cache."""
    from smartcoach.dashboard import text as t
    from smartcoach.dashboard import ui
    c = ocfg(tmp_path)
    f = ctxf()
    cache.write(c.cache_dir, client.key_for(f, c), {"text": "AI: motion offense +7,68", "source": "LLM", "attempts": [{}],
                                                    "refused": False, "validator": {"ok": True, "errors": []},
                                                    "prompt_sha256": PROMPT_SHA256, "provider": c.provider,
                                                    "model": c.model, "model_digest": c.model_digest})
    out = client.explain(f, c, make_llm=lambda: pytest.fail("LLM called for a context cell"))
    assert out["source"] == "mẫu" and out["fixed_template"] and out["text"] == template(f)
    assert "−7,68" in out["text"] and "+7,68" not in out["text"] and out["validator"]["ok"]
    assert ui.llm_captions(out) == [t.LLM_SOURCE.format(source="mẫu"), t.LLM_FIXED_TEMPLATE_NOTE]
    # possession and overview still use the AI / cache
    assert client.explain(poss(), c, make_llm=lambda: FakeLLM([GOOD]))["source"] == "LLM"
