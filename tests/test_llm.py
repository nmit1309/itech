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
                                  build_facts, cache_key, facts_json)
from smartcoach.llm.prompt import PROMPT_VERSION, SYSTEM_V1, user_message
from smartcoach.llm.templates import template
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
    feats = [Feature(name=f"Đặc trưng {c}", vi_desc="mô tả", value=v, unit="ft", shap=s, direction=d,
                     group="circular14")
             for c, v, s, d in [("A", "59", "+0,90", "đẩy lên"), ("B", "6,1", "−0,56", "đẩy xuống"),
                                ("C", "84", "+0,49", "đẩy lên")]]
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


GOOD = ("Pha 0021500002_0086 (đồng hồ 7:41) được model phân loại là fast break với xác suất 0,38. "
        "Đặc trưng A bằng 59 ft đẩy đầu ra lên (SHAP +0,90); đặc trưng B 6,1 ft kéo xuống (−0,56).")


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
    ("Pha này là fast break với xác suất 0,38.", "model phân loại"),
    ("Pha được model phân loại là fast break. " + "từ " * 120, "quá dài"),
])
def test_validator_rejects(bad, why):
    r = validate(bad, poss())
    assert not r.ok and any(why in e for e in r.errors), r.errors


def test_exempt_3_and_5_only_next_to_seed_or_lop():
    assert validate("Pha được model phân loại là fast break (trung bình 3 seed, 5 lớp).", poss()).ok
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
    for f in (poss(), poss(class_caveat="Isolation là lớp yếu nhất trên nhãn người.", human_label="isolation"),
              ctxf(), OverviewFacts(messages=["A: x", "B: y", "C: z"], metrics=[Metric(name="m", value="0,491",
                                                                                       registry_key="k")],
                                    limitations=["hạn chế"])):
        r = validate(template(f), f)
        assert r.ok, (template(f), r.errors)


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
    for kind, key in items:
        f = build_facts(b, kind, key)
        r = validate(template(f), f)
        assert r.ok, (key, r.errors)
        sent = facts_json(f)
        assert not any(i in sent for i in blind), key                # no blind-pack id goes to the API
        assert "trajectory" not in sent
    _load.cache_clear()


# ---------------------------------------------------------------- cache and client (fake LLM)
class FakeLLM:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def generate(self, system, user):
        self.calls.append(user)
        return client.Reply(text=self.answers.pop(0), input_tokens=1500, output_tokens=300, stop_reason="end_turn",
                            model="claude-opus-5-5")


def cfg(tmp_path, **kw):
    kw = {"cache_only": False, **kw}
    return load_config(cache_dir=str(tmp_path / "cache"), ledger=str(tmp_path / "ledger.jsonl"), **kw)


def test_cache_key_depends_on_facts_prompt_and_model():
    f = poss()
    assert cache_key(f, "v1", "m") == cache_key(poss(), "v1", "m")
    assert len({cache_key(f, "v1", "m"), cache_key(f, "v2", "m"), cache_key(f, "v1", "n"),
                cache_key(poss(weak_rule_empty=True), "v1", "m")}) == 4


def test_cache_only_never_creates_a_client(tmp_path):
    c = cfg(tmp_path, cache_only=True)
    out = client.explain(poss(), c, make_llm=lambda: pytest.fail("client created in cache_only mode"))
    assert out["shown_source"] == "mẫu" and out["validator"]["ok"]
    assert not (tmp_path / "ledger.jsonl").exists()


def test_llm_pass_then_cache_hit(tmp_path):
    c = cfg(tmp_path)
    fake = FakeLLM([GOOD])
    out = client.explain(poss(), c, make_llm=lambda: fake)
    assert out["shown_source"] == "LLM" and out["text"] == GOOD and len(fake.calls) == 1
    again = client.explain(poss(), c, make_llm=lambda: pytest.fail("called despite cache"))
    assert again["shown_source"] == "cache" and again["text"] == GOOD
    assert cache.spent_usd(c.ledger) == pytest.approx(c.cost(1500, 300))
    assert c.cost(1500, 300) == pytest.approx((1500 * 4 + 300 * 20) / 1e6)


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


def test_refusal_counts_as_failure(tmp_path):
    class Refuser(FakeLLM):
        def generate(self, system, user):
            r = super().generate(system, user)
            r.stop_reason = "refusal"
            return r
    out = client.explain(poss(), cfg(tmp_path), make_llm=lambda: Refuser([GOOD, GOOD]))
    assert out["source"] == "mẫu"


def test_cost_cap_stops_calls(tmp_path):
    c = cfg(tmp_path, cost_cap_usd=0.0001)
    cache.record(c.ledger, {"cost_usd": 0.0002})
    with pytest.raises(client.BudgetExceeded):
        client.explain(poss(), c, make_llm=lambda: FakeLLM([GOOD]))


def test_secrets_file_is_ignored_and_llm_dir_is_ignored():
    import subprocess
    for p in (".streamlit/secrets.toml", "outputs/llm/cache/x.json", "outputs/llm/cost_ledger.jsonl"):
        assert subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT).returncode == 0, p


def test_only_client_imports_anthropic():
    for f in sorted((ROOT / "src/smartcoach").rglob("*.py")) + sorted((ROOT / "app").rglob("*.py")):
        if "import anthropic" in f.read_text(encoding="utf-8"):
            assert f.name == "client.py", f


# ---------------------------------------------------------------- UI: [Sinh] hidden in cache_only mode
@pytest.mark.skipif(not REAL, reason="locked inputs not on this machine")
@pytest.mark.parametrize("cache_only", [True, False])
def test_generate_button_only_without_cache_only(tmp_path, monkeypatch, cache_only):
    from streamlit.testing.v1 import AppTest

    import smartcoach.llm.config as llm_config
    from smartcoach.dashboard.view import _load

    d = tmp_path / "bundle"
    d.mkdir()
    bd.build_bundle(d, {"commit": "test", "dirty": False, "state": "test"})
    real = llm_config.load_config
    monkeypatch.setattr(llm_config, "load_config", lambda **kw: real(cache_dir=str(tmp_path / "c"),
                                                                     ledger=str(tmp_path / "l.jsonl"),
                                                                     cache_only=cache_only))
    monkeypatch.setattr(client, "AnthropicLLM", lambda *a, **k: pytest.fail("client created"))
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(d))
    at = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.button) == (0 if cache_only else 1)
    assert any("Nguồn: mẫu" in str(c.value) for c in at.caption)
    _load.cache_clear()
