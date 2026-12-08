"""4B-UI: hệ thiết kế và thành phần (chỉ hình thức). Không cần input khóa: chạy trên mọi máy."""

from __future__ import annotations

import re
from pathlib import Path

from smartcoach.dashboard.ui import components as c
from smartcoach.dashboard.ui import theme

ROOT = Path(__file__).resolve().parents[1]
XSS = '<script>alert("x")</script><img src=x onerror=alert(1)>'


def test_every_component_escapes_html():
    blocks = [
        c.hero_html(XSS, XSS, XSS, XSS, [XSS], XSS),
        c.bar_list_html([{"rank": XSS, "name": XSS, "value": XSS, "frac": 0.5, "highlight": True}]),
        c.stat_tile_html(XSS, XSS, XSS, XSS),
        c.note_list_html([XSS, "**đậm** " + XSS]),
        c.panel_html(XSS, XSS),
        c.footer_disclaimer_html(XSS),
        c.label_html(XSS),
        c.brand_html(XSS),
        c.diverging_html([{"cid": XSS, "tactic": XSS, "name": XSS, "value": XSS, "ci": XSS, "diff": 1.0, "lo": 0.5,
                           "hi": 1.5, "passed": True, "status": XSS}], 2.0),
    ]
    for markup in blocks:
        assert "<script" not in markup and "<img src=x" not in markup, markup
        assert "&lt;script&gt;" in markup
        assert '<script>alert("x")</script>' in c.visible_text(markup)       # shown as text, word for word
    assert "<strong>đậm</strong>" in blocks[3]


def test_components_do_not_format_numbers():
    """Values are printed strings from get_number / fmt: components show them unchanged."""
    m = c.stat_tile_html("x", "0,491", "± 0,012", None)
    assert "0,491" in m and "± 0,012" in m
    m = c.bar_list_html([{"rank": "1", "name": "fast break", "value": "0,38", "frac": 0.38}])
    assert ">0,38<" in m
    src = (ROOT / "src/smartcoach/dashboard/ui/components.py").read_text(encoding="utf-8")
    assert "get_number" not in src.split('"""', 2)[2] and "fmt(" not in src


def test_visible_text_drops_style_and_tags():
    assert c.visible_text("<style>.a{color:#FF6B1A}</style><b>x &amp; y</b>").split() == ["x", "&", "y"]


def test_tokens_and_fonts_are_local():
    assert theme.TOKENS["accent"] == "#FF6B1A" and theme.TOKENS["ok"] == "#C8F031"
    for _, f, _, _ in theme.FONT_FACES:
        assert (ROOT / "app/static/fonts" / f).stat().st_size > 10_000, f
    assert "SIL Open Font License" in (ROOT / "app/static/fonts/OFL.txt").read_text(encoding="utf-8")
    cfg = (ROOT / ".streamlit/config.toml").read_text(encoding="utf-8")
    assert "enableStaticServing = true" in cfg
    for f in re.findall(r'url = "([^"]+)"', cfg):
        assert (ROOT / f).exists(), f
    # every colour of the stylesheet and of the config comes from the tokens
    used = {x.upper() for x in re.findall(r"#[0-9A-Fa-f]{6}\b", theme.css() + cfg)}
    assert used <= {v.upper() for v in theme.TOKENS.values()}, used - {v.upper() for v in theme.TOKENS.values()}


def test_no_colour_codes_in_pages():
    for f in (ROOT / "app").rglob("*.py"):
        assert not re.search(r"#[0-9A-Fa-f]{6}\b", f.read_text(encoding="utf-8")), f


def test_plotly_template_registered():
    import plotly.io as pio
    from smartcoach.dashboard import plots
    assert plots.TEMPLATE == theme.TEMPLATE_NAME in pio.templates
    assert pio.templates[theme.TEMPLATE_NAME].layout.paper_bgcolor.upper() == theme.TOKENS["panel"].upper()


def test_llm_cache_still_matches_after_the_new_look():
    """4B-UI changes form only: the 43 demo items (40 possessions, C1, C2, overview) still have their cache entry
    under the same key, written with the frozen prompt (sha256 eb126907...) and the configured model."""
    import pytest
    from smartcoach.dashboard.view import load_bundle
    from smartcoach.llm import cache, client
    from smartcoach.llm.config import load_config
    from smartcoach.llm.facts import build_facts
    from smartcoach.llm.prompt import PROMPT_SHA256

    cfg = load_config()
    if not (ROOT / "outputs/dashboard_bundle/manifest.json").exists() or not Path(cfg.cache_dir).is_dir():
        pytest.skip("bundle or LLM cache not on this machine (gitignored)")
    assert PROMPT_SHA256.startswith("eb126907") and cfg.prompt_sha256 == PROMPT_SHA256
    b = load_bundle()
    items = [("possession", p) for p in b.possessions.loc[b.possessions["in_demo"], "possession_id"]]
    items += [("context_cell", "C1"), ("context_cell", "C2"), ("overview", "overview")]
    assert len(items) == 43
    keys = set()
    for kind, key in items:
        k = client.key_for(build_facts(b, kind, key), cfg)
        e = cache.read(cfg.cache_dir, k)
        assert e is not None and client.entry_matches(e, cfg), (kind, key)
        assert e["prompt_sha256"] == PROMPT_SHA256
        keys.add(k)
    assert keys == {p.stem for p in Path(cfg.cache_dir).glob("*.json")}
    assert client.stale_entries(cfg) == []


def test_defenders_differ_from_attackers_by_shape_not_only_colour():
    """4B-UI-FIX: attackers filled and numbered, defenders hollow rings without numbers; the legend says so."""
    import numpy as np
    from smartcoach.dashboard import plots, text
    traj = np.zeros((3, 11, 2))
    tr = {t.name: t for t in plots._frame_traces(traj, np.zeros(3, dtype=int), 0)}
    off, de = tr["tấn công"], tr["phòng thủ"]
    assert off.marker.symbol in (None, "circle") and list(off.text) == ["1", "2", "3", "4", "5"]
    assert de.marker.symbol == "circle-open" and de.text is None and "text" not in de.mode
    assert "vòng rỗng" in text.LEGEND_NOTE and "không số" in text.LEGEND_NOTE


def test_limitation_d51_validator_not_checking_meaning():
    """D51 (reason D48): Home 'Hạn chế' item 7, no number (numbers.json unchanged), passes both forbidden lists."""
    import re
    from smartcoach import numbers as nb
    from smartcoach.dashboard import text
    from smartcoach.llm import validator
    assert len(text.LIMITATIONS) == 6 and len(text.LIMITATIONS_HOME_ONLY) == 1   # the AI facts keep 6 items
    item = text.LIMITATIONS_HOME_ONLY[0]
    assert "không kiểm nghĩa" in item and "câu mẫu" in item
    assert "Các ô ở trang Bối cảnh dùng câu mẫu" not in item     # only C1 and C2 have a box (both template)
    assert not re.search(r"\d", item) and nb.extract_tokens(item) == []
    assert validator.forbidden_hits(item) == []
    sys_path = str(ROOT / "tests")
    import sys
    sys.path.insert(0, sys_path)
    try:
        from test_dashboard_pages import forbidden_hits as page_forbidden
    finally:
        sys.path.remove(sys_path)
    assert not page_forbidden(item)
