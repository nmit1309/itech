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
