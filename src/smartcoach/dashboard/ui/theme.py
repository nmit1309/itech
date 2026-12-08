"""Hệ thiết kế của dashboard 4B-UI (chỉ hình thức): token màu, font đóng gói trong repo, CSS và template Plotly.

Mọi mã màu nằm ở đây; trang và thành phần chỉ dùng tên lớp CSS hoặc TOKENS. Font nằm trong app/static/fonts/
(giấy phép OFL, app/static/fonts/OFL.txt), phục vụ qua server.enableStaticServing; không gọi mạng. Thiếu font thì
trình duyệt rơi về font hệ thống.
"""

from __future__ import annotations

TOKENS = {
    "bg": "#0E1424",        # nền trang
    "panel": "#131B2E",     # thẻ, khung sân
    "line": "#2A3550",      # viền, vạch sân, rãnh thanh
    "text": "#E8ECF4",      # chữ chính
    "muted": "#8A94A8",     # nhãn phụ, chú thích
    "accent": "#FF6B1A",    # tiêu đề lớn, gạch chân, lớp được chọn, ô đang chọn
    "ok": "#C8F031",        # chỉ cho "đạt quy tắc kết luận"
    "player": "#2F6BFF",    # chấm cầu thủ tấn công
    "ball": "#FF6B1A",      # bóng (viền trắng)
    "defense": "#5B6680",   # vòng rỗng cầu thủ phòng thủ (trung tính, không trùng màu bóng; phân biệt bằng hình)
    "white": "#FFFFFF",
}

FONT_DIR = "app/static/fonts"     # relative URL: resolves against the page, served by Streamlit static serving
FONT_FACES = [
    ("Barlow Condensed", "BarlowCondensed-ExtraBoldItalic.ttf", 800, "italic"),
    ("Barlow Condensed", "BarlowCondensed-SemiBold.ttf", 600, "normal"),
    ("Barlow", "Barlow-Regular.ttf", 400, "normal"),
    ("Barlow", "Barlow-Medium.ttf", 500, "normal"),
    ("Barlow", "Barlow-SemiBold.ttf", 600, "normal"),
]
FONT_BODY = "'Barlow', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
FONT_DISPLAY = "'Barlow Condensed', 'Arial Narrow', 'Segoe UI', sans-serif"
NARROW_PX = 900


def _font_css() -> str:
    return "\n".join(
        f"@font-face {{ font-family: '{fam}'; src: url('{FONT_DIR}/{file}') format('truetype'); "
        f"font-weight: {w}; font-style: {style}; font-display: swap; }}"
        for fam, file, w, style in FONT_FACES)


def css() -> str:
    """The whole stylesheet (one string; injected once per page by ui.page)."""
    t = TOKENS
    return _font_css() + f"""
:root {{
  --sc-bg: {t['bg']}; --sc-panel: {t['panel']}; --sc-line: {t['line']}; --sc-text: {t['text']};
  --sc-muted: {t['muted']}; --sc-accent: {t['accent']}; --sc-ok: {t['ok']}; --sc-player: {t['player']};
}}
.stApp, [data-testid="stAppViewContainer"] {{ background: var(--sc-bg); color: var(--sc-text); }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button {{ font-family: {FONT_BODY}; }}
[data-testid="stSidebar"] {{ background: {t['panel']}; border-right: 1px solid var(--sc-line); }}
[data-testid="stHeader"] {{ background: transparent; }}
h1, h2, h3, .stApp h1, .stApp h2, .stApp h3 {{ font-family: {FONT_DISPLAY}; font-style: italic; font-weight: 800;
  letter-spacing: 0.01em; color: var(--sc-text); }}
.stApp h1 {{ text-transform: uppercase; font-size: 2.6rem; line-height: 1.05; padding-bottom: 0.2rem; }}
.stApp h1::after {{ content: ""; display: block; width: 72px; height: 5px; margin-top: 0.45rem;
  background: var(--sc-accent); transform: skewX(-20deg); }}
.stApp h3 {{ text-transform: uppercase; font-size: 1.35rem; }}
[data-testid="stCaptionContainer"], .stApp small {{ color: var(--sc-muted); }}

/* banner (fixed warning strip): keep it a st.warning, restyle it */
[data-testid="stAlertContentWarning"] {{ color: var(--sc-text); }}
[data-testid="stAlert"] {{ border-radius: 2px; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
  background: rgba(255, 107, 26, 0.09) !important; border-left: 3px solid var(--sc-accent); border-radius: 0; }}

/* bordered containers, expanders, tables */
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"] details {{ background: var(--sc-panel);
  border: 1px solid var(--sc-line) !important; border-radius: 2px; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--sc-line); }}

/* section label: small caps, wide tracking */
.sc-label {{ font-size: 0.72rem; font-weight: 600; letter-spacing: 0.2em; text-transform: uppercase;
  color: var(--sc-muted); margin: 0.9rem 0 0.4rem 0; }}
.sc-label.accent {{ color: var(--sc-accent); }}

/* brand bar */
.sc-brand {{ display: flex; align-items: baseline; gap: 1rem; margin-bottom: 0.3rem; }}
.sc-wordmark {{ font-family: {FONT_DISPLAY}; font-style: italic; font-weight: 800; font-size: 1.5rem;
  letter-spacing: 0.02em; color: var(--sc-text); }}
.sc-wordmark b {{ color: var(--sc-accent); font-weight: 800; }}
.sc-brand .sc-sub {{ font-size: 0.72rem; letter-spacing: 0.2em; text-transform: uppercase; color: var(--sc-muted); }}
.sc-brand img {{ height: 40px; }}

/* hero */
.sc-hero .sc-title {{ font-family: {FONT_DISPLAY}; font-style: italic; font-weight: 800; text-transform: uppercase;
  font-size: 3.4rem; line-height: 0.98; color: var(--sc-text); margin: 0.1rem 0 0.4rem 0; overflow-wrap: anywhere; }}
.sc-hero .sc-title.long {{ font-size: 2.1rem; line-height: 1.05; }}
.sc-underline {{ width: 88px; height: 6px; background: var(--sc-accent); transform: skewX(-20deg); margin: 0.2rem 0 0.8rem 0; }}
.sc-hero .sc-value {{ font-family: {FONT_DISPLAY}; font-style: italic; font-weight: 800; font-size: 3rem;
  line-height: 1; color: var(--sc-accent); }}
.sc-hero .sc-unit {{ color: var(--sc-muted); font-size: 1rem; margin-left: 0.5rem; }}
.sc-hero .sc-body {{ color: var(--sc-text); font-size: 1.02rem; line-height: 1.5; max-width: 60rem; }}
.sc-chip {{ display: inline-block; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase;
  padding: 0.18rem 0.55rem; margin: 0 0.4rem 0 0.6rem; border: 1px solid var(--sc-accent); color: var(--sc-accent);
  transform: skewX(-12deg); vertical-align: middle; }}
.sc-chip.muted {{ border-color: var(--sc-line); color: var(--sc-muted); }}
.sc-chip.ok {{ border-color: var(--sc-ok); color: var(--sc-ok); }}

/* ranked bar list */
.sc-bars {{ list-style: none; padding: 0; margin: 0; }}
.sc-bars li {{ display: grid; grid-template-columns: 1.6rem 1fr auto; column-gap: 0.6rem; align-items: baseline;
  padding: 0.55rem 0 0.5rem 0; border-top: 1px solid var(--sc-line); margin: 0; }}
.sc-bars .sc-rank {{ font-family: {FONT_DISPLAY}; font-style: italic; font-weight: 800; font-size: 1.2rem; color: var(--sc-muted); }}
.sc-bars li.hl .sc-rank {{ color: var(--sc-accent); }}
.sc-bars .sc-name {{ font-weight: 600; color: var(--sc-text); }}
.sc-bars .sc-val {{ font-family: {FONT_DISPLAY}; font-style: italic; font-weight: 800; font-size: 1.3rem; color: var(--sc-text); }}
.sc-bars .sc-track {{ grid-column: 2 / 4; height: 3px; background: var(--sc-line); margin-top: 0.35rem; }}
.sc-bars .sc-fill {{ height: 3px; background: var(--sc-muted); }}
.sc-bars li.hl .sc-fill {{ background: var(--sc-accent); }}

/* stat tiles */
.sc-tile {{ background: var(--sc-panel); border: 1px solid var(--sc-line); padding: 0.9rem 1rem 0.8rem 1rem;
  height: 100%; margin-bottom: 0.8rem; }}
.sc-tile .sc-label {{ margin-top: 0; }}
.sc-tile .sc-big {{ font-family: {FONT_DISPLAY}; font-style: italic; font-weight: 800; font-size: 2.6rem; line-height: 1;
  color: var(--sc-text); }}
.sc-tile .sc-ci {{ font-size: 0.9rem; color: var(--sc-muted); margin-left: 0.4rem; }}
.sc-tile .sc-note {{ font-size: 0.88rem; color: var(--sc-muted); line-height: 1.45; margin-top: 0.5rem; }}
.sc-tile .sc-note strong {{ color: var(--sc-text); }}

/* notes with orange dashes */
.sc-notes {{ list-style: none; padding: 0; margin: 0.2rem 0 0.6rem 0; }}
.sc-notes li {{ position: relative; padding-left: 1.2rem; margin: 0.25rem 0; color: var(--sc-muted); font-size: 0.92rem;
  line-height: 1.45; }}
.sc-notes li::before {{ content: ""; position: absolute; left: 0; top: 0.55em; width: 0.55rem; height: 3px;
  background: var(--sc-accent); transform: skewX(-20deg); }}
.sc-notes li strong {{ color: var(--sc-text); }}

/* panel */
.sc-panel {{ background: var(--sc-panel); border: 1px solid var(--sc-line); padding: 0.9rem 1.1rem; margin-bottom: 0.8rem; }}
.sc-panel .sc-body {{ color: var(--sc-text); line-height: 1.5; }}

/* diverging bars (context page): name | value on one line, the axis on its own line, then the status */
.sc-div {{ list-style: none; padding: 0; margin: 0; }}
.sc-div li {{ display: grid; grid-template-columns: 1fr auto; column-gap: 0.8rem; row-gap: 0.25rem;
  align-items: baseline; padding: 0.55rem 0 0.5rem 0; border-top: 1px solid var(--sc-line); margin: 0; }}
.sc-div li.dim {{ opacity: 0.45; }}
.sc-div .sc-name {{ font-weight: 600; color: var(--sc-text); }}
.sc-div .sc-cid {{ color: var(--sc-muted); font-size: 0.78rem; letter-spacing: 0.12em; margin-right: 0.4rem; }}
.sc-div .sc-axis {{ grid-column: 1 / 3; grid-row: 2; position: relative; height: 18px; display: block; }}
.sc-div .sc-zero {{ position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--sc-muted); }}
.sc-div .sc-bar {{ position: absolute; top: 4px; height: 10px; background: var(--sc-muted); }}
.sc-div li.pass .sc-bar {{ background: var(--sc-ok); }}
.sc-div .sc-ci {{ position: absolute; top: 8px; height: 2px; background: var(--sc-text); opacity: 0.8; }}
.sc-div .sc-num {{ font-family: {FONT_DISPLAY}; font-style: italic; font-weight: 800; font-size: 1.15rem; color: var(--sc-text); }}
.sc-div .sc-cis {{ color: var(--sc-muted); font-size: 0.8rem; margin-left: 0.5rem; }}
.sc-div .sc-status {{ grid-column: 1 / 3; grid-row: 3; font-size: 0.8rem; color: var(--sc-muted); }}
.sc-div li.pass .sc-status {{ color: var(--sc-ok); font-weight: 600; letter-spacing: 0.06em; }}

/* segmented control: skewed segments, selected in accent */
[data-testid="stButtonGroup"] button {{ border-radius: 0 !important; transform: skewX(-12deg); border-color: var(--sc-line) !important;
  background: transparent; font-family: {FONT_DISPLAY}; font-weight: 600; letter-spacing: 0.05em; }}
[data-testid="stButtonGroup"] button[kind$="Active"], [data-testid="stButtonGroup"] button[aria-checked="true"] {{
  background: var(--sc-accent) !important; color: {t['bg']} !important; border-color: var(--sc-accent) !important; }}

/* LLM block */
.st-key-sc_llm_box [data-testid="stMarkdownContainer"] p {{ font-size: 1.02rem; line-height: 1.55; }}

/* footer disclaimer */
.sc-footer {{ color: var(--sc-muted); font-size: 0.78rem; line-height: 1.45; border-top: 1px solid var(--sc-line);
  margin-top: 2rem; padding-top: 0.8rem; }}

/* narrow screens: one column, like the phone mockup */
@media (max-width: {NARROW_PX}px) {{
  [data-testid="stHorizontalBlock"] {{ flex-direction: column !important; }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ width: 100% !important; flex: 1 1 100% !important;
    min-width: 100% !important; }}
  .sc-hero .sc-title {{ font-size: 2.4rem; }}
  .sc-hero .sc-title.long {{ font-size: 1.6rem; }}
  .stApp h1 {{ font-size: 2rem; }}
}}
"""


# ---------------------------------------------------------------- Plotly
TEMPLATE_NAME = "smartcoach_dark"


def plotly_template():
    import plotly.graph_objects as go
    t = TOKENS
    return go.layout.Template(layout=dict(
        paper_bgcolor=t["panel"], plot_bgcolor=t["panel"],
        font=dict(family=FONT_BODY.replace("'", ""), color=t["text"], size=13),
        title=dict(font=dict(family=FONT_DISPLAY.replace("'", ""), size=17, color=t["text"])),
        xaxis=dict(gridcolor=t["line"], zerolinecolor=t["line"], linecolor=t["line"], tickfont=dict(color=t["muted"])),
        yaxis=dict(gridcolor=t["line"], zerolinecolor=t["line"], linecolor=t["line"], tickfont=dict(color=t["muted"])),
        legend=dict(font=dict(color=t["muted"])),
        colorway=[t["accent"], t["player"], t["muted"], t["ok"]],
        hoverlabel=dict(bgcolor=t["panel"], bordercolor=t["line"], font=dict(color=t["text"])),
    ))


def register_plotly_template() -> str:
    import plotly.io as pio
    if TEMPLATE_NAME not in pio.templates:
        pio.templates[TEMPLATE_NAME] = plotly_template()
    return TEMPLATE_NAME
