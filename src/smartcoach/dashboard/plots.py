"""Hình plotly cho dashboard (không đọc file, chỉ nhận bảng/mảng đã nạp)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from smartcoach.dashboard.ui.theme import TOKENS, register_plotly_template

TEMPLATE = register_plotly_template()     # 4B-UI: one dark template for every figure

TACTIC_COLORS = {
    "pick_and_roll": "#2a78c8",
    "isolation": "#c8582a",
    "motion_offense": "#2e9a62",
    "fast_break": "#8b5cc4",
    "ambiguous": "#8a9099",
}
OFFENSE_COLOR = "#2563EB"
DEFENSE_COLOR = "#E8590C"
BALL_COLOR = "#E6007E"
COURT_COLOR = "#8A9099"
COURT_LENGTH_FT, COURT_WIDTH_FT = 94.0, 50.0


# ======================================================================== Giai đoạn 4B (4B-UI: theme tối)
HOLDER_COLOR = TOKENS["accent"]
UI_OFFENSE = TOKENS["player"]
UI_DEFENSE = TOKENS["defense"]
UI_BALL = TOKENS["ball"]
UI_LINE = TOKENS["line"]
MAX_FRAMES = 150
FPS = 5


def _court(fig: go.Figure) -> None:
    """Full court 94 x 50 ft (not cut to a half: ~a fifth of the demo frames have players in the back court)."""
    ln = dict(color=UI_LINE, width=1.5)
    fig.add_shape(type="rect", x0=0, y0=0, x1=COURT_LENGTH_FT, y1=COURT_WIDTH_FT, line=ln, layer="below")
    fig.add_shape(type="line", x0=COURT_LENGTH_FT / 2, y0=0, x1=COURT_LENGTH_FT / 2, y1=COURT_WIDTH_FT, line=ln,
                  layer="below")
    fig.add_shape(type="circle", x0=COURT_LENGTH_FT / 2 - 6, y0=19, x1=COURT_LENGTH_FT / 2 + 6, y1=31, line=ln,
                  layer="below")
    for end in (0.0, COURT_LENGTH_FT):                  # paint, free-throw circle, arc, rim (standard NBA geometry)
        d = 1.0 if end == 0.0 else -1.0
        fig.add_shape(type="rect", x0=end, y0=17, x1=end + d * 19, y1=33, line=ln, layer="below")
        fig.add_shape(type="circle", x0=end + d * 19 - 6, y0=19, x1=end + d * 19 + 6, y1=31, line=ln, layer="below")
        rim = end + d * 5.25
        a = np.arcsin(22.0 / 23.75)                      # arc meets the corner lines 22 ft from the centre line
        theta = np.linspace(-a, a, 40)
        corner_x = rim + d * 23.75 * np.cos(a)
        xs = np.concatenate([[end, corner_x], rim + d * 23.75 * np.cos(theta), [corner_x, end]])
        ys = np.concatenate([[3.0, 3.0], 25 + 23.75 * np.sin(theta), [47.0, 47.0]])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=ln, hoverinfo="skip", showlegend=False))
        fig.add_shape(type="circle", x0=rim - 0.75, y0=24.25, x1=rim + 0.75, y1=25.75,
                      line=dict(color=TOKENS["accent"], width=2), layer="below")


def _frame_traces(traj: np.ndarray, holder: np.ndarray, k: int) -> list:
    off, de, ball = traj[k, 0:5], traj[k, 5:10], traj[k, 10]
    h = int(holder[k]) if k < len(holder) else -1
    hx, hy = ([off[h, 0]], [off[h, 1]]) if 0 <= h < 5 else ([], [])
    return [
        go.Scatter(x=hx, y=hy, mode="markers", marker=dict(size=27, color="rgba(0,0,0,0)",
                                                           line=dict(color=HOLDER_COLOR, width=3)),
                   name="người cầm bóng", hoverinfo="skip"),
        go.Scatter(x=off[:, 0], y=off[:, 1], mode="markers+text", text=[str(i + 1) for i in range(len(off))],
                   textfont=dict(color=TOKENS["white"], size=10), textposition="middle center",
                   marker=dict(size=17, color=UI_OFFENSE, line=dict(color=TOKENS["bg"], width=1)),
                   name="tấn công", hoverinfo="skip"),
        # 4B-UI-FIX: defenders are hollow rings (shape, not only colour, tells them from the filled, numbered
        # attackers: defense vs player luminance contrast is only ~1.3:1)
        go.Scatter(x=de[:, 0], y=de[:, 1], mode="markers",
                   marker=dict(size=13, symbol="circle-open", color=UI_DEFENSE, line=dict(width=2.5)),
                   name="phòng thủ", hoverinfo="skip"),
        go.Scatter(x=[ball[0]], y=[ball[1]], mode="markers",
                   marker=dict(size=10, color=UI_BALL, line=dict(color=TOKENS["white"], width=1.5)),
                   name="bóng", hoverinfo="skip"),
    ]


def court_animation(traj: np.ndarray, holder: np.ndarray, title: str = "") -> go.Figure:
    """Animated court (94 x 50 ft), FPS frames per second, at most MAX_FRAMES frames; holder ringed."""
    n = min(len(traj), MAX_FRAMES)
    fig = go.Figure(data=_frame_traces(traj, holder, 0))
    _court(fig)
    # faint full paths (dashed): the five attackers and the ball, for context
    for i in range(5):
        fig.add_trace(go.Scatter(x=traj[:n, i, 0], y=traj[:n, i, 1], mode="lines",
                                 line=dict(color=UI_OFFENSE, width=1, dash="dot"), opacity=0.45,
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=traj[:n, 10, 0], y=traj[:n, 10, 1], mode="lines",
                             line=dict(color=UI_BALL, width=1, dash="dot"), opacity=0.55,
                             name="đường bóng", hoverinfo="skip"))
    fig.frames = [go.Frame(data=_frame_traces(traj, holder, k), traces=[0, 1, 2, 3], name=str(k)) for k in range(n)]
    ms = int(1000 / FPS)
    fig.update_layout(
        template=TEMPLATE, title=title, height=470, margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(range=[-2, COURT_LENGTH_FT + 2], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[-2, COURT_WIDTH_FT + 2], showgrid=False, zeroline=False, showticklabels=False,
                   scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", y=-0.05),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=1.08, showactive=False,
                          bgcolor=TOKENS["panel"], bordercolor=UI_LINE, font=dict(color=TOKENS["text"]), buttons=[
            dict(label="▶", method="animate",
                 args=[None, dict(frame=dict(duration=ms, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="❚❚", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
        ])],
        sliders=[dict(active=0, x=0.08, len=0.92, y=1.08, currentvalue=dict(visible=False), bgcolor=UI_LINE,
                      activebgcolor=TOKENS["accent"], bordercolor=UI_LINE, tickcolor=UI_LINE,
                      steps=[dict(method="animate", label="", args=[[str(k)], dict(mode="immediate",
                              frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for k in range(n)])],
    )
    return fig


def shap_waterfall(wf: dict, rest_label: str, title: str) -> go.Figure:
    """Horizontal waterfall: base value, top features, then the rest summed (log-odds of one class)."""
    from smartcoach.dashboard.text import feature_name   # D54: display name, facts keep vi_name
    labels = [feature_name(it["feature"], it["vi_name"]) for it in wf["items"]] + [rest_label]
    deltas = [it["shap"] for it in wf["items"]] + [wf["rest"]]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels[::-1], x=deltas[::-1], base=wf["expected_value"],
        measure=["relative"] * len(deltas),
        increasing=dict(marker=dict(color=TOKENS["accent"])), decreasing=dict(marker=dict(color=TOKENS["player"])),
        connector=dict(line=dict(color=UI_LINE)), hoverinfo="skip", textinfo="none",
    ))
    fig.update_layout(template=TEMPLATE, title=title, height=60 + 34 * len(labels), margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(title="log-odds"), showlegend=False)
    return fig


def diff_bars(rows: pd.DataFrame, title: str) -> go.Figure:
    """Differences x100 (pp) with Holm CI, one bar per tactic; no absolute shares."""
    colors = [TACTIC_COLORS.get(t, COURT_COLOR) for t in rows["tactic"]]
    fig = go.Figure(go.Bar(
        y=rows["tactic_vi"], x=rows["diff_pp"], orientation="h", marker_color=colors,
        error_x=dict(type="data", symmetric=False, array=rows["holm_ci_hi_pp"] - rows["diff_pp"],
                     arrayminus=rows["diff_pp"] - rows["holm_ci_lo_pp"], color="#1F2328"),
        hoverinfo="skip",
    ))
    fig.add_vline(x=0, line=dict(color="#1F2328", width=1))
    fig.update_layout(template=TEMPLATE, title=title, height=300, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(title="hiệu (điểm %)"), yaxis=dict(autorange="reversed"), showlegend=False)
    return fig
