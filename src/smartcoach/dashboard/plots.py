"""Hình plotly cho dashboard (không đọc file, chỉ nhận bảng/mảng đã nạp)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from smartcoach.dashboard.data import TACTICS4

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


def prob_bar(probs: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=probs["lớp"], y=probs["xác suất"],
        marker_color=[TACTIC_COLORS.get(c, COURT_COLOR) for c in probs["lớp"]],
        text=[f"{v:.2f}" for v in probs["xác suất"]], textposition="outside",
    ))
    fig.update_layout(title=title, yaxis=dict(range=[0, 1.1], title="xác suất"), height=320,
                      margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
    return fig


def distribution_bar(dist: pd.DataFrame, by: str, title: str) -> go.Figure:
    """Cột chồng 100% theo nhóm `by` (dist từ aggregate.distribution)."""
    fig = go.Figure()
    for t in TACTICS4:
        part = dist[dist["tactic"] == t]
        fig.add_trace(go.Bar(
            y=part[by].astype(str), x=part["share"], name=t, orientation="h",
            marker_color=TACTIC_COLORS[t], customdata=part["n"],
            hovertemplate="%{y}: %{x:.1%} (n=%{customdata})<extra>" + t + "</extra>",
        ))
    n_groups = dist[by].nunique() if not dist.empty else 1
    fig.update_layout(barmode="stack", title=title, xaxis=dict(tickformat=".0%", range=[0, 1]),
                      yaxis=dict(autorange="reversed", type="category"),
                      height=max(260, 18 * n_groups + 120), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.08))
    return fig


def trajectory_figure(traj: np.ndarray, title: str) -> go.Figure:
    """traj [T, 11, 2] tính bằng feet: 0-4 tấn công, 5-9 phòng thủ, 10 bóng."""
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, y0=0, x1=COURT_LENGTH_FT, y1=COURT_WIDTH_FT, line=dict(color=COURT_COLOR))
    fig.add_shape(type="line", x0=COURT_LENGTH_FT / 2, y0=0, x1=COURT_LENGTH_FT / 2, y1=COURT_WIDTH_FT,
                  line=dict(color=COURT_COLOR))
    for rim_x in (5.25, COURT_LENGTH_FT - 5.25):
        fig.add_shape(type="circle", x0=rim_x - 0.75, y0=24.25, x1=rim_x + 0.75, y1=25.75,
                      line=dict(color="#1F2328"))
    groups = [(range(0, 5), OFFENSE_COLOR, "tấn công", 2), (range(5, 10), DEFENSE_COLOR, "phòng thủ", 1.5),
              ([10], BALL_COLOR, "bóng", 3)]
    for idx, color, name, width in groups:
        for k, j in enumerate(idx):
            path = traj[:, j]
            fig.add_trace(go.Scatter(x=path[:, 0], y=path[:, 1], mode="lines", line=dict(color=color, width=width),
                                     name=name, legendgroup=name, showlegend=k == 0, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[path[0, 0], path[-1, 0]], y=[path[0, 1], path[-1, 1]], mode="markers",
                                     marker=dict(color=color, symbol=["circle-open", "x"], size=8),
                                     legendgroup=name, showlegend=False, hoverinfo="skip"))
    fig.update_layout(title=title, height=460, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(range=[-2, COURT_LENGTH_FT + 2], showgrid=False, zeroline=False, title="ft"),
                      yaxis=dict(range=[-2, COURT_WIDTH_FT + 2], showgrid=False, zeroline=False,
                                 scaleanchor="x", scaleratio=1),
                      legend=dict(orientation="h", y=-0.12))
    return fig


# ======================================================================== Giai đoạn 4B
HOLDER_COLOR = "#F2B705"
MAX_FRAMES = 150
FPS = 5


def _court(fig: go.Figure) -> None:
    fig.add_shape(type="rect", x0=0, y0=0, x1=COURT_LENGTH_FT, y1=COURT_WIDTH_FT, line=dict(color=COURT_COLOR))
    fig.add_shape(type="line", x0=COURT_LENGTH_FT / 2, y0=0, x1=COURT_LENGTH_FT / 2, y1=COURT_WIDTH_FT,
                  line=dict(color=COURT_COLOR))
    for rim_x in (5.25, COURT_LENGTH_FT - 5.25):
        fig.add_shape(type="circle", x0=rim_x - 0.75, y0=24.25, x1=rim_x + 0.75, y1=25.75, line=dict(color="#1F2328"))
    fig.add_shape(type="circle", x0=COURT_LENGTH_FT / 2 - 6, y0=19, x1=COURT_LENGTH_FT / 2 + 6, y1=31,
                  line=dict(color=COURT_COLOR))


def _frame_traces(traj: np.ndarray, holder: np.ndarray, k: int) -> list:
    off, de, ball = traj[k, 0:5], traj[k, 5:10], traj[k, 10]
    h = int(holder[k]) if k < len(holder) else -1
    hx, hy = ([off[h, 0]], [off[h, 1]]) if 0 <= h < 5 else ([], [])
    return [
        go.Scatter(x=hx, y=hy, mode="markers", marker=dict(size=24, color="rgba(0,0,0,0)",
                                                           line=dict(color=HOLDER_COLOR, width=3)),
                   name="người cầm bóng", hoverinfo="skip"),
        go.Scatter(x=off[:, 0], y=off[:, 1], mode="markers", marker=dict(size=13, color=OFFENSE_COLOR),
                   name="tấn công", hoverinfo="skip"),
        go.Scatter(x=de[:, 0], y=de[:, 1], mode="markers", marker=dict(size=13, color=DEFENSE_COLOR),
                   name="phòng thủ", hoverinfo="skip"),
        go.Scatter(x=[ball[0]], y=[ball[1]], mode="markers", marker=dict(size=9, color=BALL_COLOR),
                   name="bóng", hoverinfo="skip"),
    ]


def court_animation(traj: np.ndarray, holder: np.ndarray, title: str = "") -> go.Figure:
    """Animated court (94 x 50 ft), FPS frames per second, at most MAX_FRAMES frames; holder ringed."""
    n = min(len(traj), MAX_FRAMES)
    fig = go.Figure(data=_frame_traces(traj, holder, 0))
    _court(fig)
    # faint full paths of the ball, for context
    fig.add_trace(go.Scatter(x=traj[:n, 10, 0], y=traj[:n, 10, 1], mode="lines",
                             line=dict(color=BALL_COLOR, width=1, dash="dot"), opacity=0.4,
                             name="đường bóng", hoverinfo="skip"))
    fig.frames = [go.Frame(data=_frame_traces(traj, holder, k), traces=[0, 1, 2, 3], name=str(k)) for k in range(n)]
    ms = int(1000 / FPS)
    fig.update_layout(
        title=title, height=470, margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(range=[-2, COURT_LENGTH_FT + 2], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[-2, COURT_WIDTH_FT + 2], showgrid=False, zeroline=False, showticklabels=False,
                   scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", y=-0.05),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=1.08, showactive=False, buttons=[
            dict(label="▶", method="animate",
                 args=[None, dict(frame=dict(duration=ms, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="❚❚", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
        ])],
        sliders=[dict(active=0, x=0.08, len=0.92, y=1.08, currentvalue=dict(visible=False),
                      steps=[dict(method="animate", label="", args=[[str(k)], dict(mode="immediate",
                              frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for k in range(n)])],
    )
    return fig


def shap_waterfall(wf: dict, rest_label: str, title: str) -> go.Figure:
    """Horizontal waterfall: base value, top features, then the rest summed (log-odds of one class)."""
    labels = [it["vi_name"] for it in wf["items"]] + [rest_label]
    deltas = [it["shap"] for it in wf["items"]] + [wf["rest"]]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels[::-1], x=deltas[::-1], base=wf["expected_value"],
        measure=["relative"] * len(deltas),
        increasing=dict(marker=dict(color="#C8582A")), decreasing=dict(marker=dict(color="#2A78C8")),
        hoverinfo="skip", textinfo="none",
    ))
    fig.update_layout(title=title, height=60 + 34 * len(labels), margin=dict(l=10, r=10, t=40, b=10),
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
    fig.update_layout(title=title, height=300, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(title="hiệu (điểm %)"), yaxis=dict(autorange="reversed"), showlegend=False)
    return fig
