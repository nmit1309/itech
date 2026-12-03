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
