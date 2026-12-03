"""Giai đoạn 4: dashboard nhận diện chiến thuật (chỉ hiển thị, khám phá).

Chạy: streamlit run app/streamlit_app.py
Logic nằm ở smartcoach.dashboard; file này chỉ gọi và hiển thị.
"""

import streamlit as st

from smartcoach.dashboard import (
    DashboardDataError,
    DashboardPaths,
    distribution,
    filter_by_confidence,
    game_table,
    load_table,
    load_trajectories,
    possession_probs,
)
from smartcoach.dashboard import plots, text


@st.cache_data(show_spinner="Đang nạp dự đoán...")
def get_table(paths: DashboardPaths):
    return load_table(paths)


@st.cache_resource(show_spinner="Đang nạp tensor quỹ đạo...")
def get_trajectories(path):
    return load_trajectories(path)


def main() -> None:
    st.set_page_config(page_title=text.PAGE_TITLE, layout="wide")
    st.title(text.TITLE)
    for c in text.CAVEATS:
        st.warning(c)
    st.caption(text.SUBTITLE)

    paths = DashboardPaths.from_env()
    try:
        table = get_table(paths)
    except DashboardDataError as e:
        st.error(f"Không nạp được dữ liệu: {e}")
        st.stop()

    games = sorted(table["game_id"].unique())

    # (a) bảng possession theo trận
    st.header("Possession theo trận")
    game = st.selectbox("Trận", games, key="game")
    gt = game_table(table, game)
    st.caption(text.FORCED_NOTE + " " + text.WEAK_NOTE)
    st.caption(text.EXCLUDED_NOTE.format(n=int(table["excluded_from_fit"].sum())))
    st.dataframe(gt, hide_index=True, width="stretch",
                 column_config={"độ tin cậy": st.column_config.NumberColumn(format="%.3f")})

    # (b) chi tiết 1 possession
    st.header("Chi tiết possession")
    pid = st.selectbox("Possession", gt["possession_id"].tolist(), key="possession")
    row = table.loc[table["possession_id"] == pid].iloc[0]
    st.write(
        f"Ép chọn: **{row['tactic']}** (độ tin cậy {row['confidence']:.3f}); "
        f"nhãn weak (nhãn luật): {row['weak_label']}; fold {int(row['fold'])}"
        + ("; đã gán tay, loại khỏi fit, dự đoán vẫn là ngoài fold" if row["excluded_from_fit"] else "")
    )
    p5, p4 = possession_probs(row)
    c1, c2 = st.columns(2)
    c1.plotly_chart(plots.prob_bar(p5, "p5: 5 lớp (gồm ambiguous)"), width="stretch")
    c2.plotly_chart(plots.prob_bar(p4, "p4: 4 lớp (chuẩn hóa lại)"), width="stretch")
    if st.checkbox("Vẽ quỹ đạo 10 cầu thủ + bóng", key="show_traj"):
        try:
            trajs = get_trajectories(paths.possessions)
        except DashboardDataError as e:
            st.error(str(e))
        else:
            if pid in trajs:
                st.caption(text.TRAJ_NOTE)
                st.plotly_chart(plots.trajectory_figure(trajs[pid], pid), width="stretch")
            else:
                st.info(f"Không có tensor cho {pid}.")

    # (c) phân bố
    st.header("Phân bố chiến thuật ép chọn")
    st.caption(text.DIST_NOTE)
    threshold = st.slider("Ngưỡng độ tin cậy tối thiểu", 0.0, 1.0, 0.0, 0.05, key="threshold")
    kept, dropped = filter_by_confidence(table, threshold)
    st.write(f"Giữ {len(kept)} / {len(table)} possession; bị lọc bỏ: **{dropped}**.")
    overall = distribution(kept.assign(all="tất cả"), "all")
    st.dataframe(overall.drop(columns="all"), hide_index=True,
                 column_config={"share": st.column_config.NumberColumn(format="%.3f")})
    t1, t2 = st.tabs(["Theo trận", "Theo đội tấn công"])
    with t1:
        st.plotly_chart(plots.distribution_bar(distribution(kept, "game_id"), "game_id", "Theo trận"),
                        width="stretch")
    with t2:
        st.plotly_chart(plots.distribution_bar(distribution(kept, "team"), "team", "Theo đội tấn công (pipeline)"),
                        width="stretch")


main()
