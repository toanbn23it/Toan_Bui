from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import load_config, resolve_path
from src.data_loader import load_raw_data
from src.models.train import train_model
from src.risk_rules import add_risk_target

try:
    # Thu vien Plotly dung de ve bieu do tuong tac neu moi truong da cai dat.
    import plotly.express as px
except ModuleNotFoundError:
    # Neu chua cai Plotly, ung dung se fallback sang chart mac dinh cua Streamlit.
    px = None


# Thu tu va mau sac hien thi cho 3 muc rui ro tren dashboard.
RISK_ORDER = ["Low", "Medium", "High"]
RISK_COLORS = {"Low": "#2e7d32", "Medium": "#f59e0b", "High": "#c62828"}


def apply_theme() -> None:
    # Them CSS tuy bien de dashboard gon, de doc va phu hop voi bai toan nong san.
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }
        [data-testid="stSidebar"] {
            background: #f7f9f4;
            border-right: 1px solid #dfe7d8;
        }
        .app-header {
            border-bottom: 1px solid #dfe7d8;
            padding: 0 0 1rem 0;
            margin-bottom: 1rem;
        }
        .app-title {
            font-size: 2rem;
            font-weight: 750;
            color: #1f3d2b;
            margin: 0;
            letter-spacing: 0;
        }
        .app-subtitle {
            color: #52605a;
            margin-top: .35rem;
            max-width: 880px;
        }
        .section-title {
            color: #25352d;
            font-size: 1.05rem;
            font-weight: 700;
            margin: .6rem 0 .4rem 0;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8dc;
            border-radius: 8px;
            padding: .8rem .9rem;
            box-shadow: 0 1px 2px rgba(31, 61, 43, .05);
        }
        div[data-testid="stMetricLabel"] {
            color: #59645f;
        }
        div[data-testid="stMetricValue"] {
            color: #1f3d2b;
        }
        .risk-high {
            background: #fff1f0;
            border-left: 4px solid #c62828;
            padding: .8rem 1rem;
            border-radius: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_metrics(config: dict) -> dict | None:
    # Doc file metrics.json duoc tao sau khi train model.
    metrics_path = resolve_path(config["models"]["metrics_path"])
    if Path(metrics_path).exists() and Path(metrics_path).stat().st_size > 0:
        with Path(metrics_path).open("r", encoding="utf-8") as file:
            return json.load(file)
    return None


def filter_data(df: pd.DataFrame, risk_col: str) -> pd.DataFrame:
    # Tao bo loc ben sidebar de nguoi dung xem du lieu theo tung nhom quan tam.
    with st.sidebar:
        st.header("Bộ lọc dữ liệu")
        crops = st.multiselect(
            "Loại nông sản",
            sorted(df["crop_type"].dropna().unique()),
            default=sorted(df["crop_type"].dropna().unique()),
        )
        regions = st.multiselect(
            "Khu vực",
            sorted(df["region"].dropna().unique()),
            default=sorted(df["region"].dropna().unique()),
        )
        risk_levels = st.multiselect(
            "Mức rủi ro",
            RISK_ORDER,
            default=RISK_ORDER,
        )
        max_delay = float(df["transport_delay_hours"].max())
        delay_range = st.slider(
            "Khoảng trễ vận chuyển (giờ)",
            0.0,
            max_delay,
            (0.0, max_delay),
        )

    # Ap dung dong thoi cac dieu kien loc len DataFrame.
    filtered = df[
        df["crop_type"].isin(crops)
        & df["region"].isin(regions)
        & df[risk_col].isin(risk_levels)
        & df["transport_delay_hours"].between(delay_range[0], delay_range[1])
    ]
    return filtered


def render_header() -> None:
    # Hien thi tieu de va mo ta ngan gon cua dashboard.
    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">Hệ thống dự đoán rủi ro chuỗi cung ứng nông sản</h1>
            <div class="app-subtitle">
                Theo dõi chất lượng lô hàng, nhận diện rủi ro vận hành và ưu tiên các lô cần xử lý trước.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(df: pd.DataFrame, risk_col: str) -> None:
    # Tinh cac chi so tong quan de hien thi o dau trang.
    high_count = int((df[risk_col] == "High").sum())
    avg_loss = df["spoilage_loss_%"].mean()
    avg_delay = df["transport_delay_hours"].mean()
    # Loi nhuan uoc tinh = bien gia * san luong sau hao hut.
    avg_profit = (
        (df["final_market_price_per_kg"] - df["input_cost_per_kg"])
        * df["yield_quantity_kg"]
        * (1 - df["spoilage_loss_%"] / 100)
    ).mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số lô đang theo dõi", f"{len(df):,}")
    c2.metric("Lô rủi ro cao", f"{high_count:,}")
    c3.metric("Hao hụt trung bình", f"{avg_loss:.2f}%")
    c4.metric("Lợi nhuận ước tính/lô", f"{avg_profit:,.0f}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Loại nông sản", df["crop_type"].nunique())
    c6.metric("Khu vực", df["region"].nunique())
    c7.metric("Trễ vận chuyển TB", f"{avg_delay:.2f} giờ")
    c8.metric("Hiệu quả logistics TB", f"{df['logistics_efficiency_score'].mean():.2f}")


def render_charts(df: pd.DataFrame, risk_col: str) -> None:
    # Khu vuc bieu do giup nhin nhanh phan bo rui ro va cac yeu to van hanh.
    left, right = st.columns([1.05, 1])

    # Dem so lo theo tung muc rui ro, giu dung thu tu Low -> Medium -> High.
    risk_counts = (
        df[risk_col]
        .value_counts()
        .reindex(RISK_ORDER, fill_value=0)
        .rename_axis("risk")
        .reset_index(name="count")
    )

    with left:
        st.markdown('<div class="section-title">Phân bố mức rủi ro</div>', unsafe_allow_html=True)
        if px:
            # Bieu do cot Plotly cho phep hover va hien thi mau theo muc rui ro.
            fig = px.bar(
                risk_counts,
                x="risk",
                y="count",
                color="risk",
                color_discrete_map=RISK_COLORS,
                labels={"risk": "Mức rủi ro", "count": "Số lô"},
            )
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
            st.plotly_chart(fig, width="stretch")
        else:
            # Fallback khi chua cai Plotly.
            st.bar_chart(risk_counts.set_index("risk"), width="stretch")

    with right:
        st.markdown('<div class="section-title">Độ trễ vận chuyển và hao hụt</div>', unsafe_allow_html=True)
        if px:
            # Scatter plot cho thay quan he giua tre van chuyen, hao hut va muc rui ro.
            fig = px.scatter(
                df,
                x="transport_delay_hours",
                y="spoilage_loss_%",
                color=risk_col,
                size="yield_quantity_kg",
                color_discrete_map=RISK_COLORS,
                hover_data=["batch_id", "crop_type", "region", "quality_grade"],
                labels={
                    "transport_delay_hours": "Trễ vận chuyển (giờ)",
                    "spoilage_loss_%": "Hao hụt (%)",
                    risk_col: "Rủi ro",
                },
            )
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.scatter_chart(
                df,
                x="transport_delay_hours",
                y="spoilage_loss_%",
                color=risk_col,
                width="stretch",
            )

    lower_left, lower_right = st.columns([1, 1])
    with lower_left:
        st.markdown('<div class="section-title">Rủi ro theo khu vực</div>', unsafe_allow_html=True)
        # Pivot table de dem so lo theo khu vuc va muc rui ro.
        region_risk = (
            df.pivot_table(
                index="region",
                columns=risk_col,
                values="batch_id",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(columns=RISK_ORDER, fill_value=0)
            .sort_index()
        )
        st.bar_chart(region_risk, width="stretch")

    with lower_right:
        st.markdown('<div class="section-title">Hao hụt theo loại nông sản</div>', unsafe_allow_html=True)
        # Tinh ty le hao hut trung binh theo tung loai nong san.
        crop_loss = (
            df.groupby("crop_type", as_index=False)["spoilage_loss_%"]
            .mean()
            .sort_values("spoilage_loss_%", ascending=False)
        )
        if px:
            fig = px.bar(
                crop_loss,
                x="crop_type",
                y="spoilage_loss_%",
                labels={"crop_type": "Nông sản", "spoilage_loss_%": "Hao hụt TB (%)"},
                color="spoilage_loss_%",
                color_continuous_scale=["#2e7d32", "#f59e0b", "#c62828"],
            )
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
        else:
            st.bar_chart(crop_loss.set_index("crop_type"), width="stretch")


def render_priority_table(df: pd.DataFrame, risk_col: str) -> None:
    st.markdown('<div class="section-title">Lô cần ưu tiên xử lý</div>', unsafe_allow_html=True)
    priority = df.copy()
    # Diem uu tien ket hop hao hut, tre van chuyen, downtime va chi so resilience.
    priority["priority_score"] = (
        priority["spoilage_loss_%"] * 2.0
        + priority["transport_delay_hours"] * 1.5
        + priority["equipment_downtime_hours"]
        + (1 - priority["resilience_index"]) * 10
    )
    # Sap xep de cac lo High risk va priority_score cao nam tren cung.
    priority = priority.sort_values(
        [risk_col, "priority_score"],
        ascending=[True, False],
        key=lambda s: s.map({"High": 0, "Medium": 1, "Low": 2}) if s.name == risk_col else s,
    )
    st.dataframe(
        priority[
            [
                "batch_id",
                "crop_type",
                "region",
                "supply_chain_stage",
                risk_col,
                "risk_score",
                "priority_score",
                "transport_delay_hours",
                "spoilage_loss_%",
                "storage_duration_days",
                "resilience_index",
            ]
        ].head(30),
        width="stretch",
        hide_index=True,
    )

    # Neu co lo rui ro cao, hien thi canh bao rieng cho lo uu tien nhat.
    high_risk = priority[priority[risk_col] == "High"]
    if not high_risk.empty:
        worst = high_risk.iloc[0]
        st.markdown(
            f"""
            <div class="risk-high">
                <b>Cảnh báo ưu tiên:</b> lô {worst['batch_id']} tại khu vực {worst['region']}
                đang có rủi ro cao, hao hụt {worst['spoilage_loss_%']:.2f}% và trễ vận chuyển
                {worst['transport_delay_hours']:.2f} giờ.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_model_status(config: dict) -> None:
    # Hien thi accuracy va classification report cua lan train gan nhat.
    metrics = load_metrics(config)
    st.markdown('<div class="section-title">Trạng thái model</div>', unsafe_allow_html=True)
    if not metrics:
        st.info("Chưa có metrics. Hãy train model để tạo file đánh giá.")
        return

    left, right = st.columns([.35, .65])
    left.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    report = pd.DataFrame(metrics["classification_report"]).T
    right.dataframe(report.round(3), width="stretch")


def main() -> None:
    # Cau hinh trang Streamlit: tieu de, icon va layout rong.
    st.set_page_config(
        page_title="Agri Supply Chain Risk",
        page_icon="ASC",
        layout="wide",
    )
    apply_theme()

    # Nap cau hinh, doc du lieu va tao nhan risk_level/risk_score cho dashboard.
    config = load_config()
    df = add_risk_target(load_raw_data(config))
    risk_col = config["data"]["target"]

    with st.sidebar:
        st.header("Vận hành model")
        # Cho phep train lai model truc tiep tu dashboard khi du lieu hoac rule thay doi.
        if st.button("Train lại model", type="primary", width="stretch"):
            with st.spinner("Đang huấn luyện model..."):
                metrics = train_model()
            st.success(f"Hoàn tất. Accuracy: {metrics['accuracy']:.3f}")

    # Render cac khoi chinh cua dashboard theo thu tu: loc du lieu, KPI, bieu do, bang, metrics.
    filtered = filter_data(df, risk_col)
    render_header()
    render_metrics(filtered, risk_col)
    render_charts(filtered, risk_col)
    render_priority_table(filtered, risk_col)

    with st.expander("Xem dữ liệu chi tiết"):
        st.dataframe(filtered.head(500), width="stretch", hide_index=True)

    render_model_status(config)


if __name__ == "__main__":
    main()
