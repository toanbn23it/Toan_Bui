from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import load_config, resolve_path
from src.models.predict import predict_one


# Cau hinh ten hien thi, mau chu va mau nen cho tung muc rui ro.
RISK_STYLES = {
    "High": ("Rủi ro cao", "#c62828", "#fff1f0"),
    "Medium": ("Rủi ro trung bình", "#b45309", "#fff7e6"),
    "Low": ("Rủi ro thấp", "#2e7d32", "#edf7ed"),
}


def apply_theme() -> None:
    # CSS rieng cho trang du doan: form gon, ket qua noi bat, khuyen nghi de doc.
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }
        [data-testid="stSidebar"] {
            background: #f7f9f4;
            border-right: 1px solid #dfe7d8;
        }
        .page-title {
            color: #1f3d2b;
            font-size: 1.9rem;
            font-weight: 750;
            margin-bottom: .25rem;
        }
        .page-subtitle {
            color: #59645f;
            margin-bottom: 1rem;
        }
        .form-band {
            border-top: 1px solid #dfe7d8;
            padding-top: .8rem;
            margin-top: .4rem;
        }
        .result-box {
            border-radius: 8px;
            padding: 1rem 1.1rem;
            border: 1px solid rgba(31, 61, 43, .12);
            margin-bottom: .75rem;
        }
        .result-title {
            font-size: 1.25rem;
            font-weight: 750;
            margin-bottom: .2rem;
        }
        .action-item {
            background: #ffffff;
            border: 1px solid #e2e8dc;
            border-radius: 8px;
            padding: .7rem .85rem;
            margin-bottom: .5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_payload() -> dict:
    # Tao form nhap lieu va gom tat ca gia tri thanh payload dung schema cua model.
    st.markdown('<div class="form-band"></div>', unsafe_allow_html=True)
    identity, operation, economics = st.tabs(
        ["Thông tin lô", "Vận hành và bảo quản", "Kinh tế và chất lượng"]
    )

    with identity:
        # Nhom thong tin dinh danh va boi canh cua lo nong san.
        c1, c2, c3 = st.columns(3)
        batch_id = c1.text_input("Mã lô", value="MANUAL_INPUT")
        crop_type = c2.selectbox("Loại nông sản", ["Wheat", "Rice", "Maize", "Barley"])
        region = c3.selectbox("Khu vực", ["North", "South", "East", "West"])

        c4, c5, c6 = st.columns(3)
        season = c4.selectbox("Mùa vụ", ["Kharif", "Rabi", "Zaid"])
        supply_chain_stage = c5.selectbox(
            "Khâu chuỗi cung ứng",
            ["Farm", "Storage", "Processing", "Distribution", "Retail"],
        )
        climate_risk_level = c6.selectbox("Rủi ro khí hậu", ["Low", "Medium", "High"])

    with operation:
        # Nhom bien van hanh va bao quan tac dong truc tiep den rui ro.
        c1, c2, c3 = st.columns(3)
        yield_quantity_kg = c1.number_input("Sản lượng (kg)", min_value=0.0, value=550.0)
        moisture_content = c2.number_input(
            "Độ ẩm (%)", min_value=0.0, max_value=100.0, value=12.5
        )
        avg_temperature = c3.number_input("Nhiệt độ trung bình (C)", value=30.0)

        c4, c5, c6 = st.columns(3)
        transport_delay = c4.number_input("Trễ vận chuyển (giờ)", min_value=0.0, value=1.0)
        equipment_downtime = c5.number_input("Downtime thiết bị (giờ)", min_value=0.0, value=0.5)
        storage_duration = c6.number_input("Thời gian lưu kho (ngày)", min_value=0, value=15)

    with economics:
        # Nhom bien kinh te va chat luong de model danh gia muc do uu tien xu ly.
        c1, c2, c3 = st.columns(3)
        quality_grade = c1.selectbox("Chất lượng", ["A", "B", "C"])
        spoilage_loss = c2.number_input(
            "Hao hụt (%)", min_value=0.0, max_value=100.0, value=4.0
        )
        resilience_index = c3.slider("Chỉ số chống chịu", 0.0, 1.0, 0.65)

        c4, c5, c6 = st.columns(3)
        resource_utilization = c4.number_input(
            "Sử dụng tài nguyên (%)", min_value=0.0, max_value=100.0, value=75.0
        )
        logistics_efficiency = c5.slider("Hiệu quả logistics", 0.0, 1.0, 0.55)
        input_cost = c6.number_input("Chi phí đầu vào/kg", min_value=0.0, value=5.5)

        market_price = st.number_input("Giá bán/kg", min_value=0.0, value=10.5)

    # Ten key trong payload phai khop voi ten cot trong du lieu train.
    return {
        "batch_id": batch_id,
        "crop_type": crop_type,
        "region": region,
        "season": season,
        "yield_quantity_kg": yield_quantity_kg,
        "moisture_content_%": moisture_content,
        "avg_temperature_celsius": avg_temperature,
        "transport_delay_hours": transport_delay,
        "equipment_downtime_hours": equipment_downtime,
        "storage_duration_days": storage_duration,
        "quality_grade": quality_grade,
        "spoilage_loss_%": spoilage_loss,
        "supply_chain_stage": supply_chain_stage,
        "resilience_index": resilience_index,
        "resource_utilization_%": resource_utilization,
        "logistics_efficiency_score": logistics_efficiency,
        "climate_risk_level": climate_risk_level,
        "input_cost_per_kg": input_cost,
        "final_market_price_per_kg": market_price,
    }


def render_result(result: dict) -> None:
    # Lay nhan rui ro va style tu bang cau hinh RISK_STYLES.
    risk = result["predicted_risk"]
    label, color, background = RISK_STYLES.get(risk, (risk, "#25352d", "#f7f9f4"))
    confidence = result.get("risk_confidence", 0)

    # Hien thi hop ket qua noi bat voi mau theo muc rui ro.
    st.markdown(
        f"""
        <div class="result-box" style="background:{background}; border-left: 5px solid {color};">
            <div class="result-title" style="color:{color};">{label}</div>
            <div>Mức dự đoán: <b>{risk}</b></div>
            <div>Độ tin cậy: <b>{confidence:.2%}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Cac metric nhanh giup nguoi dung hieu vi sao lo co rui ro.
    c1, c2, c3 = st.columns(3)
    c1.metric("Trễ vận chuyển", f"{result['transport_delay_hours']:.2f} giờ")
    c2.metric("Hao hụt", f"{result['spoilage_loss_%']:.2f}%")
    estimated_margin = result["final_market_price_per_kg"] - result["input_cost_per_kg"]
    c3.metric("Biên giá/kg", f"{estimated_margin:.2f}")

    # Khuyen nghi duoc sinh trong src/models/predict.py theo tung muc rui ro.
    st.subheader("Khuyến nghị tối ưu hóa")
    for action in result["recommended_actions"].split(" | "):
        st.markdown(f'<div class="action-item">{action}</div>', unsafe_allow_html=True)

    # Neu model tra ve xac suat, ve bieu do xac suat cho tung lop Low/Medium/High.
    probability_cols = [col for col in result if col.startswith("probability_")]
    if probability_cols:
        probabilities = pd.DataFrame(
            {
                "risk": [col.replace("probability_", "") for col in probability_cols],
                "probability": [result[col] for col in probability_cols],
            }
        ).set_index("risk")
        st.subheader("Xác suất theo từng mức rủi ro")
        st.bar_chart(probabilities, width="stretch")

    # Bang chi tiet de kiem tra toan bo input va output sau du doan.
    with st.expander("Chi tiết kết quả"):
        st.dataframe(pd.DataFrame([result]), width="stretch", hide_index=True)


def main() -> None:
    # Cau hinh trang con Prediction trong ung dung Streamlit.
    st.set_page_config(page_title="Dự đoán rủi ro", page_icon="ASC", layout="wide")
    apply_theme()

    st.markdown('<div class="page-title">Dự đoán rủi ro cho lô nông sản</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Nhập thông tin vận hành, bảo quản và kinh tế để nhận mức rủi ro cùng khuyến nghị xử lý.</div>',
        unsafe_allow_html=True,
    )

    # Kiem tra model da ton tai truoc khi cho nguoi dung du doan.
    config = load_config()
    model_path = resolve_path(config["models"]["model_path"])

    if not model_path.exists() or model_path.stat().st_size == 0:
        st.warning("Chưa có model đã train. Hãy chạy `python main.py` hoặc train lại model ở trang chính.")
        st.stop()

    payload = build_payload()

    left, right = st.columns([.2, .8])
    with left:
        submitted = st.button("Dự đoán", type="primary", width="stretch")
    with right:
        st.caption("Kết quả dùng model đã train trong thư mục `models`.")

    # Khi nguoi dung bam nut, goi model va render ket qua.
    if submitted:
        result = predict_one(payload, config)
        render_result(result)


if __name__ == "__main__":
    main()
