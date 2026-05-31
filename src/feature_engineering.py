from __future__ import annotations

import numpy as np
import pandas as pd


def add_supply_chain_features(df: pd.DataFrame) -> pd.DataFrame:
    # Tạo bản sao để không làm thay đổi DataFrame gốc.
    data = df.copy()

    # Biên lợi nhuận trên mỗi kg nông sản.
    data["profit_margin_per_kg"] = (
        data["final_market_price_per_kg"] - data["input_cost_per_kg"]
    )
    # Tổng thời gian gián đoạn do vận chuyển trễ và thiết bị downtime.
    data["delay_downtime_hours"] = (
        data["transport_delay_hours"] + data["equipment_downtime_hours"]
    )
    # Áp lực lưu kho tăng khi thời gian lưu kho và độ ẩm cao.
    data["storage_pressure_score"] = (
        data["storage_duration_days"] * data["moisture_content_%"] / 100
    )
    # Khối lượng hao hụt ước tính theo sản lượng và tỷ lệ hư hỏng.
    data["loss_quantity_kg"] = (
        data["yield_quantity_kg"] * data["spoilage_loss_%"] / 100
    )
    # Sản lượng còn lại sau hao hụt.
    data["net_yield_quantity_kg"] = (
        data["yield_quantity_kg"] - data["loss_quantity_kg"]
    )
    # Tương tác giữa nhiệt độ và thời gian lưu kho.
    data["temperature_storage_interaction"] = (
        data["avg_temperature_celsius"] * data["storage_duration_days"]
    )
    # Độ lệch giữa mức sử dụng tài nguyên và hiệu quả logistics.
    data["operational_efficiency_gap"] = (
        data["resource_utilization_%"] / 100 - data["logistics_efficiency_score"]
    )
    # Hao hụt đã điều chỉnh theo chỉ số chống chịu của chuỗi cung ứng.
    data["resilience_adjusted_loss"] = (
        data["spoilage_loss_%"] * (1 - data["resilience_index"])
    )
    # Doanh thu, chi phí và lợi nhuận ước tính cho từng lô.
    data["estimated_revenue"] = (
        data["net_yield_quantity_kg"] * data["final_market_price_per_kg"]
    )
    data["estimated_cost"] = (
        data["yield_quantity_kg"] * data["input_cost_per_kg"]
    )
    data["estimated_profit"] = data["estimated_revenue"] - data["estimated_cost"]
    data["profit_per_delay_hour"] = data["estimated_profit"] / np.maximum(
        data["delay_downtime_hours"], 0.1
    )

    return data


# Danh sách feature số được tạo thêm, dùng trong preprocessing.
ENGINEERED_NUMERIC_FEATURES = [
    "profit_margin_per_kg",
    "delay_downtime_hours",
    "storage_pressure_score",
    "loss_quantity_kg",
    "net_yield_quantity_kg",
    "temperature_storage_interaction",
    "operational_efficiency_gap",
    "resilience_adjusted_loss",
    "estimated_revenue",
    "estimated_cost",
    "estimated_profit",
    "profit_per_delay_hour",
]
