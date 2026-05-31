from __future__ import annotations

import numpy as np
import pandas as pd


# Tên cột nhãn và điểm rủi ro được tạo thêm trong dữ liệu.
RISK_LABEL_COLUMN = "risk_level"
RISK_SCORE_COLUMN = "risk_score"


def _clip(series: pd.Series, lower: float = 0.0, upper: float = 1.0) -> pd.Series:
    # Giới hạn giá trị trong khoảng 0-1 để các yếu tố rủi ro không vượt ngưỡng.
    return series.clip(lower=lower, upper=upper)


def calculate_risk_score(df: pd.DataFrame) -> pd.Series:
    # Quy đổi mức rủi ro khí hậu dạng chữ thành điểm số.
    climate = df["climate_risk_level"].map({"Low": 0.0, "Medium": 0.5, "High": 1.0})
    climate = climate.fillna(0.5)

    # Công thức risk_score kết hợp hao hụt, trễ vận chuyển, downtime, lưu kho,
    # độ ẩm, nhiệt độ, khí hậu và resilience. Trọng số có thể điều chỉnh theo nghiệp vụ.
    score = 100 * (
        0.22 * _clip(df["spoilage_loss_%"] / 10)
        + 0.16 * _clip(df["transport_delay_hours"] / 5)
        + 0.12 * _clip(df["equipment_downtime_hours"] / 4)
        + 0.12 * _clip(df["storage_duration_days"] / 30)
        + 0.10 * _clip((df["moisture_content_%"] - 10) / 8)
        + 0.10 * _clip((df["avg_temperature_celsius"] - 25) / 15)
        + 0.10 * climate
        + 0.08 * (1 - df["resilience_index"])
    )
    return score.round(2)


def score_to_risk_level(score: pd.Series) -> pd.Series:
    # Chuyển risk_score thành 3 mức Low, Medium, High để train mô hình phân loại.
    return pd.cut(
        score,
        bins=[-np.inf, 35, 50, np.inf],
        labels=["Low", "Medium", "High"],
    ).astype(str)


def add_risk_target(df: pd.DataFrame) -> pd.DataFrame:
    # Thêm risk_score và risk_level vào DataFrame.
    data = df.copy()
    data[RISK_SCORE_COLUMN] = calculate_risk_score(data)
    data[RISK_LABEL_COLUMN] = score_to_risk_level(data[RISK_SCORE_COLUMN])
    return data
