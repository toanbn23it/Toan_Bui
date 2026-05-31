from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import load_config
from src.preprocessing import build_feature_frame
from src.utils import load_joblib


# Khuyến nghị vận hành theo từng mức rủi ro dự đoán.
RISK_ACTIONS = {
    "High": [
        "Rút ngắn thời gian lưu kho hoặc chuyển sang kênh tiêu thụ nhanh.",
        "Ưu tiên phương tiện vận chuyển ổn định nhiệt độ và theo dõi độ ẩm.",
        "Kiểm tra lại thiết bị ở khâu hiện tại để giảm downtime.",
    ],
    "Medium": [
        "Theo dõi thêm độ ẩm, thời gian lưu kho và độ trễ vận chuyển.",
        "Tối ưu lịch giao hàng theo lô có biên lợi nhuận cao hơn.",
    ],
    "Low": [
        "Duy trì lịch vận hành hiện tại.",
        "Có thể gom lô để tối ưu chi phí logistics nếu không tăng thời gian lưu kho.",
    ],
}


def predict_risk(records: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    # Đọc config và load pipeline model đã train từ thư mục models.
    cfg = config or load_config()
    model = load_joblib(cfg["models"]["model_path"])

    # Tạo feature frame đúng như lúc train để tránh lệch schema.
    features = build_feature_frame(records, cfg)

    # Dự đoán nhãn rủi ro Low/Medium/High.
    predictions = model.predict(features)
    result = records.copy()
    result["predicted_risk"] = predictions

    # Nếu model hỗ trợ predict_proba, lưu xác suất từng lớp và độ tin cậy cao nhất.
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        classes = model.classes_
        for index, label in enumerate(classes):
            result[f"probability_{label}"] = probabilities[:, index]
        result["risk_confidence"] = probabilities.max(axis=1)

    # Gắn khuyến nghị xử lý theo mức rủi ro đã dự đoán.
    result["recommended_actions"] = [
        " | ".join(RISK_ACTIONS.get(label, ["Cần chuyên gia vận hành đánh giá thêm."]))
        for label in predictions
    ]
    return result


def predict_one(payload: dict[str, Any], config: dict | None = None) -> dict[str, Any]:
    # Hàm tiện ích cho giao diện: nhận một dict input và trả về một dict kết quả.
    prediction = predict_risk(pd.DataFrame([payload]), config)
    return prediction.iloc[0].to_dict()
