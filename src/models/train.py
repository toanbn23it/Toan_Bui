from __future__ import annotations

import argparse
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    # XGBoost là model mạnh cho dữ liệu bảng; nếu môi trường chưa cài thì bỏ qua.
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

from src.config import load_config
from src.data_loader import load_raw_data, save_processed_data
from src.preprocessing import clean_data
from src.preprocessing import build_preprocessor, split_features_target
from src.utils import save_joblib, save_json


def _build_classifier(random_state: int) -> VotingClassifier:
    # Tạo danh sách model con để ensemble bằng soft voting.
    estimators: list[tuple[str, Any]] = [
        (
            "random_forest",
            # Random Forest học tốt quan hệ phi tuyến và tương tác giữa các feature.
            RandomForestClassifier(
                n_estimators=250,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        (
            "logistic_regression",
            # Logistic Regression đóng vai trò baseline tuyến tính ổn định.
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
    ]

    if XGBClassifier is not None:
        # XGBoost được thêm vào ensemble khi thư viện có sẵn.
        estimators.append(
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=random_state,
                ),
            )
        )

    # Soft voting tổng hợp xác suất dự đoán của các model con.
    return VotingClassifier(estimators=estimators, voting="soft")


def train_model(config_path: str | None = None) -> dict[str, Any]:
    # Đọc cấu hình và random_state để kết quả train có thể tái lập.
    config = load_config(config_path) if config_path else load_config()
    random_state = config["project"]["random_state"]

    # Nạp dữ liệu raw, làm sạch và lưu bản processed để kiểm tra lại.
    df = load_raw_data(config)
    processed_df = clean_data(df, config)
    save_processed_data(processed_df, config)

    # Tách feature X và nhãn y, sau đó chia train/test theo tỷ lệ trong config.
    x, y = split_features_target(processed_df, config)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=config["data"]["test_size"],
        random_state=random_state,
        stratify=y,
    )

    # Pipeline đảm bảo preprocessing và classifier chạy cùng một luồng thống nhất.
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(config)),
            ("classifier", _build_classifier(random_state)),
        ]
    )
    pipeline.fit(x_train, y_train)

    # Đánh giá model trên tập test.
    predictions = pipeline.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "labels": sorted(pd.Series(y).dropna().unique().tolist()),
    }

    # Lưu model, preprocessor và metrics để app Streamlit sử dụng.
    save_joblib(pipeline, config["models"]["model_path"])
    save_joblib(pipeline.named_steps["preprocessor"], config["models"]["preprocessor_path"])
    save_json(metrics, config["models"]["metrics_path"])
    return metrics


def main() -> None:
    # Cho phép train từ command line: python -m src.models.train.
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to config YAML file.")
    args = parser.parse_args()

    metrics = train_model(args.config)
    print(f"Accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
