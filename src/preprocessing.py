from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config
from src.feature_engineering import ENGINEERED_NUMERIC_FEATURES, add_supply_chain_features
from src.risk_rules import add_risk_target


def clean_data(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    # Làm sạch dữ liệu cơ bản và tạo nhãn rủi ro nghiệp vụ.
    cfg = config or load_config()
    data = df.copy()
    id_column = cfg["data"]["id_column"]

    # Chuẩn hóa tên cột để tránh lỗi do khoảng trắng thừa.
    data.columns = [column.strip() for column in data.columns]
    # Tạo risk_score và risk_level từ các rule nghiệp vụ.
    data = add_risk_target(data)

    # Xóa trùng lặp theo batch_id nếu có, nếu không thì xóa trùng toàn dòng.
    if id_column in data.columns:
        data = data.drop_duplicates(subset=[id_column])
    else:
        data = data.drop_duplicates()

    return data


def build_feature_frame(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    # Tạo ma trận feature đầu vào cho model, không bao gồm id và target.
    cfg = config or load_config()
    target = cfg["data"]["target"]
    id_column = cfg["data"]["id_column"]

    data = clean_data(df, cfg)
    # Bổ sung các feature mới trước khi đưa vào model.
    data = add_supply_chain_features(data)

    # Loại bỏ các cột không dùng làm feature.
    drop_columns = [column for column in [target, id_column] if column in data.columns]
    return data.drop(columns=drop_columns)


def split_features_target(
    df: pd.DataFrame, config: dict | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    # Tách dữ liệu thành X gồm các feature và y là nhãn risk_level.
    cfg = config or load_config()
    target = cfg["data"]["target"]
    data = clean_data(df, cfg)

    if target not in data.columns:
        raise ValueError(f"Target column '{target}' is missing from the dataset.")

    # Dùng cùng logic feature engineering cho cả train và predict.
    features = build_feature_frame(data, cfg)
    labels = data[target]
    return features, labels


def build_preprocessor(config: dict | None = None) -> ColumnTransformer:
    # Tạo preprocessor gồm pipeline riêng cho biến số và biến phân loại.
    cfg = config or load_config()
    numeric_features = cfg["features"]["numeric"] + ENGINEERED_NUMERIC_FEATURES
    categorical_features = cfg["features"]["categorical"]

    # Biến số: điền missing value bằng median rồi chuẩn hóa scale.
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    # Biến phân loại: điền missing value phổ biến nhất rồi one-hot encoding.
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # ColumnTransformer áp dụng đúng pipeline cho đúng nhóm cột.
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
