from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config, resolve_path


def get_raw_data_path(config: dict | None = None) -> Path:
    # Ưu tiên đọc dữ liệu trong data/raw; nếu file trống thì dùng file CSV mẫu ở thư mục gốc.
    cfg = config or load_config()
    raw_path = resolve_path(cfg["data"]["raw_path"])
    fallback_path = resolve_path(cfg["data"]["fallback_raw_path"])

    if raw_path.exists() and raw_path.stat().st_size > 0:
        return raw_path
    if fallback_path.exists() and fallback_path.stat().st_size > 0:
        return fallback_path

    raise FileNotFoundError(
        f"Cannot find a non-empty dataset at {raw_path} or {fallback_path}."
    )


def load_raw_data(config: dict | None = None) -> pd.DataFrame:
    # Load dữ liệu thô thành DataFrame để dùng cho EDA, training và dashboard.
    data_path = get_raw_data_path(config)
    return pd.read_csv(data_path)


def save_processed_data(df: pd.DataFrame, config: dict | None = None) -> Path:
    # Lưu dữ liệu sau xử lý để có thể kiểm tra lại hoặc dùng trong báo cáo.
    cfg = config or load_config()
    output_path = resolve_path(cfg["data"]["processed_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
