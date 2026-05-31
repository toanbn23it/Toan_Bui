from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from src.config import resolve_path


def ensure_parent_dir(path: str | Path) -> Path:
    # Resolve đường dẫn và tạo thư mục cha nếu chưa tồn tại.
    output_path = resolve_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def save_joblib(obj: Any, path: str | Path) -> Path:
    # Lưu object Python như model hoặc preprocessor bằng joblib.
    output_path = ensure_parent_dir(path)
    joblib.dump(obj, output_path)
    return output_path


def load_joblib(path: str | Path) -> Any:
    # Đọc lại model/preprocessor đã lưu.
    return joblib.load(resolve_path(path))


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    # Lưu metrics hoặc cấu trúc dict khác ra JSON để dashboard đọc lại.
    output_path = ensure_parent_dir(path)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return output_path
