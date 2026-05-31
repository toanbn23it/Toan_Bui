from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


# Thư mục gốc của project, dùng để resolve các đường dẫn tương đối trong config.
ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"


def resolve_path(path: str | Path) -> Path:
    # Nếu path đã là tuyệt đối thì giữ nguyên, nếu không thì nối với ROOT_DIR.
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return ROOT_DIR / candidate


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    # Đọc file YAML cấu hình để các module dùng chung đường dẫn, feature và target.
    config_path = resolve_path(path)
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)
