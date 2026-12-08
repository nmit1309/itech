"""Kiểm môi trường khi khởi động script demo (D50): chỉ dùng thư viện chuẩn, gọi TRƯỚC mọi import của gói ngoài.

- Không chạy trong venv (sys.prefix == sys.base_prefix): in cảnh báo rõ ràng kèm đường dẫn Python đang dùng.
- Thiếu gói: in tên gói pip và lệnh cài, không in traceback; mã thoát 2.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Dict, List

# module import -> pip package
DEMO_MODULES: Dict[str, str] = {
    "yaml": "pyyaml", "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
    "streamlit": "streamlit", "plotly": "plotly",
}
INSTALL_CMD = ("python -m pip install -r requirements-lock.txt "
               "--extra-index-url https://download.pytorch.org/whl/cpu && python -m pip install -e .")


def in_venv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def missing(modules: Dict[str, str] = DEMO_MODULES) -> List[str]:
    return [pkg for mod, pkg in modules.items() if importlib.util.find_spec(mod) is None]


def check(modules: Dict[str, str] = DEMO_MODULES) -> int:
    """0 when every package imports (a warning only when outside a venv), 2 when a package is missing."""
    if not in_venv():
        print(f"CẢNH BÁO: không chạy trong venv (Python: {sys.executable}). Activate .venv của repo trước: "
              "PowerShell .venv\\Scripts\\Activate.ps1, Git Bash source .venv/Scripts/activate.")
    miss = missing(modules)
    if miss:
        print(f"dừng: thiếu gói {', '.join(miss)} trong môi trường {sys.prefix}.")
        print(f"Cài (trong thư mục repo, đã activate venv): {INSTALL_CMD}")
        return 2
    return 0
