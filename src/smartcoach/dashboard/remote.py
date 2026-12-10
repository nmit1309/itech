"""Bundle dashboard cho Streamlit Community Cloud (hướng B): bundle chứa nhãn người nên không nằm trong git.
Nó được đóng gói thành một file zip (scripts/pack_cloud_bundle.py) và để ở chỗ lưu trữ riêng tư. Khi app khởi động
trên Cloud, ensure_bundle() tải file về, kiểm sha256, rồi giải nén vào repo (outputs/dashboard_bundle,
outputs/llm/cache). Trên máy có sẵn bundle thì không làm gì.

Cấu hình (biến môi trường hoặc Streamlit secrets, cùng tên):
- SMARTCOACH_BUNDLE_URL     URL tải file zip. Release asset của repo GitHub riêng tư:
                            https://api.github.com/repos/<owner>/<repo>/releases/assets/<asset_id>
- SMARTCOACH_BUNDLE_TOKEN   (tùy chọn) token chỉ đọc; gửi dạng "Authorization: Bearer <token>"
- SMARTCOACH_BUNDLE_SHA256  sha256 của file zip (bắt buộc khi có URL): file khác thì từ chối, không giải nén
"""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path
from typing import Callable, Optional

from smartcoach.dashboard.bundle import BUNDLE_DIR, ROOT

# chỉ những thư mục này được giải nén vào repo (chặn zip-slip và file lạ)
ALLOWED_PREFIXES = ("outputs/dashboard_bundle/", "outputs/llm/cache/", "data/real/")
KEYS = ("SMARTCOACH_BUNDLE_URL", "SMARTCOACH_BUNDLE_TOKEN", "SMARTCOACH_BUNDLE_SHA256")


class RemoteBundleError(RuntimeError):
    pass


def setting(name: str) -> Optional[str]:
    """Biến môi trường trước, rồi Streamlit secrets; không có thì None."""
    v = os.environ.get(name)
    if v:
        return v.strip()
    try:
        import streamlit as st
        v = st.secrets.get(name)
    except Exception:   # không có secrets.toml
        return None
    return str(v).strip() if v else None


def _download(url: str, token: Optional[str]) -> bytes:
    import requests   # có sẵn cùng streamlit; bỏ header Authorization khi chuyển hướng sang host khác (S3 của GitHub)
    headers = {"Accept": "application/octet-stream", "User-Agent": "smartcoach-dashboard"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = requests.get(url, headers=headers, timeout=120)
    if r.status_code != 200:
        raise RemoteBundleError(f"tải bundle thất bại: HTTP {r.status_code} (kiểm tra URL và token trong Secrets)")
    return r.content


def extract(data: bytes, sha256: str, root: Path = ROOT) -> list:
    """Kiểm sha256 rồi giải nén các file thuộc ALLOWED_PREFIXES vào root. Trả về danh sách đường dẫn đã ghi."""
    got = hashlib.sha256(data).hexdigest()
    if got != sha256.lower():
        raise RemoteBundleError(f"sha256 của file tải về ({got[:12]}…) khác SMARTCOACH_BUNDLE_SHA256")
    root = Path(root).resolve()
    written = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            dest = (root / name).resolve()
            if not name.startswith(ALLOWED_PREFIXES) or ".." in name.split("/") or root not in dest.parents:
                raise RemoteBundleError(f"file không được phép trong zip: {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(info))
            written.append(name)
    return written


def ensure_bundle(bundle_dir: Path = BUNDLE_DIR, root: Path = ROOT,
                  get: Callable[[str], Optional[str]] = setting,
                  download: Callable[[str, Optional[str]], bytes] = _download) -> bool:
    """True nếu vừa tải và giải nén; False nếu bundle đã có hoặc không cấu hình URL (chạy trên máy)."""
    if os.environ.get("SMARTCOACH_BUNDLE") or (Path(bundle_dir) / "manifest.json").exists():
        return False
    url = get("SMARTCOACH_BUNDLE_URL")
    if not url:
        return False
    sha = get("SMARTCOACH_BUNDLE_SHA256")
    if not sha:
        raise RemoteBundleError("thiếu SMARTCOACH_BUNDLE_SHA256 trong Secrets")
    extract(download(url, get("SMARTCOACH_BUNDLE_TOKEN")), sha, root)
    if not (Path(bundle_dir) / "manifest.json").exists():
        raise RemoteBundleError("zip không chứa outputs/dashboard_bundle/manifest.json")
    return True
