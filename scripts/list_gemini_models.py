"""4B-4: liệt kê model Gemini mà khóa API thấy được (models.list của google-genai).

Lệnh liệt kê không sinh nội dung và không tính vào hạn mức sinh. Không in, không ghi khóa ra đâu cả.
In mỗi model: tên, supported_actions, giới hạn token vào/ra, và cờ thinking nếu SDK trả về.
Với --flash: chỉ in model dòng Flash (không Flash-Lite, Pro, preview, experimental, image) hỗ trợ generateContent,
xếp theo số phiên bản giảm dần (quy tắc chọn model của prompt 4B).

Chạy: python scripts/list_gemini_models.py [--flash]   (GEMINI_API_KEY trong biến môi trường hoặc
.streamlit/secrets.toml)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# stdout chuyển ra file trên Windows mặc định cp1252: in tiếng Việt sẽ lỗi
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from smartcoach.llm.config import api_key  # noqa: E402

EXCLUDE = ("lite", "pro", "preview", "exp", "experimental", "image")


def version(name: str):
    """(3, 8) cho gemini-3.8-flash; so theo bộ số nguyên để 3.10 đứng trên 3.9."""
    m = re.search(r"gemini-(\d+(?:\.\d+)*)", name)
    return tuple(int(x) for x in m.group(1).split(".")) if m else (-1,)


def eligible_flash(name: str, actions) -> bool:
    n = name.lower().removeprefix("models/")
    if not n.startswith("gemini-") or "flash" not in n:
        return False
    if any(x in n for x in EXCLUDE):
        return False
    return "generateContent" in (actions or [])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--flash", action="store_true", help="chỉ model Flash hợp lệ theo quy tắc chọn")
    args = ap.parse_args(argv)
    from google import genai

    key = api_key("GEMINI_API_KEY")
    c = genai.Client(api_key=key) if key else genai.Client()
    rows = []
    for m in c.models.list():
        actions = list(getattr(m, "supported_actions", None) or [])
        rows.append((m.name, actions, getattr(m, "input_token_limit", None), getattr(m, "output_token_limit", None),
                     getattr(m, "thinking", None), getattr(m, "version", None)))
    if args.flash:
        rows = sorted([r for r in rows if eligible_flash(r[0], r[1])], key=lambda r: (version(r[0]), r[0]), reverse=True)
    for name, actions, tin, tout, thinking, ver in rows:
        print(f"{name}\n    version={ver} in={tin} out={tout} thinking={thinking}\n    actions={actions}")
    print(f"{len(rows)} model")


if __name__ == "__main__":
    main()
