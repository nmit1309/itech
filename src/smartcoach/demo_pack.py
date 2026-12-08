"""Gói demo (4B, mục 4): outputs/dashboard_bundle/ + outputs/llm/cache/ -> outputs/demo_pack_<commit>.zip.

Gói CHỨA NHÃN NGƯỜI (trong bundle): chỉ chép tay giữa máy của nhóm, không chia sẻ công khai, không commit.
Zip tất định: thứ tự file cố định (demo_manifest.json đầu tiên, rồi các file theo đường dẫn), thời gian cố định
(1980-01-01 00:00:00), quyền file cố định, nén deflate mức 9. Cùng nội dung thì cùng byte (cùng phiên bản zlib).
demo_manifest.json: sha256 và cỡ từng file, commit, prompt_version, prompt_sha256, provider, model, model_digest.
Giải nén: chỉ nhận file dưới hai thư mục trên; kiểm sha256 từng file, kiểm prompt_sha256 / provider / model /
digest khớp configs/llm.yaml và code của bản clone; lệch thì dừng, không ghi gì.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
DIRS = ("outputs/dashboard_bundle", "outputs/llm/cache")
MANIFEST = "demo_manifest.json"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


class PackError(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_state(root: Path = ROOT) -> Dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                capture_output=True, text=True).stdout.strip())
    return {"commit": head, "dirty": dirty}


def llm_identity() -> Dict:
    """What a cache entry depends on, from the code and configs/llm.yaml of this checkout."""
    from smartcoach.llm.config import load_config
    from smartcoach.llm.prompt import PROMPT_SHA256, PROMPT_VERSION
    c = load_config()
    return {"prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "config_prompt_sha256": c.prompt_sha256,
            "provider": c.provider, "model": c.model, "model_digest": c.model_digest}


def collect(root: Path = ROOT) -> List[str]:
    files = []
    for d in DIRS:
        base = root / d
        if not base.is_dir():
            raise PackError(f"{d} không có: dựng bundle (scripts/build_dashboard_bundle.py) và cache "
                            "(scripts/build_llm_cache.py) trước")
        files += [p.relative_to(root).as_posix() for p in base.rglob("*") if p.is_file() and not p.name.endswith(".tmp")]
    return sorted(files)


def _info(name: str) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(name, date_time=FIXED_TIME)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 0
    zi.external_attr = 0o644 << 16
    return zi


def check_cache_entries(files: List[str], ident: Dict, root: Path = ROOT) -> List[str]:
    """Cache entries written under another prompt or model (they would be ignored by the dashboard)."""
    bad = []
    for f in files:
        if f.startswith("outputs/llm/cache/") and f.endswith(".json"):
            e = json.loads((root / f).read_text(encoding="utf-8"))
            if (e.get("prompt_sha256"), e.get("model"), e.get("model_digest")) != \
                    (ident["prompt_sha256"], ident["model"], ident["model_digest"]):
                bad.append(f)
    return bad


def pack(out_dir: Path = ROOT / "outputs", root: Path = ROOT, allow_dirty: bool = False) -> Path:
    ident = llm_identity()
    if ident["config_prompt_sha256"] != ident["prompt_sha256"]:
        raise PackError("configs/llm.yaml prompt_sha256 khác prompt trong code")
    gs = git_state(root)
    if gs["dirty"] and not allow_dirty:
        raise PackError("cây làm việc có file đã sửa chưa commit: commit trước (commit nằm trong tên gói)")
    files = collect(root)
    bad = check_cache_entries(files, ident, root)
    if bad:
        raise PackError(f"{len(bad)} mục cache lệch prompt_sha256/model/digest với config: {bad[:3]}")
    data = {f: (root / f).read_bytes() for f in files}
    man = {"commit": gs["commit"], "dirty": gs["dirty"],
           **{k: ident[k] for k in ("prompt_version", "prompt_sha256", "provider", "model", "model_digest")},
           "contains_human_labels": True,
           "files": {f: {"sha256": sha256_bytes(b), "bytes": len(b)} for f, b in data.items()}}
    out = Path(out_dir) / f"demo_pack_{gs['commit'][:7]}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(_info(MANIFEST), json.dumps(man, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8"),
                   compresslevel=9)
        for f in files:
            z.writestr(_info(f), data[f], compresslevel=9)
    out.write_bytes(buf.getvalue())
    return out


def _safe(name: str) -> bool:
    p = Path(name)
    return (not p.is_absolute() and ".." not in p.parts and "\\" not in name
            and any(name.startswith(d + "/") for d in DIRS))


def verify(zip_path: Path, ident: Optional[Dict] = None) -> Dict:
    """Check the pack without writing anything; returns the manifest. Raises PackError on any mismatch."""
    ident = ident or llm_identity()
    errs = []
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if MANIFEST not in names:
            raise PackError(f"thiếu {MANIFEST}")
        man = json.loads(z.read(MANIFEST).decode("utf-8"))
        listed = set(man["files"])
        inside = set(names) - {MANIFEST}
        for n in sorted(inside - listed):
            errs.append(f"file không có trong manifest: {n}")
        for n in sorted(listed - inside):
            errs.append(f"thiếu file: {n}")
        for n in sorted(inside):
            if not _safe(n):
                errs.append(f"đường dẫn không được phép: {n}")
        for n in sorted(listed & inside):
            if sha256_bytes(z.read(n)) != man["files"][n]["sha256"]:
                errs.append(f"sha256 lệch: {n}")
    for k in ("prompt_sha256", "provider", "model", "model_digest"):
        if man.get(k) != ident[k]:
            errs.append(f"{k} của gói ({man.get(k)}) khác bản clone ({ident[k]})")
    if ident["config_prompt_sha256"] != ident["prompt_sha256"]:
        errs.append("configs/llm.yaml prompt_sha256 khác prompt trong code của bản clone")
    if errs:
        raise PackError("; ".join(errs))
    return man


def unpack(zip_path: Path, root: Path = ROOT, overwrite: bool = False, ident: Optional[Dict] = None) -> Dict:
    man = verify(zip_path, ident)
    for d in DIRS:
        t = root / d
        if t.exists() and any(t.iterdir()) and not overwrite:
            raise PackError(f"{d} đã có dữ liệu: chạy lại với --overwrite để thay")
    stage = root / "outputs" / ".demo_unpack_tmp"
    if stage.exists():
        shutil.rmtree(stage)
    with zipfile.ZipFile(zip_path) as z:
        for n in man["files"]:
            p = stage / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(n))
    for d in DIRS:
        t = root / d
        if t.exists():
            shutil.rmtree(t)
        t.parent.mkdir(parents=True, exist_ok=True)
        (stage / d).replace(t)
    shutil.rmtree(stage)
    for n, meta in man["files"].items():   # check again on disk
        if sha256_bytes((root / n).read_bytes()) != meta["sha256"]:
            raise PackError(f"sha256 lệch sau khi ghi: {n}")
    return man
