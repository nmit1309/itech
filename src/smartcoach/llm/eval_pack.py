"""Gói chấm câu giải thích cho hai người A, B (4B, mục 5), đúng theo configs/llm_eval_prereg.yaml.

- Mẫu: 35 pha demo không thuộc tuning_items, sắp theo sha256(possession_id + "llm-eval-v1") tăng dần, lấy 30 đầu.
  Danh sách tính lại phải trùng `human_rating.sample` của bản đăng ký trước, không trùng thì dừng.
- explanation: câu hiển thị (a) + (b) + (c) đọc từ cache demo (không gọi LLM, không sinh lại). Mục nào cache thiếu,
  hoặc entry lệch prompt_sha256/model/digest của bản đăng ký trước, thì dừng.
- facts: bản dễ đọc của facts loại (i); không có possession_id, nhãn người, nhóm demo hay tracking.
- Hai file cùng nội dung, khác thứ tự: numpy.random.default_rng(seed).permutation trên 30 mục theo thứ tự sample.
- Khóa (item_id -> possession_id, nguồn câu, nhóm demo, lớp) ở outputs/llm_eval/private/key.csv (gitignore).
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import yaml

from smartcoach.llm import client
from smartcoach.llm.facts import PossessionFacts, build_facts

PREREG = Path("configs/llm_eval_prereg.yaml")
SAMPLE_SALT = "llm-eval-v1"
ITEM_SALT = "llm-eval-v1-item"
SCORE_COLUMNS = ("score_dung_facts", "score_de_hieu", "score_khong_noi_qua", "ghi_chu")
KEY_COLUMNS = ("item_id", "possession_id", "source", "demo_group", "pred_class", "order_A", "order_B")
ENCODING = "utf-8-sig"   # Excel mở đúng tiếng Việt


class PackError(RuntimeError):
    pass


def load_prereg(root: Path) -> dict:
    return yaml.safe_load((root / PREREG).read_text(encoding="utf-8"))


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sample_ids(demo_ids: Sequence[str], tuning: Sequence[str], n: int) -> List[str]:
    pool = [p for p in demo_ids if p not in set(tuning)]
    return sorted(pool, key=lambda p: _h(p + SAMPLE_SALT))[:n]


def item_id(pid: str) -> str:
    return _h(pid + ITEM_SALT)[:8]


def readable_facts(f: PossessionFacts) -> str:
    probs = sorted(f.prob.items(), key=lambda kv: (-float(kv[1].replace(",", ".")), kv[0]))
    lines = [f"Lớp được model phân loại: {f.pred_class}",
             "Xác suất 5 lớp: " + "; ".join(f"{k} {v}" for k, v in probs),
             "Luật gán nhãn tự động: " + ("không đưa ra nhãn cho pha này" if f.weak_rule_empty
                                          else "có đưa ra nhãn cho pha này"),
             "5 đặc trưng có |SHAP| lớn nhất (xếp từ lớn tới nhỏ):"]
    for i, ft in enumerate(f.top_features, 1):
        unit = f" {ft.unit}" if ft.unit else ""
        lines.append(f"{i}. {ft.name}: {ft.value}{unit}, mức {ft.level}, SHAP {ft.shap} "
                     f"({ft.direction} khả năng model chọn lớp này)")
    lines.append("Cảnh báo lớp: " + (f.class_caveat or "không có"))
    return "\n".join(lines)


def _check_entry(pid: str, out: dict, frozen: dict) -> None:
    if out.get("shown_source") != client.SOURCE_CACHE:
        raise PackError(f"{pid}: không có trong cache demo (nguồn hiển thị {out.get('shown_source')})")
    for k in ("prompt_sha256", "provider", "model", "model_digest"):
        if str(out.get(k)) != str(frozen[k]):
            raise PackError(f"{pid}: cache {k}={out.get(k)} khác bản đăng ký trước ({frozen[k]})")


def build_items(b, cfg, prereg: dict) -> List[Dict[str, str]]:
    hr, frozen = prereg["human_rating"], prereg["frozen"]
    P = b.possessions[b.possessions["in_demo"]]
    ids = sample_ids(list(P["possession_id"]), prereg["items"]["tuning_items"], int(hr["n"]))
    if ids != list(hr["sample"]):
        raise PackError("mẫu tính lại khác danh sách trong bản đăng ký trước: dừng")
    group = dict(zip(P["possession_id"], P["demo_group"]))
    items = []
    for pid in ids:
        f = build_facts(b, "possession", pid)
        out = client.explain(f, cfg)
        _check_entry(pid, out, frozen)
        items.append({"item_id": item_id(pid), "possession_id": pid, "facts": readable_facts(f),
                      "explanation": out["text"], "source": out["source"], "demo_group": str(group[pid]),
                      "pred_class": f.pred_class})
    if len({it["item_id"] for it in items}) != len(items):
        raise PackError("item_id trùng")
    return items


def orders(n: int, seeds: Dict[str, int]) -> Dict[str, List[int]]:
    return {r: [int(i) for i in np.random.default_rng(int(s)).permutation(n)] for r, s in seeds.items()}


def _write(path: Path, header: Sequence[str], rows: List[Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=ENCODING, newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def write_packs(items: List[Dict[str, str]], prereg: dict, root: Path, overwrite: bool = False) -> Dict[str, Path]:
    packs = prereg["human_rating"]["packs"]
    cols = list(packs["columns"])
    if cols != ["item_id", "facts", "explanation", *SCORE_COLUMNS]:
        raise PackError(f"cột của bản đăng ký trước khác cột của script: {cols}")
    files = {Path(p).stem.split("_")[-1]: root / p for p in packs["files"]}   # rating_A.csv -> A
    key = root / packs["key"].split(" ")[0]
    if not overwrite:
        hit = [str(p) for p in [*files.values(), key] if p.exists()]
        if hit:
            raise PackError(f"đã có {hit}; gói đã phát thì không ghi đè (dùng --overwrite nếu chưa phát)")
    ords = orders(len(items), packs["shuffle_seed"])
    for r, path in files.items():
        _write(path, cols, [[items[i]["item_id"], items[i]["facts"], items[i]["explanation"], "", "", "", ""]
                            for i in ords[r]])
    pos = {r: {i: k + 1 for k, i in enumerate(o)} for r, o in ords.items()}
    _write(key, KEY_COLUMNS, [[it["item_id"], it["possession_id"], it["source"], it["demo_group"], it["pred_class"],
                               pos["A"][i], pos["B"][i]] for i, it in enumerate(items)])
    return {**files, "key": key}
