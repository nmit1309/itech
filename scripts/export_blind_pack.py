"""
Phase 3.5b-0, part A5: blind re-labeling pack for a second annotator (to get Cohen's kappa).

60 possessions: 30 from rows 1-150 and 30 from rows 151-300 of the Stage 2 table, only rows matched to the
pipeline (their trajectory exists), stratified by the original final_label and spread over games; fixed seed.
The pack holds new random ids, a shuffled sheet, PNG/GIF drawn with the 3.4c renderers and a short guide.
Hidden: suggested_tactic, score_*, top_score, margin, needs_manual_review, final_label, note, game_id,
possession_id, quarter, clock. The key (new id <-> possession_id) is written to data/annotations/blind_key/.

Hand out ONLY data/annotations/blind_pack_v1/. data/annotations/ is gitignored.
"""

import argparse
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.labeling.stage2 import HALF_SPLIT, leak_problems, random_ids, select_blind, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SEED = 35050  # fixed before selection; recorded in the manifest
N_PER_HALF = 30
LABEL_COLUMN = "label"
GUIDE = """# Hướng dẫn gán nhãn kiểm tra (gói mù)

> **Người gán gói này KHÔNG được là người A hoặc người B** (hai người đã gán và rà chéo bảng 300 dòng). Gói này dùng để đo độ đồng thuận với một người độc lập (Sửa đổi 3, 03/12/2026).

Bạn gán **60 pha bóng**. Mỗi pha có một ID ngẫu nhiên (ví dụ `QABCD`), không cho biết trận, thời điểm hay nhãn của ai khác.
Gán theo những gì bạn thấy, **độc lập**: không xem bảng gán tay cũ, không hỏi người đã gán trước, không xem nhãn tự động.

## Bạn nhận được gì
- `gifs/<id>.gif`: pha bóng chạy lại ở tốc độ thật (5 hình/giây). **Nên xem GIF.**
- `images/<id>.png`: quỹ đạo cả pha. Xanh = tấn công, cam = phòng thủ, hồng đậm = bóng; vòng tròn rỗng = đầu, dấu x = cuối, mũi tên cách 1 giây.
- Đội tấn công luôn đánh sang phải, rổ bên phải, nửa sân tấn công tô nền xám.
- `sheet.csv`: điền cột `label` (bắt buộc) và `notes` (tùy chọn). Không đổi tên cột, không thêm/xóa dòng.

## Năm nhãn (viết đúng, chữ thường)
| Nhãn | Bạn thấy gì |
|---|---|
| `pick_and_roll` | Một cầu thủ không bóng đến chắn ngay hậu vệ đang kèm người giữ bóng, người giữ bóng đi qua khoảng chắn, người chắn lăn vào rổ (roll) hoặc giãn ra (pop). |
| `isolation` | Một người giữ bóng phần lớn pha và tự đấu hậu vệ của mình; đồng đội đứng giãn, gần như đứng yên; không có khoảng chắn được dùng. |
| `motion_offense` | Bóng đổi người nhiều lần, nhiều người không bóng cắt và di chuyển; không có một pha chắn hay một người giữ bóng chi phối. |
| `fast_break` | Ngay sau khi đoạt bóng/bắt bật bảng, đội tấn công lao nhanh qua nửa sân và kết thúc **trước khi** hàng thủ kịp ổn định. |
| `unclear` | Không thuộc loại nào hoặc không đánh giá được. |

## Quy ước (giống lần gán trước)
1. **Hành động tạo ra cú dứt điểm cuối** (cú ném, mất bóng, phạm lỗi) quyết định nhãn.
2. **Phòng thủ đã về đủ** rồi mới tấn công thì **không phải** `fast_break`; xét phần tấn công sau đó.
3. Khoảng chắn có mặt nhưng không được dùng, sau đó một người tự đấu lâu → `isolation`.
4. **Bóng chết, ném phạt, ném biên, putback (bắt bật bảng rồi ném lại ngay), pha quá ngắn, dữ liệu trông lỗi** → `unclear`.
5. Phân vân giữa hai nhãn: chọn nhãn bạn nghiêng hơn và ghi cả hai ở `notes`.

Không giới hạn thời gian, nhưng nên chia 2 buổi (30 pha/buổi). Nộp lại đúng file `sheet.csv`.
"""


def load_renderers():
    spec = importlib.util.spec_from_file_location("export_annotation_pack", ROOT / "scripts/export_annotation_pack.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render_png, mod.render_gif


def build_selection(audit: pd.DataFrame, seed: int, n_per_half: int) -> pd.DataFrame:
    pool = audit[audit["matched"]]
    first = select_blind(pool[pool["row_order"] <= HALF_SPLIT], n_per_half, seed)
    second = select_blind(pool[pool["row_order"] > HALF_SPLIT], n_per_half, seed + 1)
    chosen = pd.concat([first, second])
    rng = np.random.default_rng(seed + 2)
    chosen = chosen.iloc[rng.permutation(len(chosen))].reset_index(drop=True)
    chosen["blind_id"] = random_ids(len(chosen), rng)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", default=str(ROOT / "data/annotations/audit_v1/stage2_audit_v1.parquet"))
    ap.add_argument("--pack", default=str(ROOT / "data/annotations/blind_pack_v1"))
    ap.add_argument("--key-dir", default=str(ROOT / "data/annotations/blind_key"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-render", action="store_true", help="sheet/key/guide only (tests)")
    args = ap.parse_args()
    pack, key_dir = Path(args.pack), Path(args.key_dir)
    if pack.exists():
        raise FileExistsError(f"{pack} exists; the pack is written once (make a v2 instead)")

    audit = pd.read_parquet(args.audit)
    chosen = build_selection(audit, args.seed, N_PER_HALF)
    sheet = pd.DataFrame({"id": sorted(chosen["blind_id"]), LABEL_COLUMN: "", "notes": ""})
    secrets = [*audit["possession_id"], *audit["game_id"], *audit["pipe_id"].dropna(), *audit["game_id"].str[-5:]]
    problems = leak_problems(sheet, secrets)
    if problems:
        raise RuntimeError(f"blind sheet leaks: {problems}")

    pack.mkdir(parents=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(pack / "sheet.csv", index=False, encoding="utf-8")
    (pack / "HUONG_DAN.md").write_text(GUIDE, encoding="utf-8")
    key = chosen[["blind_id", "possession_id", "pipe_id", "game_id", "row_order", "final_label"]]
    key.to_csv(key_dir / "blind_key_v1.csv", index=False, encoding="utf-8")

    if not args.no_render:
        render_png, render_gif = load_renderers()
        pcfg = load_config(ROOT / "configs/possession.yaml")
        lcfg = load_config(ROOT / "configs/labeling.yaml")
        with (ROOT / pcfg["output"]["possessions"]).open("rb") as f:
            wanted = set(chosen["pipe_id"])
            by_id = {p.possession_id: p for p in pickle.load(f) if p.possession_id in wanted}
        (pack / "images").mkdir()
        (pack / "gifs").mkdir()
        for row in chosen.itertuples():
            traj = by_id[row.pipe_id].trajectory
            render_png(traj, row.blind_id, pack / "images" / f"{row.blind_id}.png", lcfg["fps"])
            render_gif(traj, pack / "gifs" / f"{row.blind_id}.gif", lcfg["annotation"]["gif_fps"])

    manifest = {
        "seed": args.seed, "n_per_half": N_PER_HALF, "pool": "matched rows of stage2_labels_v1 (A2)",
        "stratified_by": ["final_label (proportional, largest remainder)", "game (round-robin inside a label)"],
        "audit_sha256": sha256_file(args.audit), "sheet_sha256": sha256_file(pack / "sheet.csv"),
        "key_sha256": sha256_file(key_dir / "blind_key_v1.csv"),
        "per_half_label_counts": chosen.assign(h=np.where(chosen.row_order <= HALF_SPLIT, "1-150", "151-300"))
                                       .groupby(["h", "final_label"]).size().unstack(fill_value=0).to_dict("index"),
        "games": chosen["game_id"].value_counts().sort_index().to_dict(),
    }
    (key_dir / "blind_manifest_v1.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
