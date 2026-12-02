"""
Phase 3.5c supplement 2a: re-labeling pack for the 36 short possessions that start near the rim.

Selection (descriptive, only to CHOOSE what to review; never a label, never a model input):
    ball_x_start > 70 and duration_sec < 6.5 on the raw Stage 2 sheet. 19 rows in A's half, 17 in B's half.

The pack holds new random ids (prefix R), a shuffled sheet (id, duration_s, label, notes), a PNG and a GIF of
each trajectory and a one-page guide. Hidden: old label, suggested_tactic, score_*, notes, model predictions,
possession_id, game_id, quarter, clock, row order. Annotators A and B label it together, in one sitting.

Trajectories are cut from the SportVU JSON with the sheet's own window (quarter, game_clock_start, duration_sec),
so the 25 rows that the pipeline did not keep are drawn too. Offense team and attack direction come from the
3.4d Stage 1 rerun (s1_team, s1_right) when the possession is there, else from ball control and the half the
ball ends in (source recorded in the key). Output: data/annotations/review_v2/ (pack) and
data/annotations/review_v2_key/ (key, not handed out). data/annotations/ is gitignored.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.data.dataset import flip_court
from smartcoach.data.possession import Run, build_tensor, infer_control, raw_direction
from smartcoach.data.sportvu import parse_game
from smartcoach.labeling.stage2 import HALF_SPLIT, leak_problems, random_ids, sha256_file
from smartcoach.schema import COURT_LENGTH_FT

ROOT = Path(__file__).resolve().parents[1]
SEED = 36070
X_MIN, DUR_MAX = 70.0, 6.5
MIN_FRAMES = 25 * 2   # 2 s of raw 25 Hz frames
EXTRA_JSON_DIR = ROOT / "runs/stage12_rerun/fake_downloads/SportVU_10_games/extracted"
GUIDE = """# Gán lại 36 pha (review_v2): một trang

**Ai gán:** người A và người B, **ngồi cùng nhau một lần**, thống nhất **một** nhãn cho mỗi pha (khoảng 30 phút).
Không mở bảng 300 dòng cũ, không xem nhãn gợi ý hay nhãn cũ. Mỗi pha chỉ có ID mới (`Rxxxx`).

**Bạn nhận được:** `gifs/<id>.gif` (pha chạy lại, nên xem), `images/<id>.png` (quỹ đạo cả pha), `sheet.csv` (cột
`duration_s` là thời lượng pha tính bằng giây). Xanh = tấn công, cam = phòng thủ, hồng đậm = bóng; đội tấn công
luôn đánh sang phải. Hình chỉ là đoạn được cắt theo thời gian của bảng cũ, có thể bắt đầu hoặc kết thúc hơi lệch.

**Quy tắc:**
1. **Putback, bóng bật bảng (bắt bóng rồi ném lại ngay), bóng chết, ném phạt, ném biên → `unclear`.**
2. Còn lại: gán theo **hành động tạo ra cú dứt điểm** (cú ném, mất bóng, phạm lỗi):
   - `pick_and_roll`: có khoảng chắn cho người giữ bóng, được dùng, người chắn lăn vào hoặc giãn ra.
   - `isolation`: một người giữ bóng tự đấu hậu vệ của mình, đồng đội đứng giãn, không dùng khoảng chắn.
   - `motion_offense`: bóng đổi người nhiều lần, nhiều người cắt và di chuyển.
   - `fast_break`: lao nhanh sau đoạt bóng / bật bảng ở **phần sân bên kia**, kết thúc trước khi hàng thủ ổn định.
3. Pha quá ngắn hoặc dữ liệu trông lỗi → `unclear`. Phân vân: chọn nhãn nghiêng hơn và ghi cả hai ở `notes`.

**Pha không có hình** (ảnh ghi "Không dựng được quỹ đạo", không có GIF): **để trống** cột `label`.

Điền cột `label` (chữ thường, đúng một trong 5 nhãn) và `notes` (tùy chọn). Không đổi tên cột, không thêm/xóa dòng.
"""


def load_renderers():
    spec = importlib.util.spec_from_file_location("export_annotation_pack", ROOT / "scripts/export_annotation_pack.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render_png, mod.render_gif


def select(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["row_order"] = np.arange(1, len(raw) + 1)
    x, d = pd.to_numeric(raw["ball_x_start"]), pd.to_numeric(raw["duration_sec"])
    chosen = raw[(x > X_MIN) & (d < DUR_MAX)].copy()
    chosen["half"] = np.where(chosen["row_order"] <= HALF_SPLIT, "A", "B")
    return chosen


def json_path(game_id: str) -> Path:
    p = ROOT / "data/real/raw" / f"{game_id}.json"
    if p.exists():
        return p
    hits = list(EXTRA_JSON_DIR.glob(f"*/{game_id}.json"))
    if len(hits) != 1:
        raise FileNotFoundError(f"no JSON for {game_id}")
    return hits[0]


def simple_tensor(frames, run: Run, offense_team: int, fps: float) -> np.ndarray:
    """Fallback when build_tensor refuses: nearest complete frame on a fps grid, no interpolation limits."""
    idx = np.arange(run.start, run.end)
    idx = idx[frames.complete[idx]]
    teams = frames.team_ids[idx[0]]
    order = np.arange(10) if teams[0] == offense_team else np.r_[5:10, 0:5]
    t = frames.timestamp_ms[idx].astype(float)
    grid = np.arange(t[0], t[-1] + 1e-6, 1000.0 / fps)
    near = np.abs(t[None, :] - grid[:, None]).argmin(axis=1)
    pick = idx[near]
    return np.concatenate([frames.player_xy[pick][:, order], frames.ball[pick][:, None, :2]], axis=1)


def trajectory_for(frames, row, s1, cfg):
    q, gc, dur = int(row.quarter), float(row.game_clock_start), float(row.duration_sec)
    if s1 is not None:      # exact wall-clock window of the Stage 1 possession (3.4d rerun)
        sel = np.flatnonzero((frames.timestamp_ms >= int(s1["s1_start"])) & (frames.timestamp_ms <= int(s1["s1_end"])))
        window = "stage1_timestamps"
    else:                   # first frame where the clock runs at gc, then duration_sec of wall time
        inq = np.flatnonzero(frames.quarter == q)
        clock = frames.game_clock[inq]
        running = np.r_[clock[:-1] > clock[1:], False]
        cand = np.flatnonzero(running & (clock <= gc + 0.04) & (clock >= gc - dur))
        start = cand[0] if len(cand) else int(np.argmin(np.abs(clock - gc)))
        t0 = frames.timestamp_ms[inq[start]]
        sel = inq[start:][frames.timestamp_ms[inq[start:]] <= t0 + dur * 1000.0]
        window = "running_clock_start+duration_wall"
    if len(sel) < MIN_FRAMES:   # e.g. clock stopped at gc: the window cannot be located, draw nothing
        return None, {"team_source": None, "window": f"not_located ({window})", "tensor": None, "T": 0}
    run = Run(int(sel[0]), int(sel[-1]) + 1)
    if s1 is not None:
        team, direction, src = int(s1["s1_team"]), (1 if bool(s1["s1_right"]) else -1), "stage1_rerun"
    else:
        team, _, _ = infer_control(frames, run, cfg)
        direction, src = raw_direction(frames, run), "ball_control+ball_half"
    built, reason = build_tensor(frames, run, team, cfg)
    traj = built["trajectory"] if built is not None else simple_tensor(frames, run, team, cfg["target_fps"])
    return flip_court(traj, direction, COURT_LENGTH_FT), {"team_source": src, "window": window, "tensor": "build_tensor" if built is not None
                                                          else f"nearest_frame ({reason})", "T": int(len(traj))}


def placeholder(path: Path) -> None:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (900, 300), "white")
    ImageDraw.Draw(img).text((40, 130), "Khong dung duoc quy dao cho pha nay. De trong cot label.", fill="black")
    img.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data/annotations/raw/labeling_sheet_clean_v2-1.csv"))
    ap.add_argument("--pack", default=str(ROOT / "data/annotations/review_v2"))
    ap.add_argument("--key-dir", default=str(ROOT / "data/annotations/review_v2_key"))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    pack, key_dir = Path(args.pack), Path(args.key_dir)
    if pack.exists():
        raise FileExistsError(f"{pack} exists; the pack is written once")
    cols = ["possession_id", "game_id", "quarter", "game_clock_start", "duration_sec", "ball_x_start"]
    raw = pd.read_csv(args.raw, usecols=cols, dtype=str, encoding="utf-8")   # no label column is read
    chosen = select(raw)
    counts = chosen["half"].value_counts().to_dict()
    if len(chosen) != 36 or counts != {"A": 19, "B": 17}:
        raise SystemExit(f"selection changed: {len(chosen)} rows, {counts}")
    rng = np.random.default_rng(args.seed)
    chosen = chosen.iloc[rng.permutation(len(chosen))].reset_index(drop=True)
    chosen["review_id"] = random_ids(len(chosen), rng, prefix="R")
    chosen["duration_s"] = pd.to_numeric(chosen["duration_sec"]).round(1)
    sheet = pd.DataFrame({"id": chosen["review_id"], "duration_s": chosen["duration_s"], "label": "", "notes": ""})
    sheet = sheet.sort_values("id").reset_index(drop=True)
    secrets = [*raw["possession_id"], *raw["game_id"], *raw["game_id"].str[-5:]]
    problems = leak_problems(sheet, secrets)
    if problems:
        raise RuntimeError(f"review sheet leaks: {problems}")

    pcfg = load_config(ROOT / "configs/possession.yaml")["possession"]
    lcfg = load_config(ROOT / "configs/labeling.yaml")
    m = pd.read_csv(ROOT / "runs/stage12_rerun/compare/stage1_vs_pipeline_matches.csv", dtype={"game_id": str})
    s1 = m.set_index("s1_id")
    audit = pd.read_parquet(ROOT / "data/annotations/audit_v1/stage2_audit_v1.parquet")[["possession_id", "matched", "pipe_id"]]
    chosen = chosen.merge(audit, on="possession_id", how="left")
    render_png, render_gif = load_renderers()
    pack.mkdir(parents=True)
    (pack / "images").mkdir()
    (pack / "gifs").mkdir()
    key_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    chosen["game_id"] = chosen["possession_id"].str[:10]   # the sheet drops leading zeros of game_id
    for game_id, rows in chosen.groupby("game_id"):
        frames = parse_game(json_path(game_id))
        for row in rows.itertuples():
            traj, info = trajectory_for(frames, row, s1.loc[row.possession_id] if row.possession_id in s1.index else None, pcfg)
            if traj is None:
                placeholder(pack / "images" / f"{row.review_id}.png")
            else:
                render_png(traj, row.review_id, pack / "images" / f"{row.review_id}.png", lcfg["fps"])
                render_gif(traj, pack / "gifs" / f"{row.review_id}.gif", lcfg["annotation"]["gif_fps"])
            meta.append({"review_id": row.review_id, **info})
        del frames
    sheet.to_csv(pack / "sheet.csv", index=False, encoding="utf-8")
    (pack / "HUONG_DAN.md").write_text(GUIDE, encoding="utf-8")
    key = chosen[["review_id", "possession_id", "game_id", "row_order", "half", "matched", "pipe_id"]].merge(
        pd.DataFrame(meta), on="review_id")
    key.to_csv(key_dir / "review_v2_key.csv", index=False, encoding="utf-8")
    manifest = {"seed": args.seed, "criterion": f"ball_x_start > {X_MIN} and duration_sec < {DUR_MAX} (selection only)",
                "n": int(len(chosen)), "per_half": counts, "matched_to_pipeline": int(chosen["matched"].sum()),
                "raw_sha256": sha256_file(args.raw), "sheet_sha256": sha256_file(pack / "sheet.csv"),
                "key_sha256": sha256_file(key_dir / "review_v2_key.csv"),
                "team_source": key["team_source"].value_counts().to_dict(), "tensor": key["tensor"].value_counts().to_dict()}
    (key_dir / "review_v2_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
