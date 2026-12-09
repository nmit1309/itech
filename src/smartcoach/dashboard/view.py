"""Phía hiển thị của dashboard 4B: nạp bundle (kiểm sha256 theo manifest), tra số qua get_number, định dạng số kiểu Việt.

Mọi số hiển thị đi qua một trong hai đường:
- get_number(key): số của sổ số liệu (configs/dashboard_numbers.yaml -> numbers.json của bundle);
- fmt(value, decimals): giá trị đọc từ một artifact có sha256 trong manifest (bundle, hoặc file tracked của trang Mô hình).
Không import code model; không gọi predict.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from smartcoach.dashboard.bundle import BUNDLE_DIR, BundleError, BundlePaths, load_manifest
from smartcoach.dashboard.data import CLASSES5, TACTICS4, sha256_of
from smartcoach.labeling.weak import holder_track

ROOT = Path(__file__).resolve().parents[3]

CLASS_VI = {
    "pick_and_roll": "pick-and-roll",
    "isolation": "isolation",
    "motion_offense": "motion offense",
    "fast_break": "fast break",
    "ambiguous": "ambiguous (không xác định)",
}


def fmt(value: float, decimals: int = 2, sign: bool = False, pct: bool = False) -> str:
    """Vietnamese number: decimal comma, U+2212 minus, optional explicit '+' and '%'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    s = f"{abs(value):.{decimals}f}".replace(".", ",")
    if round(value, decimals) < 0:
        s = "−" + s
    elif sign and round(value, decimals) > 0:
        s = "+" + s
    return s + ("%" if pct else "")


def fmt_clock(seconds: float) -> str:
    """Game clock as m:ss (no tenths)."""
    if seconds is None or np.isnan(seconds):
        return ""
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


@dataclass
class Bundle:
    dir: Path
    manifest: Dict
    numbers: Dict[str, Dict]
    possessions: pd.DataFrame
    shap: pd.DataFrame
    demo: pd.DataFrame
    context: pd.DataFrame
    features: Dict[str, Dict]

    def get_number(self, key: str) -> str:
        """Printed value of a registry number (KeyError for an unknown key: never type a number by hand)."""
        return self.numbers[key]["printed"]

    @property
    def direction_normalized(self) -> bool:
        return bool(self.manifest.get("attack_direction", {}).get("normalized"))


def bundle_dir() -> Path:
    import os
    return Path(os.environ.get("SMARTCOACH_BUNDLE", str(BUNDLE_DIR)))


@lru_cache(maxsize=4)
def _load(path: str) -> Bundle:
    d = Path(path)
    man = load_manifest(d, verify=True)
    numbers = json.loads((d / "numbers.json").read_text(encoding="utf-8"))
    # sha256 of this file is checked with the other runtime files (runtime_changed): a strip, not an error (D50)
    fdict = yaml.safe_load((ROOT / "configs" / "feature_dictionary_vi.yaml").read_text(encoding="utf-8"))["features"]
    return Bundle(dir=d, manifest=man, numbers=numbers,
                  possessions=pd.read_parquet(d / "possessions.parquet"),
                  shap=pd.read_parquet(d / "shap_detail.parquet").set_index("possession_id"),
                  demo=pd.read_parquet(d / "demo_detail.parquet").set_index("possession_id"),
                  context=pd.read_parquet(d / "context.parquet"), features=fdict)


def load_bundle() -> Bundle:
    return _load(str(bundle_dir()))


# ---------------------------------------------------------------- declared files (D50)
# Every file the bundle manifest declares falls in one of two kinds.
# - runtime: the app reads it while running (the Mô hình page files of model_page_artifacts_sha256, which include
#   docs/limitations.md, and RUNTIME_INPUTS of inputs_sha256). A changed file shows a warning strip on every page
#   (ui.page); the page keeps running. model_page_file still refuses to hand out a changed file.
# - build-time: the rest of inputs_sha256. Only build_dashboard_bundle.py reads them. A changed file means the
#   bundle is stale: scripts/check_demo.py reports "bundle cũ" and fails; the pages say nothing.
# A file that is absent and listed in LOCAL_ONLY (gitignored, not on a demo machine) is not a mismatch.
RUNTIME_INPUTS = (
    "configs/feature_dictionary_vi.yaml",       # view._load: feature names and groups on every page
    "configs/labeling.yaml",                    # view.trajectory: holder track of non-demo possessions
    "data/real/possessions_unlabeled.pkl",      # view.trajectory: tracking of non-demo possessions
)
LOCAL_ONLY_PREFIXES = ("data/real/", "data/annotations/", "outputs/3.5b/private/", "outputs/3d/", "outputs/shap/")


@lru_cache(maxsize=256)
def _sha_cached(path: str, mtime_ns: int, size: int) -> str:
    return sha256_of(Path(path))


def _sha(p: Path) -> str:
    st_ = p.stat()
    return _sha_cached(str(p), st_.st_mtime_ns, st_.st_size)


def runtime_declared(man: Dict) -> Dict[str, str]:
    out = {rel: man["inputs_sha256"][rel] for rel in RUNTIME_INPUTS if rel in man["inputs_sha256"]}
    out.update(man.get("model_page_artifacts_sha256", {}))
    return out


def build_time_declared(man: Dict) -> Dict[str, str]:
    return {rel: h for rel, h in man["inputs_sha256"].items() if rel not in RUNTIME_INPUTS}


def changed_files(declared: Dict[str, str], root: Path = ROOT) -> Tuple[List[str], List[str]]:
    """(changed, absent_local): changed = sha256 differs, or the file is missing and is not LOCAL_ONLY."""
    changed, absent = [], []
    for rel, want in sorted(declared.items()):
        p = Path(root) / rel
        if not p.exists():
            (absent if rel.startswith(LOCAL_ONLY_PREFIXES) else changed).append(rel)
        elif _sha(p) != want:
            changed.append(rel)
    return changed, absent


def runtime_changed(b: Bundle, root: Path = ROOT) -> List[str]:
    return changed_files(runtime_declared(b.manifest), root)[0]


def model_page_file(b: Bundle, rel: str) -> Path:
    """A tracked file of the Mô hình page, only if its sha256 matches the manifest."""
    want = b.manifest.get("model_page_artifacts_sha256", {}).get(rel)
    p = ROOT / rel
    if want is None or not p.exists() or sha256_of(p) != want:
        raise BundleError(f"{rel}: not declared in the bundle manifest or changed (sha256)")
    return p


RANK_FILE = "reports/3.5c/run1/1c_points.csv"


def vi_list(xs) -> str:
    """[3, 4, 6] -> "3, 4 và 6"."""
    xs = [str(int(x)) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " và " + xs[-1]


def lstm_rank_example(b: Bundle) -> str:
    """D54: the Home example of the weak-vs-human rank mismatch. The three M6 (LSTM) runs of 1c_points.csv (21 model x
    seed runs; the exploratory X_lstm_raw runs are not M6), ordered by rank on test weak. Empty if the file changed."""
    from smartcoach.dashboard import text
    try:
        pts = pd.read_csv(model_page_file(b, RANK_FILE))
    except BundleError:
        return ""
    m6 = pts[pts["model"].str.startswith("M6_")].sort_values(["rank_weak", "rank_emain"])
    if m6.empty:
        return ""
    return text.HOME_RANK_EXAMPLE.format(weak=vi_list(m6["rank_weak"]), human=vi_list(m6["rank_emain"]), n=len(pts))


# ---------------------------------------------------------------- possession
def prediction(row: pd.Series) -> Dict:
    """Prediction shown for a possession: M4 B0 when it has SHAP, else OOF; always with its source."""
    if row["pred_source"] == "M4 B0":
        probs = {c: float(row[f"m4b0_p5_{c}"]) for c in CLASSES5}
        pred5, pred4 = row["m4b0_pred5"], row["m4b0_pred4"]
        source = "M4 B0 (checkpoint 3.5b, trung bình ba seed)"
    else:
        probs = {c: float(row[f"oof_p5_{c}"]) for c in CLASSES5}
        pred5, pred4 = row["oof_pred5"], row["oof_pred4"]
        source = "OOF (cross-fitting 3d-1, trung bình ba seed)"
    return {"probs": probs, "pred5": pred5, "pred4": pred4, "source": source, "source_key": row["pred_source"]}


@lru_cache(maxsize=1)
def _pkl_index(path: str, want_sha: str) -> Dict[str, np.ndarray]:
    p = Path(path)
    if sha256_of(p) != want_sha:
        raise BundleError("possessions pkl differs from the bundle manifest (sha256)")
    with open(p, "rb") as fh:
        return {x.possession_id: np.asarray(x.trajectory, dtype=np.float32) for x in pickle.load(fh)}


def trajectory(b: Bundle, pid: str) -> Tuple[np.ndarray, np.ndarray]:
    """[T, 11, 2] and holder track: demo possessions from the bundle, others from the pkl (sha256 checked)."""
    if pid in b.demo.index:
        t = np.load(b.dir / "traj" / f"{pid}.npy", allow_pickle=False)
        return t, np.asarray(b.demo.loc[pid, "holder_track"], dtype=np.int64)
    paths = BundlePaths()
    t = _pkl_index(str(paths.p(paths.pkl)), b.manifest["inputs_sha256"][paths.pkl])[pid]
    cfg = yaml.safe_load(paths.p(paths.labeling_cfg).read_text(encoding="utf-8"))
    return t, holder_track(t.astype(np.float64), cfg)


LEVELS = ("thấp", "trung bình", "cao")


def level_of(value: float, thresholds) -> str:
    """Tertile level: ≤ q1/3 thấp, > q2/3 cao, otherwise trung bình (rule in the bundle manifest)."""
    lo, hi = thresholds
    if value <= lo:
        return LEVELS[0]
    return LEVELS[2] if value > hi else LEVELS[1]


def feature_level(b: Bundle, feature: str, value: float) -> str:
    """Level of a feature value against the set-a (test weak) tertiles written once in the bundle manifest."""
    return level_of(value, b.manifest["feature_levels"]["thresholds"][feature])


def waterfall_items(b: Bundle, pid: str, top: int = 8) -> Optional[Dict]:
    """Top features by |SHAP| for the predicted class, plus the sum of the rest; None without SHAP."""
    if pid not in b.shap.index:
        return None
    r = b.shap.loc[pid]
    feats = list(b.features)
    vals = pd.Series({f: float(r[f"shap_{f}"]) for f in feats})
    order = vals.abs().sort_values(ascending=False).index
    head = [{"feature": f, "vi_name": b.features[f]["vi_name"], "shap": vals[f],
             "value": float(r[f"feat_{f}"]), "unit": b.features[f]["unit"], "decimals": b.features[f]["decimals"],
             "group": b.features[f]["group"], "level": feature_level(b, f, float(r[f"feat_{f}"]))}
            for f in order[:top]]
    return {"class": r["shap_class"], "expected_value": float(r["expected_value"]), "items": head,
            "rest": float(vals[order[top:]].sum()), "n_rest": len(feats) - top}


def class_caveat(pred: str, get_number) -> Optional[str]:
    if pred == "pick_and_roll":
        return (f"Precision lớp pick-and-roll của M4 trên nhãn người thấp ({get_number('pnr_precision_m4_emain')}): "
                "nhiều pha motion offense bị phân loại thành pick-and-roll.")
    if pred == "isolation":
        return "Isolation là lớp yếu nhất trên nhãn người."
    return None


def class_caveat_required(pred: str, get_number) -> Optional[List[str]]:
    """Tokens a text must contain when it carries the class caveat above (validator, D45 rev.)."""
    if pred == "pick_and_roll":
        return [get_number("pnr_precision_m4_emain")]
    if pred == "isolation":
        return ["yếu nhất"]
    return None


# ---------------------------------------------------------------- 4B-UI: what the possession page shows, as data
def prob_rows(pr: Dict) -> List[Dict]:
    """Rows of the 'Xác suất theo lớp' bar list: the five classes by probability (ties keep the class order); the
    predicted class highlighted. Values printed with fmt (two decimals, as the former table)."""
    order = sorted(CLASSES5, key=lambda c: -pr["probs"][c])
    return [{"rank": str(i + 1), "name": CLASS_VI[c], "value": fmt(pr["probs"][c], 2), "frac": pr["probs"][c],
             "highlight": c == pr["pred5"], "class": c} for i, c in enumerate(order)]


def poss_notes(row: pd.Series, pr: Dict, get_number) -> List[str]:
    """'Lưu ý' items written by code, word for word as before: class caveats (predicted class and the forced choice),
    rule left empty, excluded from fit."""
    out = []
    for shown in dict.fromkeys([pr["pred5"], pr["pred4"]]):
        cav = class_caveat(shown, get_number)
        if cav:
            out.append(cav)
    from smartcoach.dashboard import text
    if row["weak_rule_empty"]:
        out.append(text.FLAG_RULE_EMPTY)
    if row["excluded_from_fit"]:
        out.append(text.FLAG_EXCLUDED)
    return out
