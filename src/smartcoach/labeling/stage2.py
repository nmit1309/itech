"""
Phase 3.5b-0: import and audit of the hand-labeled Stage 2 table (300 rows, one annotator).

Nothing here touches a model, a checkpoint or a test split. The labels are only read, counted
and compared with the Stage 2 suggestion shown to the annotator; the 3.4d matching to the
pipeline is reused unchanged (smartcoach.training.weak_baselines.match_stage2_sheet).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from smartcoach.schema import TACTIC_CLASSES

UNCLEAR = "unclear"
STAGE2_LABELS = [*TACTIC_CLASSES, UNCLEAR]
KEEP_COLUMNS = [
    "possession_id", "game_id", "quarter", "game_clock_start", "duration_sec", "suggested_tactic",
    "needs_manual_review", "final_label", "note",
]
# Columns an annotator of the blind pack must never see (A5). game_id is padded to 10 digits.
HIDDEN_COLUMNS = (
    "possession_id", "game_id", "quarter", "game_clock_start", "suggested_tactic", "top_score", "margin",
    "needs_manual_review", "final_label", "note", "pipe_id", "row_order",
)
HALF_SPLIT = 150  # rows 1..150 = first half, 151..300 = second half (row_order)


class Stage2LabelError(ValueError):
    """The labeled table breaks a rule; the message lists every offending row."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids: Iterable[str]) -> str:
    """sha256 of the sorted ids joined by newline (no trailing newline)."""
    return hashlib.sha256("\n".join(sorted(str(i) for i in ids)).encode("utf-8")).hexdigest()


def clean_label(value: str) -> str:
    """Strip every kind of whitespace, tabs included, on both sides and inside."""
    return re.sub(r"\s+", "", str(value))


def read_stage2_labels(path: str | Path) -> tuple[pd.DataFrame, Dict[str, object]]:
    """
    Read the labeled table without changing the file. Returns (labels, audit).
    Raises Stage2LabelError when a cleaned final_label is outside STAGE2_LABELS: nothing is guessed.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in KEEP_COLUMNS if c not in raw.columns]
    if missing:
        raise Stage2LabelError(f"{path}: missing columns {missing}")
    cleaned = raw["final_label"].map(clean_label)
    bad = raw.loc[~cleaned.isin(STAGE2_LABELS)]
    if len(bad):
        raise Stage2LabelError(
            f"{path}: {len(bad)} row(s) with final_label outside {STAGE2_LABELS} after stripping: "
            + "; ".join(f"row {i + 1} {pid!r}: {lab!r}" for i, pid, lab in
                        zip(bad.index, bad["possession_id"], bad["final_label"]))
        )
    dup = raw["possession_id"][raw["possession_id"].duplicated()]
    if len(dup):
        raise Stage2LabelError(f"{path}: duplicate possession_id {sorted(dup.unique())}")

    out = raw[KEEP_COLUMNS].copy()
    out["final_label"] = cleaned
    out["suggested_tactic"] = out["suggested_tactic"].map(clean_label)
    out["game_id"] = out["game_id"].str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(10)
    out["quarter"] = out["quarter"].astype(int)
    out["game_clock_start"] = out["game_clock_start"].astype(float)
    out["duration_sec"] = out["duration_sec"].astype(float)
    review = out["needs_manual_review"].str.strip().str.upper()
    if not review.isin(["TRUE", "FALSE"]).all():
        raise Stage2LabelError(f"{path}: needs_manual_review not TRUE/FALSE: {sorted(review.unique())}")
    out["needs_manual_review"] = review == "TRUE"
    out["row_order"] = np.arange(1, len(out) + 1)

    empty_cells = {c: raw.loc[raw[c].str.strip() == "", "possession_id"].tolist()
                   for c in raw.columns if c not in ("note",) and (raw[c].str.strip() == "").any()}
    audit = {
        "rows": int(len(raw)),
        "distinct_possession_id": int(raw["possession_id"].nunique()),
        "games": sorted(out["game_id"].unique().tolist()),
        "labels_with_extra_whitespace": int((raw["final_label"] != cleaned).sum()),
        "labels_with_extra_whitespace_ids": raw.loc[raw["final_label"] != cleaned, "possession_id"].tolist(),
        "final_label_counts": out["final_label"].value_counts().reindex(STAGE2_LABELS, fill_value=0).to_dict(),
        "suggested_tactic_counts": out["suggested_tactic"].value_counts().to_dict(),
        "empty_cells_outside_note": empty_cells,
        "notes_nonblank": int((out["note"].str.strip() != "").sum()),
    }
    return out, audit


def half_of(row_order: pd.Series) -> pd.Series:
    return np.where(row_order <= HALF_SPLIT, "1-150", "151-300")


def has_note(notes: pd.Series) -> pd.Series:
    return notes.fillna("").str.strip() != ""


# ---------------------------------------------------------------- A4: reliability signals (one annotator)

def agreement_by(labels: pd.DataFrame, by: str) -> pd.DataFrame:
    """Agreement with the suggestion on rows whose final_label is not unclear, per value of `by`."""
    d = labels[labels["final_label"] != UNCLEAR]
    g = d.assign(agree=d["final_label"] == d["suggested_tactic"]).groupby(by)["agree"]
    return pd.DataFrame({"agree": g.sum().astype(int), "n": g.size(), "rate": g.mean().round(4)})


def confusion_suggested_final(labels: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(labels["suggested_tactic"], labels["final_label"]).reindex(
        index=list(TACTIC_CLASSES), columns=STAGE2_LABELS, fill_value=0)


def fisher_2x2(a: int, b: int, c: int, d: int) -> Dict[str, float]:
    """[[a, b], [c, d]] rows = halves, columns = (yes, no)."""
    odds, p = stats.fisher_exact([[a, b], [c, d]])
    return {"odds_ratio": float(odds), "p_two_sided": float(p)}


def logistic_fit(X: np.ndarray, y: np.ndarray, max_iter: int = 100) -> Dict[str, np.ndarray]:
    """Unpenalized logistic regression by Newton-Raphson; Wald SE from the observed information."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-X @ beta)), 1e-12, 1 - 1e-12)
    H = X.T @ (X * (p * (1 - p))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    loglik = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {"beta": beta, "se": se, "loglik": loglik}


def adjusted_half_effect(labels: pd.DataFrame) -> Dict[str, object]:
    """
    agree ~ second_half + suggested_tactic + needs_manual_review on non-unclear rows.
    Reports the odds ratio of the second half, its Wald CI and a likelihood-ratio test.
    """
    d = labels[labels["final_label"] != UNCLEAR].copy()
    y = (d["final_label"] == d["suggested_tactic"]).to_numpy(float)
    second = (d["row_order"] > HALF_SPLIT).to_numpy(float)
    dummies = pd.get_dummies(d["suggested_tactic"], drop_first=True, dtype=float)
    base = np.column_stack([np.ones(len(d)), dummies.to_numpy(), d["needs_manual_review"].to_numpy(float)])
    full = np.column_stack([base, second])
    fit_full, fit_base = logistic_fit(full, y), logistic_fit(base, y)
    b, se = fit_full["beta"][-1], fit_full["se"][-1]
    lr = 2 * (fit_full["loglik"] - fit_base["loglik"])
    return {
        "n": int(len(d)),
        "covariates": ["intercept", *[f"suggested={c}" for c in dummies.columns], "needs_manual_review", "second_half"],
        "or_second_half": float(np.exp(b)),
        "or_ci95_wald": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
        "p_wald": float(2 * stats.norm.sf(abs(b / se))),
        "lr_stat": float(lr),
        "p_lr": float(stats.chi2.sf(lr, 1)),
    }


def stratified_permutation(labels: pd.DataFrame, outcome: pd.Series, n_perm: int, seed: int) -> Dict[str, float]:
    """
    Difference (second half - first half) in the outcome rate, with a permutation test that shuffles
    the half label only inside strata (suggested_tactic x needs_manual_review). Valid with few events.
    """
    strata = labels["suggested_tactic"] + "|" + labels["needs_manual_review"].astype(str)
    second = (labels["row_order"] > HALF_SPLIT).to_numpy()
    y = outcome.to_numpy(float)

    def stat(s: np.ndarray) -> float:
        return float(y[s].mean() - y[~s].mean())

    observed = stat(second)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata.to_numpy() == k) for k in strata.unique()]
    count = 0
    for _ in range(n_perm):
        s = second.copy()
        for idx in groups:
            s[idx] = rng.permutation(s[idx])
        count += abs(stat(s)) >= abs(observed) - 1e-12
    return {"n": int(len(y)), "observed_diff": observed, "p_two_sided": (count + 1) / (n_perm + 1), "n_perm": n_perm,
            "n_strata": len(groups)}


# ---------------------------------------------------------------- A6: note tags

def fold(text: str) -> str:
    """Lowercase without Vietnamese diacritics (đ -> d), so accented and plain notes match one pattern."""
    text = str(text).replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn").lower()


# v1: the tagger of 3.5b-0 (reports/3.5b-0). Kept so scripts/audit_stage2_labels.py reproduces those tables.
NOTE_TAGS_V1: Dict[str, str] = {
    "possession_cut_error": r"cat sai|bong chet|putback|bat bang|bat dau (?:sat|ngay duoi) ro|loi tracking"
                            r"|cat possession|possession bi cat|xac dinh doi tan cong",
    "free_throw": r"\[nem phat\]",
    "inbound": r"\[nem bien\]",
    "two_phase": r"\[2 giai doan\]",
    "early_offense": r"early offense|phong thu (?:da )?(?:ve|set)|hang thu (?:da )?(?:ve|set)|hau ve da ve",
    "player_id_error": r"cung id|loi id",
    "screen_false_positive": r"bao nham|chan khong dung",
    "screen_missed": r"bo sot",
    "handler_misassign": r"gan thieu|n_handlers=1 nhung",
    "pick_and_pop": r"pick.and.pop",
    "handoff": r"handoff",
    "post_up": r"post.up",
    "low_confidence": r"do tin thap|nho duyet|chua ro",
}


# v2 (3.5b B0, after 'DUYỆT 3.5b-0'): v1 plus keywords for the 5 untagged notes of the 3.5b-0 check sample
# (dead ball / no action described in other words, start near the basket, old screen function counting a
# cluster, long time in the backcourt). Descriptive statistics only; nothing is selected with it.
NOTE_TAGS: Dict[str, str] = {
    **NOTE_TAGS_V1,
    "possession_cut_error": NOTE_TAGS_V1["possession_cut_error"]
    + r"|gan nhu dung yen|bat dau cach ro|khong thay hanh dong",
    "screen_false_positive": NOTE_TAGS_V1["screen_false_positive"] + r"|khong thay chan|dem cum",
    "backcourt_time": r"\d+(?:[,.]\d+)? ?s o nua san sau",
}


def tag_note(note: str, patterns: Optional[Dict[str, str]] = None) -> List[str]:
    text = fold(note)
    return [tag for tag, pattern in (patterns or NOTE_TAGS).items() if re.search(pattern, text)]


def tag_table(labels: pd.DataFrame, patterns: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """One boolean column per tag, indexed like labels."""
    patterns = patterns or NOTE_TAGS
    tags = labels["note"].map(lambda n: tag_note(n, patterns))
    return pd.DataFrame({t: tags.map(lambda ts, t=t: t in ts) for t in patterns}, index=labels.index)


# ---------------------------------------------------------------- A5: blind pack

def allocate(counts: pd.Series, n: int, rng: np.random.Generator) -> pd.Series:
    """Largest-remainder proportional allocation of n over counts, never above a count; random ties."""
    c = counts.to_numpy()
    if c.sum() <= n:
        return counts.copy()
    exact = c * n / c.sum()
    out = np.floor(exact).astype(int)
    order = np.lexsort((rng.random(len(c)), -(exact - out)))
    for i in order:
        if out.sum() >= n:
            break
        if out[i] < c[i]:
            out[i] += 1
    return pd.Series(out, index=counts.index)


def select_blind(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """
    n rows of pool stratified by final_label (proportional), then spread over games: inside a label,
    games are visited round-robin in random order and one random row is taken per visit.
    """
    rng = np.random.default_rng(seed)
    quota = allocate(pool["final_label"].value_counts().sort_index(), n, rng)
    picked = []
    for label, k in quota.items():
        rows = pool[pool["final_label"] == label]
        by_game = {g: list(rng.permutation(part.index.to_numpy())) for g, part in rows.groupby("game_id")}
        games = list(rng.permutation(sorted(by_game)))
        taken = []
        while len(taken) < k:
            for g in games:
                if by_game[g] and len(taken) < k:
                    taken.append(by_game[g].pop())
        picked.extend(taken)
    return pool.loc[picked]


def random_ids(n: int, rng: np.random.Generator, prefix: str = "Q") -> List[str]:
    """Distinct ids like Q7KXM: letters only after the first char would hide nothing extra; we use A-Z only."""
    alphabet = np.array(list("ABCDEFGHJKLMNPRSTUVWXYZ"))
    seen: set = set()
    out = []
    while len(out) < n:
        s = prefix + "".join(rng.choice(alphabet, 4))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def leak_problems(sheet: pd.DataFrame, secret_values: Iterable[str]) -> List[str]:
    """Every way the blind sheet could reveal a hidden column or a possession/game id."""
    problems = [f"hidden column present: {c}" for c in sheet.columns if c in HIDDEN_COLUMNS or c.startswith("score_")]
    text = sheet.astype(str).to_csv(index=False)
    for value in set(str(v) for v in secret_values if str(v)):
        if value in text:
            problems.append(f"secret value appears in sheet: {value}")
    if re.search(r"\d{4,}", text):
        problems.append("sheet holds a run of 4+ digits (possible game/possession id)")
    return problems


# ---------------------------------------------------------------- blind agreement

def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("need two equal non-empty label lists")
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == k) * np.mean(b == k) for k in set(a) | set(b)))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_kappa(a: Sequence[str], b: Sequence[str], units: Optional[Sequence[str]], n_boot: int, seed: int,
                    level: float = 0.95) -> Dict[str, object]:
    """Percentile CI by resampling possessions (units=None) or clusters (e.g. game ids)."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    rng = np.random.default_rng(seed)
    if units is None:
        groups = [np.array([i]) for i in range(len(a))]
    else:
        u = np.asarray(units)
        groups = [np.flatnonzero(u == k) for k in pd.unique(u)]
    values, nan_count = [], 0
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        k = cohen_kappa(a[idx], b[idx])
        if np.isnan(k):
            nan_count += 1
        else:
            values.append(k)
    lo, hi = (np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100]) if values else (np.nan, np.nan))
    return {"ci": [float(lo), float(hi)], "n_boot": n_boot, "n_nan": nan_count, "n_units": len(groups)}
