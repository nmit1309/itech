"""Facts tất định cho LLM (3 loại), dựng từ bundle đã đóng băng.

Mọi số trong facts là chuỗi đã in kiểu Việt, lấy từ một trong hai đường của dashboard:
get_number(key) (sổ số liệu) hoặc fmt(giá trị của artifact có sha256 trong manifest). Validator trích số từ chính
các chuỗi này, nên "số có trong facts" nghĩa là số in đúng như dashboard in.
Không có tracking, không có tên cầu thủ, không có nhãn người (human_label) (D43; từ D45 facts chỉ đi tới model chạy
trên máy). Nhãn người chỉ hiện trên giao diện.
Mỗi đặc trưng có level (thấp / trung bình / cao): tam phân vị trên tập a (test weak), ngưỡng nằm trong manifest của
bundle; facts không chứa ngưỡng hay cỡ mẫu.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from smartcoach.dashboard import context as ctx
from smartcoach.dashboard import text
from smartcoach.dashboard.data import CLASSES5
from smartcoach.dashboard.view import (CLASS_VI, LEVELS, Bundle, class_caveat, class_caveat_required, fmt, prediction,
                                       waterfall_items)

TOP_FEATURES = 5


class Feature(BaseModel):
    name: str
    vi_desc: str
    value: str
    unit: str
    shap: str
    direction: Literal["làm tăng", "làm giảm"]
    level: Literal[LEVELS]
    group: str


class PossessionFacts(BaseModel):
    model_config = ConfigDict(extra="forbid")   # no field beyond these leaves the machine

    kind: Literal["possession"] = "possession"
    possession_id: str
    pred_class: str
    prob: Dict[str, str]
    prob_source: str = "M4_B0_mean3"
    weak_rule_empty: bool
    top_features: List[Feature] = Field(min_length=3, max_length=5)
    shap_note: str
    class_caveat: Optional[str] = None
    caveat_required: Optional[List[str]] = None   # tokens of class_caveat the text must contain


class ContextRow(BaseModel):
    tactic: str
    diff_pp: str
    holm_ci: List[str] = Field(min_length=2, max_length=2)
    passed: bool
    status: str
    signs_agree: bool


class ContextFacts(BaseModel):
    kind: Literal["context_cell"] = "context_cell"
    comparison: str
    dimension: str
    cell_x: str
    cell_ref: str
    rows: List[ContextRow] = Field(min_length=4, max_length=4)
    n_x: str
    n_ref: str
    note: str


class Metric(BaseModel):
    name: str
    value: str
    registry_key: str


class OverviewFacts(BaseModel):
    kind: Literal["overview"] = "overview"
    messages: List[str] = Field(min_length=3, max_length=3)
    metrics: List[Metric]
    limitations: List[str] = Field(max_length=6)


Facts = Union[PossessionFacts, ContextFacts, OverviewFacts]

# ---------------------------------------------------------------- (i) possession
SHAP_FACT_NOTE = ("SHAP là đóng góp của từng đặc trưng vào khả năng model chọn lớp được phân loại; nó mô tả cách "
                  "model bắt chước luật weak, không nhân quả.")


def possession_facts(b: Bundle, pid: str) -> PossessionFacts:
    row = b.possessions.set_index("possession_id").loc[pid]
    wf = waterfall_items(b, pid, top=TOP_FEATURES)
    if wf is None:
        raise KeyError(f"{pid}: no SHAP, no facts (facts only for possessions with SHAP)")
    pr = prediction(row)
    if pr["source_key"] != "M4 B0":
        raise KeyError(f"{pid}: prediction is not M4 B0")
    feats = [Feature(name=it["vi_name"], vi_desc=b.features[it["feature"]]["description"],
                     value=fmt(it["value"], it["decimals"]), unit=it["unit"], shap=fmt(it["shap"], 2, sign=True),
                     direction="làm tăng" if it["shap"] > 0 else "làm giảm", level=it["level"], group=it["group"])
             for it in wf["items"]]
    return PossessionFacts(
        possession_id=pid, pred_class=CLASS_VI[pr["pred5"]],
        prob={CLASS_VI[c]: fmt(pr["probs"][c], 2) for c in CLASSES5},
        weak_rule_empty=bool(row["weak_rule_empty"]), top_features=feats, shap_note=SHAP_FACT_NOTE,
        class_caveat=class_caveat(pr["pred5"], b.get_number),
        caveat_required=class_caveat_required(pr["pred5"], b.get_number))


# ---------------------------------------------------------------- (ii) context cell
CONTEXT_NOTE = ("Hiệu là chênh lệch tỉ lệ possession được model phân loại là từng lớp giữa hai nhóm, tính bằng "
                "điểm %, kèm CI Holm. Chỉ mô tả; không có dữ liệu kết quả pha bóng. Một lớp đạt quy tắc kết luận "
                "khi CI Holm không chứa 0, bốn phép độ nhạy cùng dấu và không trùng đặc trưng.")


def context_facts(b: Bundle, comparison: str) -> ContextFacts:
    rows = b.context[b.context["comparison"] == comparison]
    if len(rows) != 4:
        raise KeyError(f"{comparison}: expected 4 rows in the context table")
    dim, xs = ctx.COMPARISON_CELLS[comparison]["x"]
    _, refs = ctx.COMPARISON_CELLS[comparison]["ref"]
    out = []
    for _, r in rows.iterrows():
        signs = {int(r[k]) for k in ("sign_a", "sign_b", "sign_i", "sign_iii")}
        out.append(ContextRow(tactic=CLASS_VI[r["tactic"]], diff_pp=fmt(r["diff_pp"], 2, sign=True),
                              holm_ci=[fmt(r["holm_ci_lo_pp"], 2), fmt(r["holm_ci_hi_pp"], 2)],
                              passed=r["status"] == ctx.STATUS_PASSED, status=r["status_text"], signs_agree=len(signs) == 1))
    first = rows.iloc[0]
    return ContextFacts(comparison=comparison, dimension=ctx.DIMENSION_VI[dim],
                        cell_x=" hoặc ".join(ctx.CELL_VI[c] for c in xs),
                        cell_ref=" hoặc ".join(ctx.CELL_VI[c] for c in refs),
                        rows=out, n_x=str(int(first["n_x"])), n_ref=str(int(first["n_ref"])), note=CONTEXT_NOTE)


# ---------------------------------------------------------------- (iii) overview
_KEY = re.compile(r"\{([a-z0-9_]+)\}")


def _plain(s: str) -> str:
    return s.replace("**", "")


def overview_facts(b: Bundle) -> OverviewFacts:
    g = b.get_number
    # D54: frozen wording (text.*_FACTS_V1), not the page strings, so the overview cache key does not change
    messages = [_plain(f"{t}: {text.fill(body, g)}") for t, body in text.HOME_MESSAGES_FACTS_V1]
    metrics = []
    for title, body in text.CARDS_FACTS_V1:
        for key in _KEY.findall(body):
            metrics.append(Metric(name=f"{title}: {b.numbers[key]['label']}", value=g(key), registry_key=key))
    return OverviewFacts(messages=messages, metrics=metrics,
                         limitations=[_plain(text.fill(x, g)) for x in text.LIMITATIONS])


def build_facts(b: Bundle, kind: str, key: str) -> Facts:
    if kind == "possession":
        return possession_facts(b, key)
    if kind == "context_cell":
        return context_facts(b, key)
    if kind == "overview":
        return overview_facts(b)
    raise ValueError(kind)


# ---------------------------------------------------------------- serialisation and cache key
# D46: for a possession the LLM writes only part (b), the features. (a) class + probability + the rule sentence and
# (c) the class caveat are written by code (llm/compose.py), so these fields are not sent to the LLM.
NOT_SENT = {"possession": ("weak_rule_empty", "class_caveat", "caveat_required")}


def facts_json(f: Facts) -> str:
    """Deterministic JSON (sorted keys, no None fields) of the whole facts: hashed into the cache key."""
    return json.dumps(f.model_dump(exclude_none=True), ensure_ascii=False, sort_keys=True, indent=1)


def payload(f: Facts) -> dict:
    """The part of the facts sent to the LLM (and shown under "Xem dữ liệu đưa cho AI")."""
    d = f.model_dump(exclude_none=True)
    for k in NOT_SENT.get(f.kind, ()):
        d.pop(k, None)
    return d


def payload_json(f: Facts) -> str:
    return json.dumps(payload(f), ensure_ascii=False, sort_keys=True, indent=1)


def cache_key(f: Facts, prompt_sha256: str, provider: str, model: str) -> str:
    """sha256 of the whole facts + sha256 of the prompt text (D46: was prompt_version) + provider + model."""
    raw = "\n".join((facts_json(f), prompt_sha256, provider, model))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
