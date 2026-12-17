"""Group fairness metrics with bootstrap confidence intervals and intersectional groups.

Conventions
-----------
* ``y_true`` and ``y_pred`` are binary, with **1 = the favourable outcome** (approved, hired,
  not flagged). Metrics are reported from the point of view of the person affected.
* ``sensitive`` is one or more columns of protected or otherwise relevant attributes. Several
  columns are combined into intersectional groups ("female × 18-29").
* Groups smaller than ``min_group_size`` are reported but excluded from disparity summaries,
  because a rate estimated from a handful of people is noise, not evidence.

Disparity summaries compare the best- and worst-off eligible groups:

=============================  =============================================  ==================
metric                         definition                                     "fair" value
=============================  =============================================  ==================
demographic_parity_difference  max - min selection rate                      0
demographic_parity_ratio       min / max selection rate ("four-fifths" test)  1  (>= 0.8 heuristic)
equal_opportunity_difference   max - min true positive rate                   0
equalized_odds_difference      max(TPR gap, FPR gap)                          0
fpr_difference                 max - min false positive rate                  0
predictive_parity_difference   max - min positive predictive value            0
accuracy_difference            max - min accuracy                             0
calibration_gap                max group expected calibration error (ECE)    0
=============================  =============================================  ==================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

SEP = " × "

RATE_COLUMNS = ["selection_rate", "tpr", "fpr", "fnr", "ppv", "accuracy"]

DISPARITY_METRICS = [
    "demographic_parity_difference",
    "demographic_parity_ratio",
    "equal_opportunity_difference",
    "equalized_odds_difference",
    "fpr_difference",
    "predictive_parity_difference",
    "accuracy_difference",
    "calibration_gap",
]

# Direction: +1 means larger is worse, -1 means smaller is worse (used by the policy gate)
WORSE_WHEN = {m: +1 for m in DISPARITY_METRICS} | {"demographic_parity_ratio": -1}


def make_groups(sensitive: pd.DataFrame | pd.Series) -> pd.Series:
    """Combine one or more sensitive columns into a single group label per row."""
    if isinstance(sensitive, pd.Series):
        return sensitive.astype(str).rename(sensitive.name or "group")
    if sensitive.shape[1] == 1:
        col = sensitive.columns[0]
        return sensitive[col].astype(str).rename(col)
    name = SEP.join(map(str, sensitive.columns))
    return sensitive.astype(str).agg(SEP.join, axis=1).rename(name)


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width ECE: weighted mean |observed rate - mean score| across score bins."""
    if len(y_true) == 0:
        return float("nan")
    bins = np.clip((y_score * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - y_score[m].mean())
    return float(ece)


def _rates(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    tp = float(np.sum((y == 1) & (p == 1)))
    fp = float(np.sum((y == 0) & (p == 1)))
    fn = float(np.sum((y == 1) & (p == 0)))
    tn = float(np.sum((y == 0) & (p == 0)))
    n = tp + fp + fn + tn
    return {
        "selection_rate": _safe_div(tp + fp, n),
        "tpr": _safe_div(tp, tp + fn),
        "fpr": _safe_div(fp, fp + tn),
        "fnr": _safe_div(fn, tp + fn),
        "ppv": _safe_div(tp, tp + fp),
        "accuracy": _safe_div(tp + tn, n),
    }


def group_table(
    y_true,
    y_pred,
    groups: pd.Series,
    y_score=None,
    min_group_size: int = 30,
) -> pd.DataFrame:
    """Per-group outcome rates. One row per group, sorted by group label."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    s = None if y_score is None else np.asarray(y_score, dtype=float)
    g = np.asarray(groups.astype(str))
    rows = []
    for label in sorted(pd.unique(g)):
        m = g == label
        row: dict[str, Any] = {"group": label, "n": int(m.sum()), "base_rate": float(y[m].mean())}
        row |= _rates(y[m], p[m])
        if s is not None:
            row["mean_score"] = float(s[m].mean())
            row["ece"] = expected_calibration_error(y[m], s[m])
        row["small"] = bool(m.sum() < min_group_size)
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def disparities(table: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Summarise a group table into disparity metrics over groups that are large enough."""
    t = table[~table["small"]] if "small" in table else table
    out: dict[str, dict[str, Any]] = {}
    if len(t) < 2:
        return out

    def spread(col: str) -> tuple[float, str, str]:
        v = t[col].dropna()
        if len(v) < 2:
            return float("nan"), "", ""
        return float(v.max() - v.min()), str(v.idxmax()), str(v.idxmin())

    sr = t["selection_rate"].dropna()
    d, hi, lo = spread("selection_rate")
    out["demographic_parity_difference"] = {"value": d, "best": hi, "worst": lo}
    out["demographic_parity_ratio"] = {
        "value": _safe_div(sr.min(), sr.max()),
        "best": str(sr.idxmax()),
        "worst": str(sr.idxmin()),
    }
    d, hi, lo = spread("tpr")
    out["equal_opportunity_difference"] = {"value": d, "best": hi, "worst": lo}
    d_fpr, hi_f, lo_f = spread("fpr")
    out["fpr_difference"] = {"value": d_fpr, "highest": hi_f, "lowest": lo_f}
    eo = np.nanmax([out["equal_opportunity_difference"]["value"], d_fpr])
    driver = "tpr" if out["equal_opportunity_difference"]["value"] >= d_fpr else "fpr"
    out["equalized_odds_difference"] = {"value": float(eo), "driver": driver}
    d, hi, lo = spread("ppv")
    out["predictive_parity_difference"] = {"value": d, "best": hi, "worst": lo}
    d, hi, lo = spread("accuracy")
    out["accuracy_difference"] = {"value": d, "best": hi, "worst": lo}
    if "ece" in t:
        e = t["ece"].dropna()
        out["calibration_gap"] = {"value": float(e.max()), "worst": str(e.idxmax())}
    return out


def _bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    g: pd.Series,
    s: np.ndarray | None,
    min_group_size: int,
    n_boot: int,
    alpha: float,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Percentile CIs for each disparity metric, resampling within each group (stratified)."""
    rng = np.random.default_rng(seed)
    garr = np.asarray(g)
    idx_by_group = [np.flatnonzero(garr == label) for label in pd.unique(garr)]
    draws: dict[str, list[float]] = {m: [] for m in DISPARITY_METRICS}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_group])
        tab = group_table(y[idx], p[idx], g.iloc[idx], None if s is None else s[idx], min_group_size)
        for m, v in disparities(tab).items():
            draws[m].append(v["value"])
    ci = {}
    for m, vals in draws.items():
        v = np.asarray(vals, dtype=float)
        v = v[~np.isnan(v)]
        if len(v):
            ci[m] = (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2)))
    return ci


@dataclass
class AttributeAudit:
    attribute: str
    table: pd.DataFrame
    disparities: dict[str, dict[str, Any]]
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)

    def value(self, metric: str) -> float:
        return float(self.disparities.get(metric, {}).get("value", float("nan")))

    def to_dict(self) -> dict[str, Any]:
        return {
            "attribute": self.attribute,
            "groups": self.table.reset_index().to_dict(orient="records"),
            "disparities": {
                m: v | ({"ci": list(self.ci[m])} if m in self.ci else {}) for m, v in self.disparities.items()
            },
        }


@dataclass
class FairnessAudit:
    overall: dict[str, float]
    attributes: list[AttributeAudit]
    min_group_size: int
    confidence: float

    def get(self, attribute: str) -> AttributeAudit:
        for a in self.attributes:
            if a.attribute == attribute:
                return a
        raise KeyError(attribute)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "min_group_size": self.min_group_size,
            "confidence": self.confidence,
            "attributes": [a.to_dict() for a in self.attributes],
        }


def audit(
    df: pd.DataFrame,
    label: str,
    pred: str,
    sensitive: list[str],
    score: str | None = None,
    intersections: list[list[str]] | None = None,
    min_group_size: int = 30,
    n_boot: int = 300,
    confidence: float = 0.95,
    seed: int = 0,
) -> FairnessAudit:
    """Audit predictions for each sensitive attribute and each requested intersection."""
    y = df[label].to_numpy().astype(int)
    p = df[pred].to_numpy().astype(int)
    s = None if score is None else df[score].to_numpy(dtype=float)
    overall = {"n": int(len(df)), "base_rate": float(y.mean())} | _rates(y, p)
    if s is not None:
        overall["ece"] = expected_calibration_error(y, s)

    specs: list[list[str]] = [[a] for a in sensitive] + [list(i) for i in (intersections or [])]
    results = []
    for cols in specs:
        g = make_groups(df[cols]).reset_index(drop=True)
        tab = group_table(y, p, g, s, min_group_size)
        disp = disparities(tab)
        ci = _bootstrap(y, p, g, s, min_group_size, n_boot, 1 - confidence, seed) if n_boot else {}
        results.append(AttributeAudit(SEP.join(cols), tab, disp, ci))
    return FairnessAudit(overall, results, min_group_size, confidence)
