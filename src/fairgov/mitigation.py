"""Bias mitigation: pre-processing (reweighing) and post-processing (group thresholds).

Both techniques are well established, but they are not interchangeable and they are not free:

* **Reweighing** (Kamiran & Calders, 2012) changes training sample weights so that the label is
  statistically independent of the group in the weighted training data. The protected attribute
  is used at training time only, not when deciding on an individual application.
* **Group-specific thresholds** (Hardt, Price & Srebro, 2016) pick a different decision threshold
  per group so that a chosen error rate matches across groups. This needs the protected attribute
  *at decision time*, which in many jurisdictions and sectors amounts to treating people
  differently because of a protected attribute. ``fairgov`` reports it as an analytical
  benchmark (how much of the gap is thresholding?) and flags it for legal review; it should not
  be deployed without that review.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LEGAL_FLAG_GROUP_THRESHOLDS = (
    "Uses the protected attribute at decision time. Likely to be direct discrimination or "
    "disparate treatment in many jurisdictions (e.g. Australian federal anti-discrimination Acts, "
    "US ECOA/Regulation B, EU equal-treatment law). Benchmark only unless legal review approves "
    "it, e.g. as a lawful special measure."
)


def reweighing_weights(groups: pd.Series, y: np.ndarray) -> np.ndarray:
    """Kamiran & Calders weights: w(g, y) = P(g) P(y) / P(g, y)."""
    g = np.asarray(groups.astype(str))
    y = np.asarray(y).astype(int)
    n = len(y)
    w = np.empty(n, dtype=float)
    p_y = {v: np.mean(y == v) for v in (0, 1)}
    for label in pd.unique(g):
        mg = g == label
        p_g = mg.mean()
        for v in (0, 1):
            m = mg & (y == v)
            if m.any():
                w[m] = p_g * p_y[v] / (m.sum() / n)
    return w


@dataclass
class GroupThresholds:
    """Per-group thresholds equalising true positive rate (equal opportunity) or selection rate."""

    criterion: str = "equal_opportunity"  # or "demographic_parity"
    target: float | None = None
    thresholds: dict[str, float] = field(default_factory=dict)
    default: float = 0.5
    legal_flag: str = LEGAL_FLAG_GROUP_THRESHOLDS

    def fit(self, scores: np.ndarray, y: np.ndarray, groups: pd.Series, base_threshold: float = 0.5):
        scores = np.asarray(scores, dtype=float)
        y = np.asarray(y).astype(int)
        g = np.asarray(groups.astype(str))
        self.default = base_threshold
        if self.target is None:
            ref = y == 1 if self.criterion == "equal_opportunity" else np.ones_like(y, bool)
            self.target = float(np.mean(scores[ref] >= base_threshold))
        for label in pd.unique(g):
            m = g == label
            pool = scores[m & (y == 1)] if self.criterion == "equal_opportunity" else scores[m]
            if len(pool) == 0:
                self.thresholds[label] = base_threshold
                continue
            # threshold t such that P(score >= t) == target within the pool
            self.thresholds[label] = float(np.quantile(pool, 1 - self.target, method="lower"))
        return self

    def predict(self, scores: np.ndarray, groups: pd.Series) -> np.ndarray:
        g = np.asarray(groups.astype(str))
        t = np.array([self.thresholds.get(label, self.default) for label in g])
        return (np.asarray(scores) >= t).astype(int)
