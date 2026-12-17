"""Explain *why* a disparity exists, not just that it exists.

A gap in approval rates between groups can come from very different places, and the right
response differs:

* **Different base rates, well-calibrated scores** - the model's scores track observed outcomes
  equally well for every group, and the gap mirrors a real difference in the outcome. This is a
  policy question (is the outcome itself shaped by disadvantage? is the decision rule
  proportionate?), not evidence that the model mis-scores the group.
* **Miscalibration against the group** - the model systematically under-predicts the observed
  outcome for a group (mean score well below the observed rate). This is the signature of
  label/measurement bias or a proxy variable, and is a defect to fix.
* **Error-rate gap at similar calibration** - the score is fair on average but the threshold
  turns it into unequal error rates (different score distributions). Threshold and
  decision-design question.

These are heuristics over the evaluation data, labelled as such in the report. They need
domain review; they do not replace it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .metrics import AttributeAudit


@dataclass
class Finding:
    attribute: str
    kind: str
    severity: str  # "high" | "medium" | "info"
    message: str


def diagnose(a: AttributeAudit, calib_tol: float = 0.05, gap_tol: float = 0.05) -> list[Finding]:
    t: pd.DataFrame = a.table[~a.table["small"]]
    findings: list[Finding] = []
    if len(t) < 2:
        return findings

    small = a.table[a.table["small"]]
    if len(small):
        findings.append(
            Finding(
                a.attribute,
                "small_groups",
                "medium",
                f"{len(small)} group(s) below the minimum size were excluded from disparity metrics: "
                + ", ".join(f"{g} (n={int(r.n)})" for g, r in small.iterrows())
                + ". Absence of evidence is not evidence of fairness for these groups.",
            )
        )

    if "mean_score" in t:
        bias = (t["mean_score"] - t["base_rate"]).rename("calibration_in_large")
        under = bias[bias < -calib_tol]
        over = bias[bias > calib_tol]
        for g, v in under.items():
            findings.append(
                Finding(
                    a.attribute,
                    "under_prediction",
                    "high",
                    f"Scores under-predict the observed outcome for '{g}' by {abs(v):.3f} "
                    f"(mean score {t.loc[g, 'mean_score']:.3f} vs observed rate {t.loc[g, 'base_rate']:.3f}). "
                    "Likely label/measurement bias or a proxy feature; investigate training labels and "
                    "features correlated with this attribute.",
                )
            )
        for g, v in over.items():
            findings.append(
                Finding(
                    a.attribute,
                    "over_prediction",
                    "medium",
                    f"Scores over-predict the observed outcome for '{g}' by {v:.3f}.",
                )
            )
        sr_gap = a.value("demographic_parity_difference")
        br_gap = float(t["base_rate"].max() - t["base_rate"].min())
        if sr_gap > gap_tol and under.empty and over.empty:
            findings.append(
                Finding(
                    a.attribute,
                    "base_rate_difference",
                    "info",
                    f"Selection-rate gap {sr_gap:.3f} with scores calibrated within ±{calib_tol} for every group; "
                    f"observed outcome rates differ by {br_gap:.3f}. The gap tracks a real difference in the "
                    "outcome. Assess whether that difference reflects structural disadvantage and whether the "
                    "decision rule is proportionate (a policy and legal question, not a scoring defect).",
                )
            )

    eo = a.value("equal_opportunity_difference")
    if eo > gap_tol:
        worst = a.disparities["equal_opportunity_difference"]["worst"]
        findings.append(
            Finding(
                a.attribute,
                "opportunity_gap",
                "high" if eo > 2 * gap_tol else "medium",
                f"Qualified members of '{worst}' are approved {eo:.1%} less often than the best-off group "
                "(true positive rate gap).",
            )
        )
    return findings
