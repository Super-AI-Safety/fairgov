"""Policy-as-code release gate.

A fairness policy is a YAML file of rules. Each rule names an attribute (or intersection), a
disparity metric, a comparison and a threshold, and says whether a breach **blocks** a release or
only **warns**. ``fairgov audit --policy policy.yaml --fail-on-block`` exits non-zero on a blocking
breach, so the gate drops straight into CI.

Uncertainty is handled explicitly with ``ci_mode``:

* ``point`` - judge the point estimate (default);
* ``strict`` - precautionary: the *worst* end of the confidence interval must pass;
* ``lenient`` - breach only when the *whole* interval is on the wrong side of the threshold
  (i.e. the breach is statistically clear).

Example::

    name: Consumer lending fairness policy
    version: "1.0"
    min_group_size: 50
    ci_mode: point
    rules:
      - id: FG-01
        attribute: region
        metric: equal_opportunity_difference
        op: "<="
        threshold: 0.05
        severity: block
        rationale: Creditworthy applicants should be approved at similar rates in every region.
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from .metrics import DISPARITY_METRICS, WORSE_WHEN, FairnessAudit

OPS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt}


class Rule(BaseModel):
    id: str
    attribute: str
    metric: Literal[tuple(DISPARITY_METRICS)]  # type: ignore[valid-type]
    op: Literal["<=", "<", ">=", ">"]
    threshold: float
    severity: Literal["block", "warn"] = "block"
    rationale: str = ""
    basis: list[str] = Field(default_factory=list)


class Policy(BaseModel):
    name: str
    version: str = "1.0"
    min_group_size: int = 30
    confidence: float = 0.95
    ci_mode: Literal["point", "strict", "lenient"] = "point"
    rules: list[Rule]

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


class RuleResult(BaseModel):
    rule: Rule
    value: float | None
    ci: tuple[float, float] | None
    judged_value: float | None
    passed: bool
    status: Literal["pass", "warn", "block", "not_evaluated"]
    note: str = ""


class GateResult(BaseModel):
    policy: str
    version: str
    ci_mode: str
    results: list[RuleResult]

    @property
    def blocked(self) -> bool:
        return any(r.status == "block" for r in self.results)

    @property
    def verdict(self) -> str:
        if self.blocked:
            return "BLOCK"
        if any(r.status in ("warn", "not_evaluated") for r in self.results):
            return "PASS WITH WARNINGS"
        return "PASS"


def _judged(value: float, ci: tuple[float, float] | None, metric: str, mode: str) -> float:
    if mode == "point" or ci is None:
        return value
    lo, hi = ci
    worse_high = WORSE_WHEN[metric] > 0
    if mode == "strict":
        return hi if worse_high else lo
    return lo if worse_high else hi  # lenient


def evaluate(policy: Policy, audit: FairnessAudit) -> GateResult:
    results = []
    for rule in policy.rules:
        try:
            a = audit.get(rule.attribute)
        except KeyError:
            results.append(
                RuleResult(
                    rule=rule,
                    value=None,
                    ci=None,
                    judged_value=None,
                    passed=False,
                    status="not_evaluated",
                    note=f"attribute '{rule.attribute}' was not audited",
                )
            )
            continue
        value = a.value(rule.metric)
        if value != value:  # NaN
            results.append(
                RuleResult(
                    rule=rule,
                    value=None,
                    ci=None,
                    judged_value=None,
                    passed=False,
                    status="not_evaluated",
                    note="metric unavailable (too few eligible groups or no scores)",
                )
            )
            continue
        ci = a.ci.get(rule.metric)
        judged = _judged(value, ci, rule.metric, policy.ci_mode)
        ok = OPS[rule.op](judged, rule.threshold)
        status = "pass" if ok else rule.severity
        results.append(RuleResult(rule=rule, value=value, ci=ci, judged_value=judged, passed=ok, status=status))
    return GateResult(policy=policy.name, version=policy.version, ci_mode=policy.ci_mode, results=results)
