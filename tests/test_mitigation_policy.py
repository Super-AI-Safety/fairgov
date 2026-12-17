import numpy as np
import pandas as pd
import pytest

from fairgov.metrics import audit
from fairgov.mitigation import GroupThresholds, reweighing_weights
from fairgov.policy import Policy, Rule, evaluate


def test_reweighing_makes_label_independent_of_group():
    rng = np.random.default_rng(0)
    g = pd.Series(rng.choice(["a", "b"], 5000, p=[0.7, 0.3]))
    y = (rng.random(5000) < np.where(g == "a", 0.7, 0.3)).astype(int)
    w = reweighing_weights(g, y)
    for label in ("a", "b"):
        m = (g == label).to_numpy()
        assert np.average(y[m], weights=w[m]) == pytest.approx(y.mean(), abs=1e-9)
    assert w.sum() == pytest.approx(len(y))


def test_group_thresholds_equalise_tpr_on_fit_data():
    rng = np.random.default_rng(0)
    n = 6000
    g = pd.Series(rng.choice(["a", "b"], n))
    y = rng.integers(0, 2, n)
    s = np.clip(0.5 * y + rng.normal(0.25, 0.2, n) - np.where(g == "b", 0.15, 0.0), 0, 1)
    gt = GroupThresholds().fit(s, y, g, base_threshold=0.5)
    p = gt.predict(s, g)
    tpr = {k: p[(g == k).to_numpy() & (y == 1)].mean() for k in ("a", "b")}
    assert abs(tpr["a"] - tpr["b"]) < 0.01
    assert gt.thresholds["b"] < gt.thresholds["a"]
    assert "protected attribute at decision time" in gt.legal_flag


@pytest.fixture
def biased_audit():
    rng = np.random.default_rng(3)
    n = 4000
    df = pd.DataFrame({"grp": rng.choice(["u", "v"], n), "y": rng.integers(0, 2, n)})
    df["p"] = np.where(df.y == 1, rng.random(n) < np.where(df.grp == "v", 0.70, 0.80), rng.random(n) < 0.3)
    df["p"] = df["p"].astype(int)
    return audit(df, "y", "p", ["grp"], n_boot=200)


def _policy(threshold, mode="point", severity="block"):
    return Policy(
        name="t",
        ci_mode=mode,
        rules=[
            Rule(
                id="R1",
                attribute="grp",
                metric="equal_opportunity_difference",
                op="<=",
                threshold=threshold,
                severity=severity,
            )
        ],
    )


def test_gate_point_mode(biased_audit):
    v = biased_audit.get("grp").value("equal_opportunity_difference")
    assert 0.05 < v < 0.15
    assert evaluate(_policy(0.2), biased_audit).verdict == "PASS"
    assert evaluate(_policy(0.02), biased_audit).blocked
    assert evaluate(_policy(0.02, severity="warn"), biased_audit).verdict == "PASS WITH WARNINGS"


def test_gate_ci_modes(biased_audit):
    att = biased_audit.get("grp")
    lo, hi = att.ci["equal_opportunity_difference"]
    mid = att.value("equal_opportunity_difference")
    between = (mid + hi) / 2  # point passes, upper CI bound breaches
    assert not evaluate(_policy(between, "point"), biased_audit).blocked
    assert evaluate(_policy(between, "strict"), biased_audit).blocked
    below = (lo + mid) / 2  # point breaches, lower CI bound passes
    assert evaluate(_policy(below, "point"), biased_audit).blocked
    assert not evaluate(_policy(below, "lenient"), biased_audit).blocked


def test_gate_reports_unaudited_attribute(biased_audit):
    pol = Policy(name="t", rules=[Rule(id="R", attribute="missing", metric="calibration_gap", op="<=", threshold=1)])
    res = evaluate(pol, biased_audit)
    assert res.results[0].status == "not_evaluated"
    assert res.verdict == "PASS WITH WARNINGS"


def test_policy_rejects_unknown_metric():
    with pytest.raises(ValueError):
        Rule(id="x", attribute="a", metric="vibes", op="<=", threshold=0.1)
