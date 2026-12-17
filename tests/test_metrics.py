import numpy as np
import pandas as pd
import pytest

from fairgov.metrics import audit, disparities, expected_calibration_error, group_table, make_groups


@pytest.fixture
def toy():
    # group a: 4 qualified (3 approved), 4 unqualified (1 approved)
    # group b: 4 qualified (2 approved), 4 unqualified (2 approved)
    return pd.DataFrame(
        {
            "g": ["a"] * 8 + ["b"] * 8,
            "y": [1, 1, 1, 1, 0, 0, 0, 0] * 2,
            "p": [1, 1, 1, 0, 1, 0, 0, 0] + [1, 1, 0, 0, 1, 1, 0, 0],
        }
    )


def test_group_rates_by_hand(toy):
    t = group_table(toy.y, toy.p, toy.g, min_group_size=1)
    assert t.loc["a", "selection_rate"] == pytest.approx(4 / 8)
    assert t.loc["a", "tpr"] == pytest.approx(3 / 4)
    assert t.loc["a", "fpr"] == pytest.approx(1 / 4)
    assert t.loc["b", "tpr"] == pytest.approx(2 / 4)
    assert t.loc["b", "fpr"] == pytest.approx(2 / 4)
    assert t.loc["a", "ppv"] == pytest.approx(3 / 4)
    d = disparities(t)
    assert d["demographic_parity_difference"]["value"] == pytest.approx(0.0)
    assert d["equal_opportunity_difference"]["value"] == pytest.approx(0.25)
    assert d["equal_opportunity_difference"]["worst"] == "b"
    assert d["fpr_difference"]["value"] == pytest.approx(0.25)
    assert d["equalized_odds_difference"]["value"] == pytest.approx(0.25)


def test_matches_fairlearn():
    fl = pytest.importorskip("fairlearn.metrics")
    rng = np.random.default_rng(0)
    n = 3000
    g = rng.choice(["x", "y", "z"], size=n, p=[0.5, 0.3, 0.2])
    y = rng.integers(0, 2, n)
    p = (rng.random(n) < np.where(g == "x", 0.6, 0.4)).astype(int)
    t = group_table(y, p, pd.Series(g), min_group_size=1)
    d = disparities(t)
    assert d["demographic_parity_difference"]["value"] == pytest.approx(
        fl.demographic_parity_difference(y, p, sensitive_features=g)
    )
    assert d["demographic_parity_ratio"]["value"] == pytest.approx(
        fl.demographic_parity_ratio(y, p, sensitive_features=g)
    )
    assert d["equalized_odds_difference"]["value"] == pytest.approx(
        fl.equalized_odds_difference(y, p, sensitive_features=g)
    )
    mf = fl.MetricFrame(metrics=fl.true_positive_rate, y_true=y, y_pred=p, sensitive_features=g)
    assert d["equal_opportunity_difference"]["value"] == pytest.approx(mf.difference())


def test_small_groups_excluded_from_disparities(toy):
    extra = pd.DataFrame({"g": ["c"] * 3, "y": [1, 1, 1], "p": [0, 0, 0]})
    df = pd.concat([toy, extra])
    t = group_table(df.y, df.p, df.g, min_group_size=5)
    assert bool(t.loc["c", "small"])
    d = disparities(t)
    assert d["equal_opportunity_difference"]["worst"] == "b"  # c (TPR 0) ignored


def test_intersections_and_ci():
    rng = np.random.default_rng(1)
    n = 2000
    df = pd.DataFrame(
        {
            "sex": rng.choice(["f", "m"], n),
            "region": rng.choice(["metro", "remote"], n),
            "y": rng.integers(0, 2, n),
        }
    )
    df["p"] = (rng.random(n) < np.where(df.region == "remote", 0.3, 0.6)).astype(int)
    a = audit(df, "y", "p", ["sex", "region"], intersections=[["sex", "region"]], n_boot=100)
    att = a.get("sex × region")
    assert len(att.table) == 4
    lo, hi = att.ci["demographic_parity_difference"]
    assert lo <= att.value("demographic_parity_difference") <= hi
    assert a.get("region").value("demographic_parity_ratio") < 0.6


def test_make_groups_single_and_multi():
    df = pd.DataFrame({"a": ["x", "y"], "b": [1, 2]})
    assert list(make_groups(df[["a"]])) == ["x", "y"]
    assert list(make_groups(df[["a", "b"]])) == ["x × 1", "y × 2"]


def test_ece_perfect_and_biased():
    y = np.array([0, 1] * 500)
    assert expected_calibration_error(y, np.full(1000, 0.5)) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(1000, 0.2)) == pytest.approx(0.3)
