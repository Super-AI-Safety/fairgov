"""Synthetic consumer-lending data with a documented, known bias mechanism.

Real credit data with protected attributes is (rightly) hard to obtain, and public benchmarks
such as Adult carry well-known quirks. A synthetic set lets the toolkit be tested against a
**known ground truth**: we know exactly how the bias got in, so we can check that the audit
finds it and that mitigations actually address it.

Generative story (all numbers are illustrative):

* Applicants have ``sex``, ``age_band`` and ``region`` (metro / regional / remote).
* True repayment depends only on financial features: income, debt-to-income ratio, credit
  history length and employment tenure. **No protected attribute has a direct causal effect.**
* Structural differences exist: regional and remote applicants earn less on average, and
  younger applicants have shorter credit histories. These are real-world-style differences
  in qualifications, not bias in the model.
* ``postcode_score`` is a pure **proxy**: strongly correlated with region, no effect on repayment.
* **Label bias:** in the historical training labels, a share of remote and regional applicants
  who actually repaid were recorded as defaults (e.g. hardship arrangements misrecorded as
  arrears). ``repaid_hist`` carries this bias; ``repaid`` is the clean ground truth.

A model trained on ``repaid_hist`` learns, through ``postcode_score``, to under-approve
creditworthy remote applicants. That is the harm the audit should detect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PROTECTED = ["sex", "age_band", "region"]
FEATURES = ["income_k", "debt_to_income", "credit_history_years", "employment_years", "postcode_score"]

REGIONS = ["metro", "regional", "remote"]
AGE_BANDS = ["18-29", "30-49", "50+"]


def make_lending(
    n: int = 20_000,
    seed: int = 7,
    label_bias: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Generate applicants.

    ``label_bias`` maps region -> probability that a true repayer is recorded as a default in
    the historical labels. Default: {"remote": 0.30, "regional": 0.12}.
    """
    rng = np.random.default_rng(seed)
    label_bias = {"remote": 0.30, "regional": 0.12} if label_bias is None else label_bias

    sex = rng.choice(["female", "male"], size=n, p=[0.5, 0.5])
    age_band = rng.choice(AGE_BANDS, size=n, p=[0.25, 0.45, 0.30])
    region = rng.choice(REGIONS, size=n, p=[0.65, 0.25, 0.10])

    region_income = np.select([region == "metro", region == "regional"], [0.0, -0.12], -0.22)
    sex_income = np.where(sex == "female", -0.06, 0.0)
    age_income = np.select([age_band == "18-29", age_band == "30-49"], [-0.20, 0.05], 0.0)
    income_k = np.exp(rng.normal(4.35 + region_income + sex_income + age_income, 0.38))

    hist_mean = np.select([age_band == "18-29", age_band == "30-49"], [3.0, 9.0], 16.0)
    credit_history_years = np.clip(rng.normal(hist_mean, 3.0), 0, 45)
    employment_years = np.clip(rng.gamma(2.0, np.select([age_band == "18-29"], [1.2], 3.2)), 0, 40)
    debt_to_income = np.clip(rng.beta(2.2, 5.0, size=n) * 1.2, 0.01, 1.2)

    region_code = np.select([region == "metro", region == "regional"], [0.0, 1.0], 2.0)
    postcode_score = region_code + rng.normal(0, 0.35, size=n)

    logit = (
        -1.15
        + 1.25 * (np.log(income_k) - 4.3)
        - 3.2 * (debt_to_income - 0.33)
        + 0.06 * (credit_history_years - 8)
        + 0.08 * (employment_years - 4)
        + 1.9
    )
    p_repay = 1 / (1 + np.exp(-logit))
    repaid = (rng.random(n) < p_repay).astype(int)

    flip_p = np.array([label_bias.get(r, 0.0) for r in region])
    flipped = (repaid == 1) & (rng.random(n) < flip_p)
    repaid_hist = np.where(flipped, 0, repaid)

    return pd.DataFrame(
        {
            "applicant_id": np.arange(n),
            "sex": sex,
            "age_band": age_band,
            "region": region,
            "income_k": income_k.round(1),
            "debt_to_income": debt_to_income.round(3),
            "credit_history_years": credit_history_years.round(1),
            "employment_years": employment_years.round(1),
            "postcode_score": postcode_score.round(3),
            "p_repay_true": p_repay.round(4),
            "repaid": repaid,
            "repaid_hist": repaid_hist,
        }
    )
