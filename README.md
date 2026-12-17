# fairgov

![fairgov: fairness you can measure, governance you can evidence](docs/assets/fairgov-banner.png)

**Fairness you can measure. Governance you can evidence.** `fairgov` audits an ML system's
decisions for group fairness (with confidence intervals and intersectional groups), explains
*where* each disparity comes from, compares mitigations, including their legal implications,
and enforces a version-controlled fairness policy as a CI release gate. It then assembles a
regulator-ready evidence pack mapped to the **EU AI Act**, Australia's **Guidance for AI Adoption**
and **Privacy Act** automated decision-making rules, and the **NIST AI Risk Management Framework**.

[![CI](https://github.com/Super-AI-Safety/fairgov/actions/workflows/ci.yml/badge.svg)](https://github.com/Super-AI-Safety/fairgov/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![licence](https://img.shields.io/badge/licence-Apache--2.0-green)

Most fairness libraries stop at a metric. Most governance templates stop at a checklist. The gap
between them is where real reviews get stuck: *is this gap a model defect or a real difference?
Which fix can we lawfully deploy? What exactly did we test, against which threshold, and can we
prove it later?* `fairgov` is built for that gap.

## What it does

| Stage | What you get |
|---|---|
| **Measure** | Selection rate, TPR, FPR, precision, accuracy and calibration (ECE) per group; eight disparity metrics; stratified bootstrap CIs; intersectional groups; small groups reported but excluded from summaries. Metrics are cross-checked against Microsoft's `fairlearn` in the tests. |
| **Diagnose** | Separates three causes that need different responses: under-prediction for a group (label bias or proxy: a defect), gaps that track a real outcome difference with calibrated scores (a policy question), and threshold-driven error gaps. |
| **Mitigate** | Reweighing (Kamiran & Calders) and per-group thresholds (Hardt et al.), compared on the same data. Options that use a protected attribute at decision time carry a **legal flag** and are reported as benchmarks only. |
| **Gate** | Fairness acceptance criteria in YAML (`block` / `warn`), judged on the point estimate or, more cautiously, on the CI bounds. `--fail-on-block` turns a breach into a failing CI job. |
| **Govern** | Regulatory screening that shows its reasoning (EU AI Act Art. 5, Art. 6 / Annex III, Art. 50; Australian guidance, Privacy Act ADM transparency, anti-discrimination law), a 12-control register mapped across frameworks, a model card, and a SHA-256 evidence manifest. |

## Quick start

```bash
pip install -e ".[dev]"

# Full case study: biased training labels -> audit -> mitigations -> gate -> evidence pack
fairgov demo                                   # writes examples/lending/report/

# Audit your own decisions
fairgov audit --data decisions.csv --label outcome --pred decision --score score \
  --sensitive sex age_band region --intersect sex,region \
  --policy policy.yaml --system system.yaml --out report/ --fail-on-block

# Regulatory screening only
fairgov classify system.yaml
```

The input is a CSV with one row per decision: the observed outcome, the decision, optionally the
model score, and the sensitive attributes. **1 is the favourable outcome** (approved, hired, not
flagged).

## Case study: a lending model trained on biased labels

[`examples/lending`](examples/lending) is a synthetic personal-loan book with a **known, planted
bias** (`fairgov.data.make_lending`). Repayment depends only on financial features, but in the
historical labels, 30% of remote and 12% of regional applicants who repaid were recorded as
defaults (think hardship arrangements logged as arrears). A `postcode_score` feature predicts
region but not repayment. Because the cause is known, we can check that the audit finds it and that
the fixes work. The full output is in
[`examples/lending/report/report.md`](examples/lending/report/report.md).

Results on 6,000 held-out applicants, scored against their true repayment outcome:

| Option | AUC | Region: TPR gap | Region: calibration (worst ECE) | Gate |
|---|---:|---:|---:|---|
| Baseline (all features) | 0.724 | 0.268 | 0.154 | ⛔ BLOCK |
| Drop proxy | 0.728 | 0.091 | 0.053 | ⛔ BLOCK |
| Reweigh | 0.730 | 0.045 | 0.062 | ⚠️ PASS WITH WARNINGS |
| **Drop proxy + reweigh** (selected) | 0.729 | 0.066 | 0.058 | ⚠️ PASS WITH WARNINGS |
| Group thresholds (benchmark, ⚠️ legal flag) | 0.724 | 0.020 | 0.154 | ⛔ BLOCK |

What the evidence pack shows:

- **The audit finds the planted bias, and names its mechanism.** For remote applicants, baseline
  scores under-predict repayment by 0.14. That is the signature of label bias, not of a real
  difference. Only 59% of remote applicants who would repay are approved, against 86% in metro areas.
- **Fixing the labels improves accuracy as well as fairness.** Reweighing raises AUC against the
  true outcomes (0.724 → 0.730), because the model stops learning the recording error.
- **Dropping the proxy alone is not enough.** Income still carries region information, and the labels are still wrong.
- **Group thresholds hide the problem rather than fix it.** They close the approval gap (0.020), but
  the scores stay miscalibrated, so the gate still blocks. They also use region at decision time,
  which is flagged for legal review.
- **The remaining warnings are the honest part.** Applicants aged 18–29 who would repay are approved
  40 points less often, yet scores are well calibrated for every age band: the gap follows shorter
  credit histories. Calibration and equal opportunity cannot both hold when base rates differ, so
  the policy makes this a `warn`, and the pack asks for a documented proportionality review
  instead of pretending a metric can settle it. The same goes for the intersectional gap for
  `female × remote` (0.109).

## Policy as code

```yaml
name: Retail credit fairness policy
version: "1.2"
min_group_size: 50
ci_mode: point          # or strict (worst CI bound must pass) / lenient (breach must be clear)
rules:
  - id: FG-01
    attribute: region
    metric: equal_opportunity_difference
    op: "<="
    threshold: 0.08
    severity: block
    rationale: Applicants who would repay should be approved at similar rates in every region.
  - id: FG-05
    attribute: age_band
    metric: equal_opportunity_difference
    op: "<="
    threshold: 0.10
    severity: warn
    rationale: Credit history legitimately varies with age; a large gap needs a proportionality review.
```

Metrics: `demographic_parity_difference`, `demographic_parity_ratio`,
`equal_opportunity_difference`, `equalized_odds_difference`, `fpr_difference`,
`predictive_parity_difference`, `accuracy_difference` and `calibration_gap`. Definitions are in
[`metrics.py`](src/fairgov/metrics.py).

In CI, as in this repo's own [`fairness-gate` job](.github/workflows/ci.yml):

```yaml
- run: fairgov audit --data build/decisions.csv --label repaid --pred approve --score score
         --sensitive region sex age_band --policy policy.yaml --system system.yaml
         --out build/gate --fail-on-block
- run: cat build/gate/report.md >> "$GITHUB_STEP_SUMMARY"
```

## Governance screening

`system.yaml` declares what the system is for, where it is deployed and how decisions are made.
`fairgov classify` applies documented rules and returns `applies` / `does_not_apply` /
`needs_review` / `prohibited`, each with reasons and sources. For the lending example:

- **EU AI Act: high-risk.** Creditworthiness assessment is Annex III point 5(b), and because the
  system profiles people, the Art. 6(3) derogation is unavailable. The pack lists provider and
  deployer obligations, including the Art. 27 fundamental rights impact assessment that applies to
  credit-scoring deployers, and the Annex III application date of **2 December 2027** set by the
  Digital Omnibus on AI.
- **Australia.** The NAIC *Guidance for AI Adoption* (October 2025) and its six practices, which
  replaced the Voluntary AI Safety Standard's ten guardrails. The **Privacy Act automated
  decision-making disclosure** that applies from 10 December 2026. Federal anti-discrimination
  Acts, where indirect discrimination through proxies is the main model risk.
- **NIST AI RMF 1.0.** Used as a cross-walk (GOVERN / MAP / MEASURE / MANAGE).

The **control register** marks each of 12 controls as evidenced (generated by fairgov) or
outstanding (owner input needed: impact assessment, transparency notice, monitoring plan). A model
audit is necessary but not sufficient, and the report says so.

> Regulatory content is a screening aid that shows its reasoning, **not legal advice**. The
> catalogue is in [`frameworks/controls.yaml`](src/fairgov/frameworks/controls.yaml) with sources
> and an "as at" date (17 December 2026). Regulators keep moving, so re-check it before relying on it.

## Design decisions

- **Small groups are not silently dropped.** They are shown with `(small)` and listed in the
  diagnosis, because a missing estimate is not evidence of fairness.
- **Uncertainty is part of the decision.** Every disparity has a stratified bootstrap interval, and
  the gate's `ci_mode` makes the evidence standard an explicit, reviewable choice.
- **Mitigations come with their legal profile.** Equalising a metric by treating groups differently
  at decision time is a different legal act from fixing the training data, and the report keeps them apart.
- **Verifiable artefacts.** `results.json` is strict JSON, and `manifest.json` records SHA-256 hashes
  of the decisions, policy, system description and outputs.

## Project layout

```
src/fairgov/
  metrics.py      group rates, disparities, bootstrap CIs, intersections
  diagnose.py     under-prediction vs base-rate vs threshold explanations
  mitigation.py   reweighing, group thresholds (+ legal flag)
  policy.py       YAML policy, CI-aware release gate
  governance.py   system card, EU/AU/NIST screening, control register
  report.py       Markdown evidence pack, JSON results, hashed manifest
  pipeline.py     audit_decisions(), run_demo()
  data.py         synthetic lending data with a documented bias mechanism
  frameworks/controls.yaml
examples/lending/ system.yaml, policy.yaml, generated report/
```

## Limitations

- Group fairness metrics need trustworthy outcome labels. Here the evaluation uses the synthetic
  ground truth; in practice, audit the labels themselves (the diagnosis module points at where to look).
- Binary decisions only for now; ranking and regression metrics are not covered yet.
- The regulatory screening covers the EU, Australia and NIST; it does not cover sector-specific
  rules (for example APRA prudential standards, US fair-lending examination procedures).

## Development

```bash
pip install -e ".[dev]"
ruff check src tests && pytest -q          # 20 tests, including fairlearn cross-checks
python docs/assets/make_banner.py          # regenerate the banner (needs cairosvg)
```

Apache-2.0.
