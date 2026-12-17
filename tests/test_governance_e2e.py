import json
from pathlib import Path

import pandas as pd
import pytest

from fairgov.cli import main
from fairgov.governance import SystemCard, classify, control_register
from fairgov.pipeline import run_demo

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "lending"


def _status(dets, prefix):
    return next(d for d in dets if d.regime.startswith(prefix)).status


def test_credit_scoring_with_profiling_is_high_risk():
    card = SystemCard.load(EXAMPLE / "system.yaml")
    dets = classify(card)
    assert _status(dets, "EU AI Act - high-risk") == "applies"
    hr = next(d for d in dets if d.regime.startswith("EU AI Act - high-risk"))
    assert any("Art. 27" in o for o in hr.obligations)
    assert any("2 December 2027" in o for o in hr.obligations)
    assert _status(dets, "EU AI Act - prohibited") == "does_not_apply"
    assert _status(dets, "Australia - Privacy Act") == "applies"


def test_annex_iii_without_profiling_needs_review():
    card = SystemCard(
        name="x", purpose="exam scheduling", domain="education", deployment_jurisdictions=["EU"], profiling=False
    )
    assert _status(classify(card), "EU AI Act - high-risk") == "needs_review"


def test_prohibited_practice_detected():
    card = SystemCard(
        name="x", purpose="p", deployment_jurisdictions=["EU"], prohibited_screening={"social_scoring": True}
    )
    assert _status(classify(card), "EU AI Act - prohibited") == "prohibited"


def test_eu_rules_not_applied_outside_eu():
    card = SystemCard(name="x", purpose="p", domain="creditworthiness", deployment_jurisdictions=["AU"])
    assert not any(d.regime.startswith("EU AI Act") for d in classify(card))


def test_control_register_marks_owner_gaps():
    card = SystemCard.load(EXAMPLE / "system.yaml")
    reg = {c.id: c for c in control_register(card, {"fairness_audit", "policy_gate"})}
    assert reg["ACC-1"].status == "evidenced"
    assert reg["MON-1"].status == "outstanding"
    assert reg["FAIR-2"].status == "evidenced"
    assert reg["FAIR-3"].status == "outstanding"  # no mitigation comparison generated


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    pack, paths = run_demo(out, EXAMPLE, n=12_000, n_boot=30)
    return pack, paths


def test_demo_detects_planted_bias_and_mitigation_fixes_it(demo):
    pack, _ = demo
    v = {x.name: x for x in pack.variants}
    base = v["baseline"].audit.get("region")
    # the planted label bias shows up as under-prediction for remote applicants
    under = (base.table["mean_score"] - base.table["base_rate"])["remote"]
    assert under < -0.08
    assert v["baseline"].gate.blocked
    sel = v["drop proxy + reweigh"]
    assert sel.selected and not sel.gate.blocked
    eo = "equal_opportunity_difference"
    assert sel.audit.get("region").value(eo) < base.value(eo) / 2
    # thresholds hide the gap but not the miscalibration, and carry a legal flag
    assert v["group thresholds"].legal_flag
    assert v["group thresholds"].gate.blocked


def test_demo_writes_strict_json_and_manifest(demo):
    _, paths = demo

    def reject(c):
        raise ValueError(c)

    results = json.loads(paths["results"].read_text(), parse_constant=reject)
    assert results["gate"]["verdict"] in ("PASS", "PASS WITH WARNINGS")
    manifest = json.loads(paths["manifest"].read_text())
    assert set(manifest["outputs"]) == {"report.md", "results.json"}
    assert "decisions.csv" in manifest["inputs"]
    md = paths["report"].read_text()
    for heading in ("Regulatory screening", "Policy gate", "Control register", "Evidence manifest"):
        assert heading in md


def test_cli_audit_fail_on_block(demo, tmp_path):
    _, paths = demo
    df = pd.read_csv(paths["report"].parent / "decisions.csv")
    df["approve"] = ((df["region"] == "metro") | (df["score"] > 0.8)).astype(int)  # crude, region-biased rule
    data = tmp_path / "d.csv"
    df.to_csv(data, index=False)
    args = [
        "audit",
        "--data",
        str(data),
        "--label",
        "repaid",
        "--pred",
        "approve",
        "--score",
        "score",
        "--sensitive",
        "region",
        "sex",
        "--policy",
        str(EXAMPLE / "policy.yaml"),
        "--bootstrap",
        "0",
        "--out",
        str(tmp_path / "r"),
    ]
    assert main(args) == 0
    assert main([*args, "--fail-on-block"]) == 1
