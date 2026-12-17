"""End-to-end flows: audit an existing set of decisions, or run the full lending demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .diagnose import diagnose
from .governance import SystemCard, classify, control_register
from .metrics import audit as run_metrics
from .policy import Policy, evaluate
from .report import EvidencePack, Variant, sha256_file, sha256_frame, write_pack


def audit_decisions(
    df: pd.DataFrame,
    label: str,
    pred: str,
    sensitive: list[str],
    score: str | None = None,
    intersections: list[list[str]] | None = None,
    policy: Policy | None = None,
    card: SystemCard | None = None,
    n_boot: int = 300,
    seed: int = 0,
    variants: list[Variant] | None = None,
    data_note: str = "",
    inputs: dict[str, str] | None = None,
) -> EvidencePack:
    min_n = policy.min_group_size if policy else 30
    conf = policy.confidence if policy else 0.95
    a = run_metrics(df, label, pred, sensitive, score, intersections, min_n, n_boot, conf, seed)
    gate = evaluate(policy, a) if policy else None
    findings = [f for att in a.attributes for f in diagnose(att)]
    card = card or SystemCard(name="Unnamed AI system", purpose="Not declared")
    artefacts = {"fairness_audit", "classification", "model_card", "evidence_manifest"}
    if gate:
        artefacts.add("policy_gate")
    if variants:
        artefacts.add("mitigation_comparison")
    return EvidencePack(
        card=card,
        audit=a,
        gate=gate,
        findings=findings,
        classification=classify(card),
        controls=control_register(card, artefacts),
        variants=variants or [],
        data_note=data_note,
        inputs=inputs or {"evaluation_data": sha256_frame(df)},
    )


def run_demo(out_dir: str | Path, example_dir: str | Path, n: int = 20_000, n_boot: int = 300, seed: int = 7):
    """Train a lending model on biased historical labels, compare mitigations, write the pack."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    from .data import FEATURES, make_lending
    from .mitigation import LEGAL_FLAG_GROUP_THRESHOLDS, GroupThresholds, reweighing_weights

    example_dir = Path(example_dir)
    policy = Policy.load(example_dir / "policy.yaml")
    card = SystemCard.load(example_dir / "system.yaml")

    df = make_lending(n=n, seed=seed)
    tr, te = train_test_split(df, test_size=0.3, random_state=0, stratify=df["region"])
    tr, va = train_test_split(tr, test_size=0.25, random_state=0, stratify=tr["region"])
    no_proxy = [f for f in FEATURES if f != "postcode_score"]

    def fit(feats: list[str], w: np.ndarray | None = None):
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        return m.fit(tr[feats], tr["repaid_hist"], sample_weight=w)

    w_region = reweighing_weights(tr["region"], tr["repaid_hist"].to_numpy())
    specs = []
    m = fit(FEATURES)
    specs.append(
        (
            "baseline",
            "All financial features including postcode_score, trained on historical labels.",
            m.predict_proba(te[FEATURES])[:, 1],
            None,
            "",
        )
    )
    m = fit(no_proxy)
    specs.append(
        (
            "drop proxy",
            "Removes postcode_score, which predicts region but not repayment.",
            m.predict_proba(te[no_proxy])[:, 1],
            None,
            "",
        )
    )
    m = fit(FEATURES, w_region)
    specs.append(
        (
            "reweigh",
            "Kamiran-Calders reweighing on region × historical label; keeps postcode_score.",
            m.predict_proba(te[FEATURES])[:, 1],
            None,
            "",
        )
    )
    m = fit(no_proxy, w_region)
    specs.append(
        (
            "drop proxy + reweigh",
            "Removes the proxy and reweighs on region × historical label. Region is used only at training time.",
            m.predict_proba(te[no_proxy])[:, 1],
            None,
            "",
        )
    )
    mb = fit(FEATURES)
    gt = GroupThresholds().fit(mb.predict_proba(va[FEATURES])[:, 1], va["repaid_hist"].to_numpy(), va["region"])
    s_gt = mb.predict_proba(te[FEATURES])[:, 1]
    specs.append(
        (
            "group thresholds",
            "Baseline scores with a separate threshold per region, equalising the "
            "historical true-positive rate (benchmark).",
            s_gt,
            gt.predict(s_gt, te["region"]),
            LEGAL_FLAG_GROUP_THRESHOLDS,
        )
    )

    selected_name = card.model.get("selected_variant", "drop proxy + reweigh")
    sens = ["region", "sex", "age_band"]
    inter = [["sex", "region"]]
    variants: list[Variant] = []
    selected_frame = None
    for name, desc, s, p, flag in specs:
        t = te[["applicant_id", *sens, "repaid"]].copy()
        t["score"] = s
        t["approve"] = (s >= 0.5).astype(int) if p is None else p
        is_sel = name == selected_name
        a = run_metrics(
            t,
            "repaid",
            "approve",
            sens,
            "score",
            inter,
            policy.min_group_size,
            n_boot if is_sel else 0,
            policy.confidence,
            0,
        )
        perf = {"auc": float(roc_auc_score(t["repaid"], s)), "accuracy": a.overall["accuracy"]}
        variants.append(Variant(name, desc, a, evaluate(policy, a), perf, flag, is_sel))
        if is_sel:
            selected_frame = t
    if selected_frame is None:
        raise ValueError(f"selected_variant '{selected_name}' is not one of {[s[0] for s in specs]}")

    note = (
        "**Evaluation data.** Synthetic consumer-lending applicants (`fairgov.data.make_lending`, seed "
        f"{seed}): {len(te):,} held-out applicants scored against their *true* repayment outcome. The model "
        "was trained on historical labels in which some remote and regional repayers were recorded as "
        "defaults (planted label bias), so the audit can be checked against a known cause."
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_frame.to_csv(out_dir / "decisions.csv", index=False)
    inputs = {
        "decisions.csv": sha256_file(out_dir / "decisions.csv"),
        "policy.yaml": sha256_file(example_dir / "policy.yaml"),
        "system.yaml": sha256_file(example_dir / "system.yaml"),
    }
    pack = audit_decisions(
        selected_frame,
        "repaid",
        "approve",
        sens,
        "score",
        inter,
        policy,
        card,
        n_boot=n_boot,
        variants=variants,
        data_note=note,
        inputs=inputs,
    )
    paths = write_pack(pack, out_dir)
    return pack, paths
