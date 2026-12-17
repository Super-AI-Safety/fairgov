"""Command line: ``fairgov audit``, ``fairgov classify``, ``fairgov demo``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .governance import SystemCard, classify
from .policy import Policy
from .report import sha256_file, write_pack


def _intersections(values: list[str] | None) -> list[list[str]]:
    return [v.split(",") for v in values or []]


def cmd_audit(a: argparse.Namespace) -> int:
    from .pipeline import audit_decisions

    df = pd.read_csv(a.data)
    policy = Policy.load(a.policy) if a.policy else None
    card = SystemCard.load(a.system) if a.system else None
    inputs = {Path(a.data).name: sha256_file(Path(a.data))}
    for p in (a.policy, a.system):
        if p:
            inputs[Path(p).name] = sha256_file(Path(p))
    pack = audit_decisions(
        df,
        a.label,
        a.pred,
        a.sensitive,
        a.score,
        _intersections(a.intersect),
        policy,
        card,
        n_boot=a.bootstrap,
        inputs=inputs,
    )
    paths = write_pack(pack, a.out)
    print(f"report:   {paths['report']}")
    if pack.gate:
        print(f"verdict:  {pack.gate.verdict}")
        for r in pack.gate.results:
            if r.status != "pass":
                print(
                    f"  {r.status.upper():6s} {r.rule.id} {r.rule.attribute} {r.rule.metric}={r.value} "
                    f"(requires {r.rule.op} {r.rule.threshold})"
                )
        if a.fail_on_block and pack.gate.blocked:
            return 1
    return 0


def cmd_classify(a: argparse.Namespace) -> int:
    for d in classify(SystemCard.load(a.system)):
        print(f"[{d.status}] {d.regime}: {d.conclusion}")
        for r in d.reasons:
            print(f"    - {r}")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    from .pipeline import run_demo

    pack, paths = run_demo(a.out, a.example, n=a.n, n_boot=a.bootstrap)
    print(f"report: {paths['report']}")
    for v in pack.variants:
        print(
            f"  {'*' if v.selected else ' '} {v.name:22s} AUC {v.performance['auc']:.3f}  gate {v.gate.verdict}"
            + ("  [legal flag]" if v.legal_flag else "")
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fairgov", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("audit", help="audit a CSV of decisions and write an evidence pack")
    p.add_argument("--data", required=True, help="CSV with labels, predictions and sensitive attributes")
    p.add_argument("--label", required=True, help="column with the observed outcome (1 = favourable)")
    p.add_argument("--pred", required=True, help="column with the decision (1 = favourable)")
    p.add_argument("--score", help="column with the model score/probability (enables calibration checks)")
    p.add_argument("--sensitive", nargs="+", required=True, help="sensitive attribute columns")
    p.add_argument("--intersect", nargs="*", help="intersections, e.g. sex,region")
    p.add_argument("--policy", help="fairness policy YAML")
    p.add_argument("--system", help="system description YAML")
    p.add_argument("--bootstrap", type=int, default=300, help="bootstrap resamples for intervals (0 = off)")
    p.add_argument("--out", default="fairgov-report")
    p.add_argument("--fail-on-block", action="store_true", help="exit 1 if a blocking rule fails (CI gate)")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("classify", help="regulatory screening for a system description")
    p.add_argument("system")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("demo", help="run the synthetic lending case study end to end")
    p.add_argument("--example", default="examples/lending")
    p.add_argument("--out", default="examples/lending/report")
    p.add_argument("--n", type=int, default=20_000)
    p.add_argument("--bootstrap", type=int, default=300)
    p.set_defaults(func=cmd_demo)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
