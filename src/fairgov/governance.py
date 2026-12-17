"""System description, regulatory classification and the control/evidence register.

``classify`` is a **screening aid**, not legal advice. It applies documented rules to what the
system owner declares in ``system.yaml`` and explains each conclusion with its source, so a
lawyer or governance reviewer can check the reasoning rather than trust a black box. Anything
the rules cannot settle is returned as ``needs_review``.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

# EU AI Act Annex III areas (Regulation (EU) 2024/1689). Keys are used in system.yaml.
ANNEX_III = {
    "biometrics": "1. Biometrics (remote biometric identification, categorisation, emotion recognition)",
    "critical_infrastructure": "2. Critical infrastructure (safety components)",
    "education": "3. Education and vocational training",
    "employment": "4. Employment, workers' management and access to self-employment",
    "essential_services": "5. Access to essential private and public services and benefits",
    "creditworthiness": "5(b). Creditworthiness assessment / credit scoring of natural persons",
    "insurance_pricing": "5(c). Risk assessment and pricing in life and health insurance",
    "emergency_triage": "5(d). Evaluation and classification of emergency calls; emergency triage",
    "law_enforcement": "6. Law enforcement",
    "migration": "7. Migration, asylum and border control management",
    "justice_democracy": "8. Administration of justice and democratic processes",
}
FRIA_DOMAINS = {"creditworthiness", "insurance_pricing"}

# Article 5 prohibited practices, as yes/no screening questions
PROHIBITED = {
    "manipulative_techniques": "Art. 5(1)(a) subliminal, manipulative or deceptive techniques causing significant harm",
    "exploits_vulnerabilities": "Art. 5(1)(b) exploiting vulnerabilities (age, disability, social/economic situation)",
    "social_scoring": "Art. 5(1)(c) social scoring leading to detrimental or unfavourable treatment",
    "crime_prediction_profiling": "Art. 5(1)(d) predicting criminal offences based solely on profiling or traits",
    "untargeted_face_scraping": "Art. 5(1)(e) untargeted scraping of facial images to build recognition databases",
    "emotion_recognition_work_education": "Art. 5(1)(f) emotion recognition in the workplace or education",
    "biometric_categorisation_sensitive": "Art. 5(1)(g) biometric categorisation inferring sensitive characteristics",
    "realtime_rbi_law_enforcement": "Art. 5(1)(h) real-time remote biometric identification for law enforcement",
}


class SystemCard(BaseModel):
    name: str
    version: str = "0.1"
    owner: str | None = None
    purpose: str
    domain: str = "other"
    deployment_jurisdictions: list[Literal["EU", "AU", "US", "UK", "other"]] = Field(default_factory=list)
    role: Literal["provider", "deployer", "provider_and_deployer"] = "provider_and_deployer"
    decision_type: Literal["solely_automated", "human_in_the_loop", "advisory"] = "human_in_the_loop"
    affects_natural_persons: bool = True
    profiling: bool = False
    uses_personal_information: bool = True
    significant_effect: bool = True
    protected_attributes_at_decision: bool = False
    public_sector: bool = False
    prohibited_screening: dict[str, bool] = Field(default_factory=dict)
    out_of_scope_uses: list[str] = Field(default_factory=list)
    data_sources: list[str] = Field(default_factory=list)
    model: dict[str, Any] = Field(default_factory=dict)
    # owner-supplied evidence (control "field"s); None means outstanding
    impact_assessment: str | None = None
    transparency_notice: str | None = None
    monitoring_plan: str | None = None
    human_oversight: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> SystemCard:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


class Determination(BaseModel):
    regime: str
    conclusion: str
    status: Literal["applies", "does_not_apply", "needs_review", "prohibited"]
    reasons: list[str]
    obligations: list[str] = Field(default_factory=list)


def classify(card: SystemCard) -> list[Determination]:
    out: list[Determination] = []
    juris = set(card.deployment_jurisdictions)

    if "EU" in juris:
        hits = [PROHIBITED[k] for k, v in card.prohibited_screening.items() if v and k in PROHIBITED]
        unanswered = [k for k in PROHIBITED if k not in card.prohibited_screening]
        if hits:
            out.append(
                Determination(
                    regime="EU AI Act - prohibited practices (Art. 5)",
                    conclusion="Declared use matches a prohibited practice",
                    status="prohibited",
                    reasons=hits,
                )
            )
        elif unanswered:
            out.append(
                Determination(
                    regime="EU AI Act - prohibited practices (Art. 5)",
                    conclusion="Screening incomplete",
                    status="needs_review",
                    reasons=[f"Unanswered: {', '.join(unanswered)}"],
                )
            )
        else:
            out.append(
                Determination(
                    regime="EU AI Act - prohibited practices (Art. 5)",
                    conclusion="No prohibited practice declared",
                    status="does_not_apply",
                    reasons=["All Art. 5 screening questions answered 'no'."],
                )
            )

        if card.domain in ANNEX_III:
            reasons = [f"Intended purpose falls in Annex III {ANNEX_III[card.domain]}."]
            if card.profiling:
                reasons.append(
                    "The system profiles natural persons, so the Art. 6(3) derogation (no significant risk) "
                    "is not available: an Annex III system that performs profiling is always high-risk."
                )
                status = "applies"
            else:
                reasons.append(
                    "Check the Art. 6(3) derogation (narrow procedural task, improving a completed human "
                    "activity, detecting patterns without replacing human assessment, or preparatory task); "
                    "if relied on, it must be documented before placing on the market."
                )
                status = "needs_review"
            obligations = [
                "Provider: Art. 9 risk management; Art. 10 data governance incl. bias examination; Art. 11 "
                "technical documentation; Art. 12 logging; Art. 13 instructions for use; Art. 14 human "
                "oversight; Art. 15 accuracy, robustness, cybersecurity; Art. 17 QMS; conformity assessment, "
                "CE marking and EU database registration.",
                "Deployer: Art. 26 use per instructions, human oversight, monitoring, log retention, informing "
                "affected persons; Art. 86 explanation on request.",
                "Application date: 2 December 2027 for Annex III systems (Digital Omnibus on AI).",
            ]
            if card.domain in FRIA_DOMAINS or card.public_sector:
                obligations.append("Deployer: Art. 27 fundamental rights impact assessment before first use.")
            out.append(
                Determination(
                    regime="EU AI Act - high-risk (Art. 6, Annex III)",
                    conclusion="High-risk AI system" if status == "applies" else "Potentially high-risk",
                    status=status,
                    reasons=reasons,
                    obligations=obligations,
                )
            )
        else:
            out.append(
                Determination(
                    regime="EU AI Act - high-risk (Art. 6, Annex III)",
                    conclusion="Not in a declared Annex III area",
                    status="does_not_apply" if card.domain == "other" else "needs_review",
                    reasons=[
                        f"Declared domain '{card.domain}' is not an Annex III area. Confirm against Annex I "
                        "(product safety legislation) and the Commission's Art. 6 classification guidelines."
                    ],
                )
            )
        if card.affects_natural_persons:
            out.append(
                Determination(
                    regime="EU AI Act - transparency (Art. 50)",
                    conclusion="Check interaction and synthetic-content duties",
                    status="needs_review",
                    reasons=[
                        "Art. 50 applies to systems that interact directly with people, generate synthetic "
                        "content, or perform emotion recognition / biometric categorisation. A scoring model "
                        "used internally is usually outside Art. 50, but deployer duties under Art. 26(11) still apply."
                    ],
                )
            )

    if "AU" in juris:
        out.append(
            Determination(
                regime="Australia - Guidance for AI Adoption (NAIC, Oct 2025)",
                conclusion="Voluntary national guidance: six essential practices",
                status="applies",
                reasons=[
                    "Economy-wide voluntary guidance that replaced the Voluntary AI Safety Standard; use the "
                    "implementation version for higher-risk uses such as consequential decisions about people."
                ],
                obligations=[
                    "1 Decide who is accountable; 2 Understand impacts and plan accordingly; 3 Measure and manage "
                    "risks; 4 Share essential information; 5 Test and monitor; 6 Maintain human control."
                ],
            )
        )
        adm = card.uses_personal_information and card.significant_effect and card.decision_type != "advisory"
        out.append(
            Determination(
                regime="Australia - Privacy Act 1988 automated decision-making transparency",
                conclusion="Privacy policy disclosure required" if adm else "Check whether ADM disclosure applies",
                status="applies" if adm else "needs_review",
                reasons=[
                    "From 10 December 2026, APP entities must describe in their privacy policy the kinds of "
                    "personal information used in, and the kinds of decisions made by, computer programs that "
                    "make or substantially assist decisions that could significantly affect individuals' rights "
                    "or interests."
                ]
                + (
                    ["Declared: personal information, significant effect, automated or assisted decision."]
                    if adm
                    else []
                ),
            )
        )
        out.append(
            Determination(
                regime="Australia - anti-discrimination law",
                conclusion="Applies to outcomes, whether or not AI is used",
                status="applies" if card.affects_natural_persons else "does_not_apply",
                reasons=[
                    "Federal Acts (Sex Discrimination Act 1984, Racial Discrimination Act 1975, Disability "
                    "Discrimination Act 1992, Age Discrimination Act 2004) and state and territory laws prohibit "
                    "direct and indirect discrimination in areas including goods, services and credit.",
                    "Indirect discrimination (a neutral rule that disadvantages a group and is not reasonable) is "
                    "the main risk for a model that excludes protected attributes but uses proxies.",
                ]
                + (
                    ["System declares use of protected attributes at decision time: direct discrimination risk."]
                    if card.protected_attributes_at_decision
                    else []
                ),
            )
        )

    out.append(
        Determination(
            regime="NIST AI RMF 1.0 (voluntary)",
            conclusion="Map evidence to GOVERN / MAP / MEASURE / MANAGE",
            status="applies",
            reasons=["Voluntary, jurisdiction-neutral framework; used here as a cross-walk for the control register."],
        )
    )
    return out


class ControlStatus(BaseModel):
    id: str
    title: str
    description: str
    refs: dict[str, str]
    evidence: Literal["auto", "owner"]
    status: Literal["evidenced", "outstanding"]
    detail: str = ""


def load_controls() -> dict[str, Any]:
    text = resources.files("fairgov").joinpath("frameworks/controls.yaml").read_text()
    return yaml.safe_load(text)


def control_register(card: SystemCard, artefacts: set[str]) -> list[ControlStatus]:
    cat = load_controls()
    out = []
    for c in cat["controls"]:
        if c["evidence"] == "auto":
            ok = c.get("artefact") in artefacts
            detail = f"Generated: {c['artefact']}" if ok else f"Not generated: {c.get('artefact')}"
        else:
            val = getattr(card, c["field"], None)
            ok = bool(val)
            detail = str(val) if ok else f"Owner to provide `{c['field']}` in system.yaml"
        out.append(
            ControlStatus(
                id=c["id"],
                title=c["title"],
                description=" ".join(c["description"].split()),
                refs=c["refs"],
                evidence=c["evidence"],
                status="evidenced" if ok else "outstanding",
                detail=detail,
            )
        )
    return out
