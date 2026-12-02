"""Deterministic risk scoring, asymmetry analysis, and TextRank extractive summarization."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clauselens.schemas import (
    AsymmetryDirection,
    ClauseClassification,
    ClauseNLPFeatures,
    ClauseRisk,
    RiskLevel,
    RiskTrigger,
)


@dataclass(frozen=True)
class RiskPatternRule:
    rule_id: str
    label: str
    severity: RiskLevel
    weight: int
    pattern: re.Pattern[str]
    rationale: str


RISK_RULES: tuple[RiskPatternRule, ...] = (
    RiskPatternRule(
        rule_id="UNILATERAL_CHANGE",
        label="Unilateral Amendment Without Consent",
        severity="HIGH",
        weight=26,
        pattern=re.compile(
            r"\b(?:modify|amend|update|change|revise)\s+(?:these\s+terms|this\s+agreement|the\s+scope(?:\s+of\s+work)?|deliverables|payment\s+schedules?|fees|pricing|policy)"
            r".{0,55}\b(?:at\s+any\s+time|sole\s+discretion|without\s+(?:prior\s+)?notice)\b",
            re.I | re.S,
        ),
        rationale="Allows one party to alter contract terms, scope, or pricing unilaterally without bilateral consent.",
    ),
    RiskPatternRule(
        rule_id="IMPLIED_ACCEPTANCE",
        label="Continued-Use Deemed Acceptance",
        severity="MEDIUM",
        weight=16,
        pattern=re.compile(r"\bcontinued\s+use\s+(?:of\s+the\s+\w+\s+)?constitutes\s+(?:binding\s+)?acceptance\b", re.I),
        rationale="Treats passive continued usage as legal acceptance of future term revisions.",
    ),
    RiskPatternRule(
        rule_id="PERPETUAL_IRREVOCABLE_LICENSE",
        label="Perpetual / Irrevocable Broad License",
        severity="HIGH",
        weight=28,
        pattern=re.compile(
            r"\b(?:perpetual|irrevocable)\b.{0,50}\b(?:worldwide|royalty[\-\s]free|sublicensable|license|assign)\b",
            re.I | re.S,
        ),
        rationale="Grants permanent, non-revocable rights over user content, feedback, or data.",
    ),
    RiskPatternRule(
        rule_id="AUTO_RENEWAL_LOCKIN",
        label="Auto-Renewal with Strict Notice Window",
        severity="MEDIUM",
        weight=18,
        pattern=re.compile(r"\bautomatically\s+renew\b|\bauto[\-\s]?renew(?:s|al)?\b", re.I),
        rationale="Creates recurring financial commitment unless a formal cancellation notice is sent before deadline.",
    ),
    RiskPatternRule(
        rule_id="LONG_NOTICE_WINDOW",
        label="Extended Advance Notice Window (>= 60 days)",
        severity="MEDIUM",
        weight=14,
        pattern=re.compile(r"\b(?:60|90|120)\s+(?:calendar\s+|business\s+)?days(?:'|’)?\s+(?:prior\s+)?(?:written\s+)?notice\b", re.I),
        rationale="Requires unusually early notice (60+ days) to opt out or prevent renewal.",
    ),
    RiskPatternRule(
        rule_id="UNCAPPED_INDEMNITY",
        label="Broad One-Sided Indemnification",
        severity="HIGH",
        weight=25,
        pattern=re.compile(
            r"\b(?:customer|user|you|client|licensee|contractor|supplier)\s+(?:shall|agrees?\s+to)\s+indemnify,?\s*(?:defend,?\s*)?(?:and\s+)?hold\s+harmless\b",
            re.I,
        ),
        rationale="Places broad defense and damages liability on one party without balanced mutual terms.",
    ),
    RiskPatternRule(
        rule_id="ALL_CLAIMS_NO_CAP",
        label="Unlimited Liability / 'Any and All Claims' Language",
        severity="HIGH",
        weight=20,
        pattern=re.compile(r"\b(?:any\s+and\s+all\s+claims|without\s+(?:any\s+)?(?:monetary\s+)?cap|unlimited\s+liability)\b", re.I),
        rationale="Exposes a party to unbounded financial liability without a monetary ceiling.",
    ),
    RiskPatternRule(
        rule_id="SOLE_DISCRETION",
        label="Unchecked Sole Discretion",
        severity="MEDIUM",
        weight=16,
        pattern=re.compile(r"\bin\s+(?:its|our|provider's|company's|vendor's)\s+sole\s+(?:and\s+absolute\s+)?discretion\b", re.I),
        rationale="Grants subjective unilateral decision-making power without objective reasonableness standards.",
    ),
    RiskPatternRule(
        rule_id="TERMINATE_WITHOUT_CAUSE",
        label="Immediate Suspension / Termination Without Notice",
        severity="HIGH",
        weight=22,
        pattern=re.compile(
            r"\b(?:suspend|terminate|deactivate)\b.{0,40}\b(?:immediately|at\s+any\s+time)\b.{0,30}\b(?:without\s+(?:prior\s+)?notice|without\s+liability|without\s+cause)\b",
            re.I | re.S,
        ),
        rationale="Allows abrupt service cutoff without notice, cure opportunity, or liability.",
    ),
    RiskPatternRule(
        rule_id="CLASS_ACTION_ARBITRATION",
        label="Mandatory Arbitration & Class Action Waiver",
        severity="HIGH",
        weight=24,
        pattern=re.compile(
            r"\b(?:binding\s+arbitration|waive\s+(?:any\s+)?right\s+to\s+a\s+jury\s+trial|class\s+action|representative\s+action)\b",
            re.I,
        ),
        rationale="Restricts court access, jury trials, and collective legal remedies.",
    ),
    RiskPatternRule(
        rule_id="BROAD_DATA_SHARING",
        label="Third-Party Data Sharing / Profiling / AI Training",
        severity="HIGH",
        weight=24,
        pattern=re.compile(
            r"\b(?:share\s+(?:your\s+)?(?:personal\s+)?(?:data|information)\s+with\s+third[\-\s]party|advertising\s+networks|behavioral\s+profiling|train\s+(?:machine\s+learning|artificial\s+intelligence|ai)\s+models)\b",
            re.I,
        ),
        rationale="Permits external data sharing, profiling, or model training on user/customer data.",
    ),
    RiskPatternRule(
        rule_id="INDEFINITE_RETENTION",
        label="Indefinite Data Retention",
        severity="MEDIUM",
        weight=15,
        pattern=re.compile(r"\bretain\b.{0,35}\b(?:indefinitely|as\s+long\s+as\s+necessary|in\s+perpetuity)\b", re.I | re.S),
        rationale="Lacks a bounded post-termination data deletion timeline.",
    ),
    RiskPatternRule(
        rule_id="NON_REFUNDABLE",
        label="Strictly Non-Refundable / Non-Cancelable Fees",
        severity="MEDIUM",
        weight=15,
        pattern=re.compile(r"\bnon[\-\s]?cancelable\b.{0,20}\bnon[\-\s]?refundable\b|\bstrictly\s+non[\-\s]?refundable\b|\bfees\s+are\s+non[\-\s]?refundable\b", re.I),
        rationale="Prevents fee recovery even if service quality drops or early exit is requested.",
    ),
    RiskPatternRule(
        rule_id="AS_IS_DISCLAIMER",
        label="Blanket 'AS IS' Warranty Disclaimer",
        severity="MEDIUM",
        weight=14,
        pattern=re.compile(r"\bprovided\s+(?:on\s+an\s+)?[\"“']?as\s+is[\"”']?\b|\bwithout\s+warranties\s+of\s+any\s+kind\b", re.I),
        rationale="Eliminates baseline commitments around uptime, fitness, or non-infringement.",
    ),
    RiskPatternRule(
        rule_id="VENDOR_CAP_EXCLUSION",
        label="Total Provider Liability Exclusion / Ultra-Low Cap",
        severity="HIGH",
        weight=20,
        pattern=re.compile(
            r"\b(?:in\s+no\s+event|under\s+no\s+circumstances)\s+shall\s+(?:provider|vendor|company)\s+be\s+liable\b"
            r"|\bnot\s+exceed\s+(?:one\s+hundred\s+dollars|\$100)\b",
            re.I,
        ),
        rationale="Aggressively shields the provider from meaningful financial accountability.",
    ),
)

MITIGATING_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(?:either\s+party|each\s+party|mutually|reciprocal)\b", re.I), 8),
    (re.compile(r"\bprior\s+written\s+consent\b|\bmutual\s+written\s+agreement\b", re.I), 7),
    (re.compile(r"\bpro[\-\s]?rata\s+refund\b|\brefund\s+(?:any\s+)?prepaid\s+unused\b", re.I), 9),
    (re.compile(r"\b(?:30|thirty)\s+days(?:'|’)?\s+(?:to\s+cure|cure\s+period|written\s+notice)\b", re.I), 6),
    (re.compile(r"\bexplicit\s+(?:prior\s+)?opt[\-\s]?in\s+consent\b|\bshall\s+not\s+be\s+used\s+to\s+train\b", re.I), 10),
    (re.compile(r"\bencrypted\s+at\s+rest\b|\bsoc\s*2\b|\bwithin\s+(?:30|thirty)\s+days\b.{0,20}\bdelete\b", re.I), 8),
)

VENDOR_TERMS_RE = re.compile(r"\b(?:provider|vendor|company|supplier|licensor|processor|we)\b", re.I)
CUSTOMER_TERMS_RE = re.compile(r"\b(?:customer|user|client|licensee|buyer|you)\b", re.I)
MUTUAL_TERMS_RE = re.compile(r"\b(?:either\s+party|each\s+party|both\s+parties|neither\s+party|disclosing\s+party|receiving\s+party)\b", re.I)


def textrank_extractive_summary(
    sentences: list[str],
    triggers: list[RiskTrigger],
    max_sentences: int = 1,
) -> str:
    """Rank sentences using TF-IDF similarity TextRank + deterministic risk-trigger density."""
    clean_sents = [s.strip() for s in sentences if s.strip()]
    if not clean_sents:
        return ""
    if len(clean_sents) <= max_sentences:
        return " ".join(clean_sents)

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf = vectorizer.fit_transform(clean_sents)
        sim_matrix = cosine_similarity(tfidf)
    except ValueError:
        return clean_sents[0]

    np.fill_diagonal(sim_matrix, 0.0)
    row_sums = sim_matrix.sum(axis=1, keepdims=True)
    transition = np.divide(sim_matrix, row_sums, out=np.zeros_like(sim_matrix), where=row_sums > 0)

    n = len(clean_sents)
    scores = np.ones(n, dtype=float) / n
    damping = 0.85
    for _ in range(25):
        scores = (1.0 - damping) / n + damping * (transition.T @ scores)

    # Boost sentences that directly contain matched risk trigger phrases
    trigger_phrases = [t.matched_phrase.lower() for t in triggers if t.matched_phrase]
    for idx, sent in enumerate(clean_sents):
        sent_low = sent.lower()
        hits = sum(1 for phrase in trigger_phrases if phrase in sent_low)
        if hits:
            scores[idx] *= 1.0 + 0.35 * hits

    top_indices = sorted(np.argsort(scores)[::-1][:max_sentences])
    return " ".join(clean_sents[i] for i in top_indices)


def _infer_asymmetry(
    text: str,
    nlp_features: ClauseNLPFeatures,
    triggers: list[RiskTrigger],
) -> AsymmetryDirection:
    if MUTUAL_TERMS_RE.search(text) and not any(t.rule_id in {"UNCAPPED_INDEMNITY", "SOLE_DISCRETION", "VENDOR_CAP_EXCLUSION"} for t in triggers):
        return "Mutual / Balanced"

    vendor_burden = 0
    customer_burden = 0

    for sig in nlp_features.deontic_signals:
        subj = (sig.subject or "").lower()
        if sig.modality in {"OBLIGATION", "PROHIBITION"}:
            if CUSTOMER_TERMS_RE.search(subj):
                customer_burden += 2
            elif VENDOR_TERMS_RE.search(subj):
                vendor_burden += 2
        elif sig.modality == "PERMISSION":
            if VENDOR_TERMS_RE.search(subj):
                customer_burden += 1  # vendor discretion shifts risk to customer
            elif CUSTOMER_TERMS_RE.search(subj):
                vendor_burden += 1

    if any(t.rule_id in {"UNILATERAL_CHANGE", "SOLE_DISCRETION", "VENDOR_CAP_EXCLUSION", "UNCAPPED_INDEMNITY", "PERPETUAL_IRREVOCABLE_LICENSE", "TERMINATE_WITHOUT_CAUSE"} for t in triggers):
        customer_burden += 3

    if customer_burden >= vendor_burden + 2:
        return "Vendor-Favorable"
    if vendor_burden >= customer_burden + 2:
        return "Customer-Favorable"
    if MUTUAL_TERMS_RE.search(text):
        return "Mutual / Balanced"
    return "Neutral"


def score_clause_risk(
    clause_text: str,
    sentences: list[str],
    nlp_features: ClauseNLPFeatures,
    classification: ClauseClassification,
) -> ClauseRisk:
    """Compute an explainable 0-100 risk score from NLP triggers, modality, and playbook gap."""
    triggers: list[RiskTrigger] = []
    raw_score = 12  # low baseline

    for rule in RISK_RULES:
        match = rule.pattern.search(clause_text)
        if match:
            snippet = " ".join(match.group(0).split())[:90]
            triggers.append(
                RiskTrigger(
                    rule_id=rule.rule_id,
                    label=rule.label,
                    severity=rule.severity,
                    weight=rule.weight,
                    matched_phrase=snippet,
                    rationale=rule.rationale,
                )
            )
            raw_score += rule.weight

    # Category-specific structural gap checks using classic NLP extractions
    cat = classification.category
    if cat == "Termination & Renewal" and "automatically renew" in clause_text.lower() and not nlp_features.deadlines:
        triggers.append(
            RiskTrigger(
                rule_id="MISSING_RENEWAL_DEADLINE",
                label="Auto-Renewal Missing Clear Opt-Out Window",
                severity="MEDIUM",
                weight=12,
                matched_phrase="automatically renew",
                rationale="Auto-renewal clause lacks an explicit deadline or notice period.",
            )
        )
        raw_score += 12

    if cat == "Limitation of Liability" and "liable" in clause_text.lower() and not nlp_features.monetary_terms and "mutual" not in clause_text.lower():
        if "in no event" in clause_text.lower() or "under no circumstances" in clause_text.lower():
            raw_score += 8

    # High modality + high legalese complexity slightly increases review priority
    if nlp_features.primary_modality in {"PROHIBITION", "OBLIGATION"}:
        raw_score += 4
    if nlp_features.legalese_density > 0.06:
        raw_score += 5
    if classification.playbook_match_score < 0.14 and triggers:
        raw_score += 6

    # Apply mitigating protections
    for pat, deduction in MITIGATING_PATTERNS:
        if pat.search(clause_text):
            raw_score -= deduction

    bounded_score = max(5, min(100, raw_score))
    if bounded_score >= 75:
        level: RiskLevel = "CRITICAL"
    elif bounded_score >= 52:
        level = "HIGH"
    elif bounded_score >= 28:
        level = "MEDIUM"
    else:
        level = "LOW"

    asymmetry = _infer_asymmetry(clause_text, nlp_features, triggers)
    extractive = textrank_extractive_summary(sentences, triggers, max_sentences=1)

    return ClauseRisk(
        score=bounded_score,
        level=level,
        asymmetry=asymmetry,
        triggers=triggers,
        extractive_summary=extractive,
    )
