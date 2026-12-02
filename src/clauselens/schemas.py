"""Pydantic data models for ClauseLens NLP analysis and minimal GenAI output."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
ModalityType = Literal["OBLIGATION", "PROHIBITION", "PERMISSION", "CONDITION", "DECLARATION"]
AsymmetryDirection = Literal["Vendor-Favorable", "Customer-Favorable", "Mutual / Balanced", "Neutral"]


class ClauseSpan(BaseModel):
    """A single segmented contract or policy clause with structural metadata."""

    clause_id: str
    index: int
    section_title: str
    text: str
    sentences: list[str]
    start_char: int
    end_char: int
    word_count: int


class ExtractedEntity(BaseModel):
    """Named entity or domain-specific pattern extracted from a clause."""

    text: str
    label: str
    source: Literal["spacy", "pattern"] = "spacy"


class DeonticSignal(BaseModel):
    """Syntactic modal/deontic signal derived from dependency parsing."""

    modality: ModalityType
    modal_verb: str
    subject: str | None = None
    negated: bool = False
    evidence_sentence: str


class ClauseNLPFeatures(BaseModel):
    """Rich lexical, syntactic, and NER features produced purely by classic NLP."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    deadlines: list[str] = Field(default_factory=list)
    monetary_terms: list[str] = Field(default_factory=list)
    defined_terms: list[str] = Field(default_factory=list)
    deontic_signals: list[DeonticSignal] = Field(default_factory=list)
    primary_modality: ModalityType = "DECLARATION"
    passive_ratio: float = 0.0
    avg_sentence_length: float = 0.0
    readability_grade: float = 0.0
    legalese_density: float = 0.0


class PredictionScore(BaseModel):
    """Class probability score from the supervised clause classifier."""

    category: str
    probability: float


class ClauseClassification(BaseModel):
    """Supervised TF-IDF + LogisticRegression classification and playbook alignment."""

    category: str
    confidence: float
    top_predictions: list[PredictionScore] = Field(default_factory=list)
    discriminative_terms: list[str] = Field(default_factory=list)
    playbook_match_score: float = 0.0
    nearest_playbook_title: str = ""


class RiskTrigger(BaseModel):
    """Deterministic NLP risk rule match with exact textual evidence."""

    rule_id: str
    label: str
    severity: RiskLevel
    weight: int
    matched_phrase: str
    rationale: str


class ClauseRisk(BaseModel):
    """Explainable deterministic risk assessment and TextRank extractive summary."""

    score: int = Field(ge=0, le=100)
    level: RiskLevel
    asymmetry: AsymmetryDirection = "Neutral"
    triggers: list[RiskTrigger] = Field(default_factory=list)
    extractive_summary: str = ""


class GenAIClauseBrief(BaseModel):
    """Tiny plain-English briefing synthesized strictly from pre-extracted NLP signals."""

    clause_id: str
    plain_english: str
    review_question: str
    backend_used: str
    grounded_triggers: list[str] = Field(default_factory=list)


class AnalyzedClause(BaseModel):
    """Complete per-clause analysis combining NLP features, ML classification, risk, and optional GenAI."""

    span: ClauseSpan
    nlp_features: ClauseNLPFeatures
    classification: ClauseClassification
    risk: ClauseRisk
    genai_brief: GenAIClauseBrief | None = None


class TopicCluster(BaseModel):
    """Latent policy/contract theme discovered via TF-IDF + NMF topic modeling."""

    cluster_id: int
    label: str
    top_terms: list[str]
    clause_ids: list[str]


class MissingProtection(BaseModel):
    """Expected baseline clause category absent from the analyzed document."""

    category: str
    importance: Literal["HIGH", "MEDIUM", "LOW"]
    reason: str


class GenAIUsageMetrics(BaseModel):
    """Auditable breakdown proving NLP handles ~90%+ and GenAI stays tiny and bounded."""

    mode_requested: str
    backend_used: str
    fallback_reason: str | None = None
    clauses_sent_to_genai: int = 0
    total_clauses: int = 0
    doc_word_count: int = 0
    genai_input_words: int = 0
    genai_output_words: int = 0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    nlp_workload_pct: float = 100.0
    genai_workload_pct: float = 0.0
    executive_tldr: str = ""


class DocumentMetrics(BaseModel):
    """Aggregate statistical and NLP metrics across the entire document."""

    total_clauses: int
    total_words: int
    total_sentences: int
    overall_risk_score: int
    overall_risk_level: RiskLevel
    risk_distribution: dict[str, int]
    modality_distribution: dict[str, int]
    category_distribution: dict[str, int]
    avg_readability_grade: float
    passive_voice_pct: float
    classifier_cv_accuracy: float
    classifier_cv_macro_f1: float


class DocumentAnalysisReport(BaseModel):
    """Top-level report returned by ClauseLensPipeline."""

    document_name: str
    analyzed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metrics: DocumentMetrics
    clauses: list[AnalyzedClause]
    topics: list[TopicCluster] = Field(default_factory=list)
    missing_protections: list[MissingProtection] = Field(default_factory=list)
    top_keyphrases: list[str] = Field(default_factory=list)
    genai_usage: GenAIUsageMetrics


class ClauseComparisonPair(BaseModel):
    """Alignment between a clause in Document A and its closest match in Document B."""

    clause_a_id: str
    clause_a_title: str
    clause_a_category: str
    clause_a_risk: int
    clause_b_id: str | None = None
    clause_b_title: str | None = None
    clause_b_risk: int | None = None
    similarity_score: float = 0.0
    risk_delta: int = 0
    status: Literal["MATCHED", "DIVERGENT", "ONLY_IN_A"] = "MATCHED"


class DocumentComparisonReport(BaseModel):
    """TF-IDF cosine alignment & risk delta comparison between two documents."""

    doc_a_name: str
    doc_b_name: str
    overall_similarity: float
    doc_a_risk_score: int
    doc_b_risk_score: int
    alignments: list[ClauseComparisonPair]
    only_in_b: list[str] = Field(default_factory=list)
