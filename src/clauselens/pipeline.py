"""Main ClauseLens orchestration pipeline combining ~90% classic NLP + ~10% bounded GenAI."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from clauselens.config import GenAIMode, Settings
from clauselens.genai_brief import generate_bounded_briefs
from clauselens.nlp.classifier import get_clause_classifier
from clauselens.nlp.corpus_analytics import (
    cluster_clause_topics,
    compare_document_reports,
    detect_missing_protections,
    extract_document_keyphrases,
)
from clauselens.nlp.loader import load_text_from_bytes, load_text_from_path
from clauselens.nlp.ner_patterns import extract_clause_nlp_features
from clauselens.nlp.risk_scorer import score_clause_risk
from clauselens.nlp.segmentation import segment_clauses
from clauselens.schemas import (
    AnalyzedClause,
    DocumentAnalysisReport,
    DocumentComparisonReport,
    DocumentMetrics,
    RiskLevel,
)


def _overall_risk_level(score: int) -> RiskLevel:
    if score >= 70:
        return "CRITICAL"
    if score >= 48:
        return "HIGH"
    if score >= 26:
        return "MEDIUM"
    return "LOW"


class ClauseLensPipeline:
    """End-to-end NLP-first contract and policy analysis pipeline."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.classifier = get_clause_classifier()

    @classmethod
    def with_mode(
        cls,
        genai_mode: GenAIMode = "auto",
        max_genai_clauses: int | None = None,
    ) -> "ClauseLensPipeline":
        settings = Settings.from_env(
            genai_mode_override=genai_mode,
            max_genai_clauses_override=max_genai_clauses,
        )
        return cls(settings=settings)

    def analyze_text(self, raw_text: str, document_name: str = "Untitled Document") -> DocumentAnalysisReport:
        """Analyze raw contract or policy text using the NLP pipeline + tiny GenAI briefing."""
        spans = segment_clauses(raw_text, model_name=self.settings.spacy_model)
        analyzed_clauses: list[AnalyzedClause] = []

        for span in spans:
            nlp_features = extract_clause_nlp_features(span.text, model_name=self.settings.spacy_model)
            classification = self.classifier.classify(span.text)
            risk = score_clause_risk(span.text, span.sentences, nlp_features, classification)
            analyzed_clauses.append(
                AnalyzedClause(
                    span=span,
                    nlp_features=nlp_features,
                    classification=classification,
                    risk=risk,
                )
            )

        total_words = sum(c.span.word_count for c in analyzed_clauses)
        total_sentences = sum(len(c.span.sentences) for c in analyzed_clauses)

        if analyzed_clauses:
            # Weight overall risk slightly toward the riskiest clauses so severe hidden traps surface
            scores = sorted((c.risk.score for c in analyzed_clauses), reverse=True)
            top_slice = scores[: max(1, min(4, len(scores)))]
            weighted_avg = 0.55 * (sum(top_slice) / len(top_slice)) + 0.45 * (sum(scores) / len(scores))
            overall_score = int(round(weighted_avg))
            avg_grade = round(
                sum(c.nlp_features.readability_grade for c in analyzed_clauses) / len(analyzed_clauses),
                1,
            )
            passive_pct = round(
                (sum(c.nlp_features.passive_ratio for c in analyzed_clauses) / len(analyzed_clauses)) * 100.0,
                1,
            )
        else:
            overall_score = 0
            avg_grade = 0.0
            passive_pct = 0.0

        overall_level = _overall_risk_level(overall_score)
        risk_dist = dict(Counter(c.risk.level for c in analyzed_clauses))
        modality_dist = dict(Counter(c.nlp_features.primary_modality for c in analyzed_clauses))
        cat_dist = dict(Counter(c.classification.category for c in analyzed_clauses))

        topics = cluster_clause_topics(analyzed_clauses)
        missing = detect_missing_protections(analyzed_clauses)
        keyphrases = extract_document_keyphrases(analyzed_clauses)

        # Tiny bounded GenAI briefing step
        brief_map, genai_usage = generate_bounded_briefs(
            doc_name=document_name,
            doc_word_count=total_words,
            overall_score=overall_score,
            overall_level=overall_level,
            clauses=analyzed_clauses,
            missing=missing,
            settings=self.settings,
        )
        for clause in analyzed_clauses:
            if clause.span.clause_id in brief_map:
                clause.genai_brief = brief_map[clause.span.clause_id]

        metrics = DocumentMetrics(
            total_clauses=len(analyzed_clauses),
            total_words=total_words,
            total_sentences=total_sentences,
            overall_risk_score=overall_score,
            overall_risk_level=overall_level,
            risk_distribution=risk_dist,
            modality_distribution=modality_dist,
            category_distribution=cat_dist,
            avg_readability_grade=avg_grade,
            passive_voice_pct=passive_pct,
            classifier_cv_accuracy=self.classifier.cv_accuracy,
            classifier_cv_macro_f1=self.classifier.cv_macro_f1,
        )

        return DocumentAnalysisReport(
            document_name=document_name,
            metrics=metrics,
            clauses=analyzed_clauses,
            topics=topics,
            missing_protections=missing,
            top_keyphrases=keyphrases,
            genai_usage=genai_usage,
        )

    def analyze_file(self, path: str | Path) -> DocumentAnalysisReport:
        """Load and analyze a .txt, .md, .docx, or .pdf document."""
        file_path = Path(path)
        text = load_text_from_path(file_path)
        return self.analyze_text(text, document_name=file_path.name)

    def analyze_bytes(self, filename: str, payload: bytes) -> DocumentAnalysisReport:
        """Load and analyze uploaded file bytes."""
        text = load_text_from_bytes(filename, payload)
        return self.analyze_text(text, document_name=filename)

    def compare_texts(
        self,
        text_a: str,
        name_a: str,
        text_b: str,
        name_b: str,
    ) -> DocumentComparisonReport:
        """Analyze and compare two documents clause-by-clause via TF-IDF similarity."""
        report_a = self.analyze_text(text_a, document_name=name_a)
        report_b = self.analyze_text(text_b, document_name=name_b)
        return compare_document_reports(report_a, report_b)
