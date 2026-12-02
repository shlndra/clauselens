"""Corpus-level NLP analytics: NMF topic clustering, keyphrases, missing protections, and doc diff."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clauselens.schemas import (
    AnalyzedClause,
    ClauseComparisonPair,
    DocumentAnalysisReport,
    DocumentComparisonReport,
    MissingProtection,
    TopicCluster,
)

EXPECTED_PROTECTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "Confidentiality",
        "HIGH",
        "No dedicated confidentiality / non-disclosure protection was detected.",
    ),
    (
        "Limitation of Liability",
        "HIGH",
        "No liability cap or consequential-damages boundary clause was detected.",
    ),
    (
        "Termination & Renewal",
        "HIGH",
        "No termination rights, cure period, or renewal exit mechanism was detected.",
    ),
    (
        "Data Privacy & Security",
        "MEDIUM",
        "No data protection, breach notification, or security safeguards clause was detected.",
    ),
    (
        "Governing Law & Dispute",
        "MEDIUM",
        "No governing law, jurisdiction, or dispute resolution forum was detected.",
    ),
)


def extract_document_keyphrases(clauses: list[AnalyzedClause], top_n: int = 10) -> list[str]:
    """Extract corpus-level top n-gram keyphrases using TF-IDF across clauses."""
    texts = [c.span.text for c in clauses if c.span.text.strip()]
    if not texts:
        return []

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        max_features=300,
    )
    try:
        mat = vec.fit_transform(texts)
    except ValueError:
        return []

    scores = np.asarray(mat.sum(axis=0)).ravel()
    names = vec.get_feature_names_out()
    ranked = np.argsort(scores)[::-1]

    # Prefer informative 2-grams and strong 1-grams while avoiding pure substrings duplicates
    chosen: list[str] = []
    for idx in ranked:
        term = str(names[idx])
        if len(term) < 4 or term.isdigit():
            continue
        chosen.append(term)
        if len(chosen) >= top_n:
            break
    return chosen


def cluster_clause_topics(clauses: list[AnalyzedClause], max_topics: int = 4) -> list[TopicCluster]:
    """Discover latent themes across document clauses via TF-IDF + NMF."""
    if len(clauses) < 3:
        if not clauses:
            return []
        return [
            TopicCluster(
                cluster_id=1,
                label=clauses[0].classification.category,
                top_terms=clauses[0].classification.discriminative_terms[:4] or ["contract", "terms"],
                clause_ids=[c.span.clause_id for c in clauses],
            )
        ]

    n_topics = min(max_topics, max(2, len(clauses) // 3))
    texts = [c.span.text for c in clauses]
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=400,
        sublinear_tf=True,
    )
    try:
        tfidf = vec.fit_transform(texts)
        if tfidf.shape[1] < n_topics:
            return []
        nmf = NMF(n_components=n_topics, random_state=42, max_iter=1000, tol=1e-3, init="nndsvda")
        doc_topic = nmf.fit_transform(tfidf)
    except Exception:
        return []

    feature_names = vec.get_feature_names_out()
    assignments = np.argmax(doc_topic, axis=1)

    clusters: list[TopicCluster] = []
    for topic_idx in range(n_topics):
        member_indices = [i for i, a in enumerate(assignments) if int(a) == topic_idx]
        if not member_indices:
            continue
        comp = nmf.components_[topic_idx]
        top_term_indices = np.argsort(comp)[::-1][:5]
        top_terms = [str(feature_names[i]) for i in top_term_indices]

        # Name the topic cleanly from dominant supervised category inside the cluster
        cats = [clauses[i].classification.category for i in member_indices]
        dominant_cat = max(set(cats), key=cats.count)
        clusters.append(
            TopicCluster(
                cluster_id=len(clusters) + 1,
                label=f"{dominant_cat} Theme",
                top_terms=top_terms,
                clause_ids=[clauses[i].span.clause_id for i in member_indices],
            )
        )
    return clusters


def detect_missing_protections(clauses: list[AnalyzedClause]) -> list[MissingProtection]:
    """Identify standard contractual/policy protections absent from the document."""
    present = {c.classification.category for c in clauses if c.classification.confidence >= 0.22}
    missing: list[MissingProtection] = []
    for category, importance, reason in EXPECTED_PROTECTIONS:
        if category not in present:
            missing.append(
                MissingProtection(
                    category=category,
                    importance=importance,  # type: ignore[arg-type]
                    reason=reason,
                )
            )
    return missing


def compare_document_reports(
    report_a: DocumentAnalysisReport,
    report_b: DocumentAnalysisReport,
    match_threshold: float = 0.24,
) -> DocumentComparisonReport:
    """Compare two analyzed documents clause-by-clause using TF-IDF cosine similarity."""
    clauses_a = report_a.clauses
    clauses_b = report_b.clauses

    if not clauses_a or not clauses_b:
        return DocumentComparisonReport(
            doc_a_name=report_a.document_name,
            doc_b_name=report_b.document_name,
            overall_similarity=0.0,
            doc_a_risk_score=report_a.metrics.overall_risk_score,
            doc_b_risk_score=report_b.metrics.overall_risk_score,
            alignments=[],
            only_in_b=[f"{c.span.clause_id}: {c.span.section_title}" for c in clauses_b],
        )

    texts_a = [c.span.text for c in clauses_a]
    texts_b = [c.span.text for c in clauses_b]

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    vec.fit(texts_a + texts_b)
    mat_a = vec.transform(texts_a)
    mat_b = vec.transform(texts_b)
    sim_matrix = cosine_similarity(mat_a, mat_b)

    matched_b_indices: set[int] = set()
    alignments: list[ClauseComparisonPair] = []

    for idx_a, clause_a in enumerate(clauses_a):
        row = sim_matrix[idx_a]
        best_b = int(np.argmax(row))
        best_sim = round(float(row[best_b]), 3)

        if best_sim >= match_threshold:
            clause_b = clauses_b[best_b]
            matched_b_indices.add(best_b)
            risk_delta = clause_a.risk.score - clause_b.risk.score
            status = "MATCHED" if best_sim >= 0.42 and abs(risk_delta) < 18 else "DIVERGENT"
            alignments.append(
                ClauseComparisonPair(
                    clause_a_id=clause_a.span.clause_id,
                    clause_a_title=clause_a.span.section_title,
                    clause_a_category=clause_a.classification.category,
                    clause_a_risk=clause_a.risk.score,
                    clause_b_id=clause_b.span.clause_id,
                    clause_b_title=clause_b.span.section_title,
                    clause_b_risk=clause_b.risk.score,
                    similarity_score=best_sim,
                    risk_delta=risk_delta,
                    status=status,
                )
            )
        else:
            alignments.append(
                ClauseComparisonPair(
                    clause_a_id=clause_a.span.clause_id,
                    clause_a_title=clause_a.span.section_title,
                    clause_a_category=clause_a.classification.category,
                    clause_a_risk=clause_a.risk.score,
                    similarity_score=best_sim,
                    status="ONLY_IN_A",
                )
            )

    only_in_b = [
        f"{clauses_b[i].span.clause_id}: {clauses_b[i].span.section_title} ({clauses_b[i].classification.category}, Risk {clauses_b[i].risk.score})"
        for i in range(len(clauses_b))
        if i not in matched_b_indices
    ]

    # Document-level cosine similarity over concatenated clause text
    doc_mat = vec.transform([" ".join(texts_a), " ".join(texts_b)])
    overall_sim = round(float(cosine_similarity(doc_mat[0], doc_mat[1])[0, 0]), 3)

    return DocumentComparisonReport(
        doc_a_name=report_a.document_name,
        doc_b_name=report_b.document_name,
        overall_similarity=overall_sim,
        doc_a_risk_score=report_a.metrics.overall_risk_score,
        doc_b_risk_score=report_b.metrics.overall_risk_score,
        alignments=alignments,
        only_in_b=only_in_b,
    )
