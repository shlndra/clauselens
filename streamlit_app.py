"""Interactive Streamlit Web UI for ClauseLens (NLP-First Contract & Policy Analyzer)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Allow running directly via `streamlit run app.py` without requiring editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clauselens.config import SAMPLES_DIR, GenAIMode, Settings  # noqa: E402
from clauselens.genai_brief import _build_clause_digest  # noqa: E402
from clauselens.nlp.loader import load_text_from_bytes  # noqa: E402
from clauselens.pipeline import ClauseLensPipeline  # noqa: E402
from clauselens.schemas import AnalyzedClause, DocumentAnalysisReport  # noqa: E402

st.set_page_config(
    page_title="ClauseLens · NLP Contract & Policy Analyzer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_COLORS = {
    "LOW": "#16a34a",
    "MEDIUM": "#d97706",
    "HIGH": "#dc2626",
    "CRITICAL": "#7f1d1d",
}

st.markdown(
    """
    <style>
    .metric-card {
        background: rgba(120, 120, 140, 0.08);
        border: 1px solid rgba(120, 120, 140, 0.2);
        border-radius: 10px;
        padding: 14px 16px;
    }
    .risk-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
        color: white;
    }
    .nlp-pill {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px 4px 2px 0;
        border-radius: 6px;
        font-size: 0.78rem;
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _list_sample_files() -> list[Path]:
    if not SAMPLES_DIR.is_dir():
        return []
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.is_file())


def _badge_html(level: str, text: str | None = None) -> str:
    color = RISK_COLORS.get(level, "#475569")
    label = text or level
    return f'<span class="risk-badge" style="background:{color};">{label}</span>'


def _render_clause_card(clause: AnalyzedClause) -> None:
    r = clause.risk
    c = clause.classification
    f = clause.nlp_features
    badge = _badge_html(r.level, f"{r.level} · {r.score}/100")

    header = (
        f"{clause.span.clause_id} — {clause.span.section_title}  "
        f"[{c.category} · {c.confidence:.0%}]  (Risk {r.score}/100 {r.level})"
    )
    expanded = r.level in {"HIGH", "CRITICAL"}
    with st.expander(header, expanded=expanded):
        top_left, top_right = st.columns([2, 1])
        with top_left:
            st.markdown(
                f"{badge} &nbsp; **Category:** `{c.category}` ({c.confidence:.0%}) &nbsp;|&nbsp; "
                f"**Modality:** `{f.primary_modality}` &nbsp;|&nbsp; "
                f"**Balance:** `{r.asymmetry}`",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Playbook Alignment: {c.playbook_match_score:.0%} ({c.nearest_playbook_title}) · "
                f"Readability: Grade {f.readability_grade} · Passive Voice: {f.passive_ratio:.0%} · "
                f"Legalese Density: {f.legalese_density:.1%}"
            )
        with top_right:
            if c.discriminative_terms:
                pills = "".join(f'<span class="nlp-pill">{t}</span>' for t in c.discriminative_terms)
                st.markdown(f"**Top TF-IDF Signals:**<br>{pills}", unsafe_allow_html=True)

        st.markdown("**Clause Text:**")
        st.write(clause.span.text)

        if r.extractive_summary:
            st.info(f"**TextRank Extractive Key Sentence:** {r.extractive_summary}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Deterministic NLP Risk Triggers**")
            if r.triggers:
                for trig in r.triggers:
                    st.markdown(
                        f"- **[{trig.severity}] {trig.label}** (+{trig.weight}): "
                        f"`{trig.matched_phrase}` — {trig.rationale}"
                    )
            else:
                st.write("No deterministic risk patterns triggered.")

        with col_b:
            st.markdown("**Extracted NER, Deadlines & Deontic Signals**")
            if f.entities:
                ent_pills = "".join(
                    f'<span class="nlp-pill">{e.text} ({e.label})</span>' for e in f.entities[:8]
                )
                st.markdown(ent_pills, unsafe_allow_html=True)
            else:
                st.write("No named entities or numeric caps detected.")
            if f.deontic_signals:
                for sig in f.deontic_signals[:3]:
                    subj = sig.subject or "implicit subject"
                    neg_note = " [NEGATED]" if sig.negated else ""
                    st.caption(f"• {sig.modality}{neg_note}: `{subj}` → `{sig.modal_verb}`")

        if clause.genai_brief is not None:
            st.success(
                f"**Bounded GenAI Micro-Brief (`{clause.genai_brief.backend_used}`):**\n\n"
                f"{clause.genai_brief.plain_english}\n\n"
                f"**Suggested Review Question:** _{clause.genai_brief.review_question}_"
            )


def _render_overview_charts(report: DocumentAnalysisReport) -> None:
    df = pd.DataFrame(
        [
            {
                "Clause": f"{c.span.clause_id}",
                "Title": c.span.section_title[:28],
                "Risk Score": c.risk.score,
                "Risk Level": c.risk.level,
                "Category": c.classification.category,
                "Modality": c.nlp_features.primary_modality,
            }
            for c in report.clauses
        ]
    )
    if df.empty:
        return

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Clause Risk Profile")
        risk_chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Clause:N", sort=None),
                y=alt.Y("Risk Score:Q", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Risk Level:N",
                    scale=alt.Scale(
                        domain=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                        range=["#16a34a", "#d97706", "#dc2626", "#7f1d1d"],
                    ),
                ),
                tooltip=["Clause", "Title", "Category", "Risk Score", "Risk Level", "Modality"],
            )
            .properties(height=270)
        )
        st.altair_chart(risk_chart, use_container_width=True)

    with c2:
        st.markdown("#### Deontic Modality & Category Split")
        mod_df = df.groupby("Modality", as_index=False).size().rename(columns={"size": "Clauses"})
        mod_chart = (
            alt.Chart(mod_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("Modality:N", sort="-x"),
                x=alt.X("Clauses:Q"),
                color=alt.Color("Modality:N", legend=None),
                tooltip=["Modality", "Clauses"],
            )
            .properties(height=270)
        )
        st.altair_chart(mod_chart, use_container_width=True)


def main() -> None:
    st.title("⚖️ ClauseLens — Contract & Policy Clause Analyzer")
    st.caption(
        "Architecture: **~90% Classic & Statistical NLP** (spaCy NER, dependency modality, TF-IDF + LogisticRegression, "
        "TextRank, NMF topics) + **~10% Bounded GenAI** (plain-English brief on top flagged digests only)."
    )

    with st.sidebar:
        st.header("1. Document Source")
        samples = _list_sample_files()
        source_mode = st.radio(
            "Input Method",
            ["Built-in Sample", "Upload File (.txt/.md/.docx/.pdf)", "Paste Text"],
        )

        doc_name = "Custom Text"
        raw_text = ""
        if source_mode == "Built-in Sample" and samples:
            chosen = st.selectbox("Select Sample Contract / Policy", samples, format_func=lambda p: p.name)
            doc_name = chosen.name
            raw_text = chosen.read_text(encoding="utf-8")
        elif source_mode == "Upload File (.txt/.md/.docx/.pdf)":
            uploaded = st.file_uploader("Upload Document", type=["txt", "md", "docx", "pdf"])
            if uploaded is not None:
                doc_name = uploaded.name
                try:
                    raw_text = load_text_from_bytes(uploaded.name, uploaded.getvalue())
                except Exception as exc:
                    st.error(str(exc))
        else:
            doc_name = st.text_input("Document Title", value="Pasted Agreement")
            raw_text = st.text_area("Paste Contract or Policy Text", height=220)

        st.divider()
        st.header("2. Bounded GenAI Controls")
        genai_mode: GenAIMode = st.selectbox(
            "GenAI Mode",
            ["auto", "offline", "off", "groq", "gemini", "openai"],
            index=0,
            help="'auto' uses Groq/Gemini/OpenAI if keys are set, otherwise runs 100% offline deterministic realization.",
        )
        max_genai_clauses = st.slider(
            "Max Flagged Clauses Sent to GenAI",
            min_value=0,
            max_value=8,
            value=3,
            help="Hard ceiling ensuring GenAI stays tiny and bounded.",
        )
        session_groq_key = st.text_input("Optional Groq API Key (session only)", type="password")
        session_gemini_key = st.text_input("Optional Gemini API Key (session only)", type="password")
        session_openai_key = st.text_input("Optional OpenAI API Key (session only)", type="password")

    settings = Settings.from_env(
        genai_mode_override=genai_mode,
        max_genai_clauses_override=max_genai_clauses,
    )
    if session_groq_key.strip():
        settings.groq_api_key = session_groq_key.strip()
    if session_gemini_key.strip():
        settings.gemini_api_key = session_gemini_key.strip()
    if session_openai_key.strip():
        settings.openai_api_key = session_openai_key.strip()

    if not raw_text.strip():
        st.info("Select a built-in sample, upload a document, or paste contract/policy text in the sidebar to begin.")
        return

    pipeline = ClauseLensPipeline(settings=settings)
    with st.spinner("Running classic NLP segmentation, NER, classification, risk scoring, and bounded briefing..."):
        report = pipeline.analyze_text(raw_text, document_name=doc_name)

    m = report.metrics
    g = report.genai_usage

    # Top KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Overall Risk", f"{m.overall_risk_score}/100", m.overall_risk_level, delta_color="inverse")
    k2.metric("Clauses / Words", f"{m.total_clauses}", f"{m.total_words} words")
    k3.metric("NLP vs GenAI Split", f"{g.nlp_workload_pct:.1f}% NLP", f"{g.genai_workload_pct:.1f}% GenAI")
    k4.metric("GenAI Scope", f"{g.clauses_sent_to_genai}/{g.total_clauses} clauses", g.backend_used)
    k5.metric("Classifier 5-Fold CV", f"{m.classifier_cv_accuracy:.1%} acc", f"Macro-F1 {m.classifier_cv_macro_f1:.1%}")

    if g.fallback_reason:
        st.warning(f"GenAI fallback notice: {g.fallback_reason}")

    if g.executive_tldr:
        st.markdown(f"**Executive TL;DR:** {g.executive_tldr}")

    if report.missing_protections:
        missing_str = " · ".join(f"**{mp.category}** ({mp.importance})" for mp in report.missing_protections)
        st.warning(f"Missing Standard Protections Detected by NLP Audit: {missing_str}")

    tab_clauses, tab_nlp_proof, tab_compare = st.tabs(
        ["📋 Clause Risk & NLP Inspector", "🔬 Topics, Keyphrases & GenAI Audit", "⚖️ Compare Two Documents"]
    )

    with tab_clauses:
        _render_overview_charts(report)
        st.divider()
        f1, f2 = st.columns(2)
        with f1:
            selected_levels = st.multiselect(
                "Filter by Risk Level",
                ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                default=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
            )
        with f2:
            categories = sorted({c.classification.category for c in report.clauses})
            selected_cats = st.multiselect("Filter by Clause Category", categories, default=categories)

        filtered = [
            c
            for c in report.clauses
            if c.risk.level in selected_levels and c.classification.category in selected_cats
        ]
        st.caption(f"Showing {len(filtered)} of {len(report.clauses)} clauses.")
        for clause in filtered:
            _render_clause_card(clause)

    with tab_nlp_proof:
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("#### Latent Themes (TF-IDF + NMF Clustering)")
            if report.topics:
                for topic in report.topics:
                    st.markdown(
                        f"- **Topic {topic.cluster_id}: {topic.label}** — "
                        f"Terms: `{', '.join(topic.top_terms)}` · Clauses: `{', '.join(topic.clause_ids)}`"
                    )
            else:
                st.write("Document too short for multi-topic NMF clustering.")

            st.markdown("#### Top TF-IDF Document Keyphrases")
            if report.top_keyphrases:
                st.write(", ".join(f"`{kp}`" for kp in report.top_keyphrases))

        with p2:
            st.markdown("#### Bounded GenAI Audit Log")
            st.json(
                {
                    "mode_requested": g.mode_requested,
                    "backend_used": g.backend_used,
                    "clauses_sent_to_genai": f"{g.clauses_sent_to_genai} / {g.total_clauses}",
                    "document_words_processed_by_nlp": g.doc_word_count,
                    "distilled_digest_words_sent_to_genai": g.genai_input_words,
                    "estimated_input_tokens": g.estimated_input_tokens,
                    "estimated_output_tokens": g.estimated_output_tokens,
                    "nlp_workload_pct": g.nlp_workload_pct,
                    "genai_workload_pct": g.genai_workload_pct,
                }
            )

        st.markdown("#### Exact Distilled JSON Payload Permitted to Reach GenAI")
        flagged_digests = [
            _build_clause_digest(c)
            for c in report.clauses
            if c.genai_brief is not None
        ]
        st.code(json.dumps(flagged_digests, indent=2), language="json")

        st.download_button(
            "Download Full JSON Report",
            data=report.model_dump_json(indent=2),
            file_name=f"{Path(doc_name).stem}_clauselens_report.json",
            mime="application/json",
        )

    with tab_compare:
        st.markdown("Compare two agreements clause-by-clause using **TF-IDF Cosine Similarity** & risk deltas.")
        if len(samples) >= 2:
            c_left, c_right = st.columns(2)
            with c_left:
                sample_a = st.selectbox("Document A", samples, index=0, format_func=lambda p: p.name, key="cmp_a")
            with c_right:
                sample_b = st.selectbox(
                    "Document B",
                    samples,
                    index=min(2, len(samples) - 1),
                    format_func=lambda p: p.name,
                    key="cmp_b",
                )
            if st.button("Run TF-IDF Document Comparison", type="primary"):
                comp = pipeline.compare_texts(
                    sample_a.read_text(encoding="utf-8"),
                    sample_a.name,
                    sample_b.read_text(encoding="utf-8"),
                    sample_b.name,
                )
                m1, m2, m3 = st.columns(3)
                m1.metric(f"{comp.doc_a_name} Risk", f"{comp.doc_a_risk_score}/100")
                m2.metric(f"{comp.doc_b_name} Risk", f"{comp.doc_b_risk_score}/100")
                m3.metric("Overall TF-IDF Similarity", f"{comp.overall_similarity:.1%}")

                comp_rows = [
                    {
                        "Doc A Clause": f"{p.clause_a_id}: {p.clause_a_title}",
                        "Category": p.clause_a_category,
                        "Risk A": p.clause_a_risk,
                        "Matched Doc B": f"{p.clause_b_id}: {p.clause_b_title}" if p.clause_b_id else "—",
                        "Risk B": p.clause_b_risk if p.clause_b_risk is not None else None,
                        "Cosine Sim": p.similarity_score,
                        "Risk Delta (A-B)": p.risk_delta if p.clause_b_id else None,
                        "Status": p.status,
                    }
                    for p in comp.alignments
                ]
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)
                if comp.only_in_b:
                    st.info("Clauses present only in Document B:\n\n" + "\n".join(f"- {x}" for x in comp.only_in_b))


if __name__ == "__main__":
    main()
