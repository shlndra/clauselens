"""Strictly bounded, hybrid GenAI briefing layer (~10% of pipeline).

GenAI NEVER sees the full contract or performs clause classification, NER, or risk scoring.
It ONLY translates pre-distilled structured NLP digests for the top-K flagged clauses
into plain-English summaries and negotiation questions.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from clauselens.config import Settings
from clauselens.schemas import (
    AnalyzedClause,
    GenAIClauseBrief,
    GenAIUsageMetrics,
    MissingProtection,
)

# Tailored plain-English fragments and negotiation questions grounded in NLP trigger rule IDs
TRIGGER_GUIDANCE: dict[str, tuple[str, str]] = {
    "UNILATERAL_CHANGE": (
        "one party can rewrite terms or fees at any time without mutual sign-off",
        "Can we require 30 days advance written notice and mutual sign-off for material term or fee changes?",
    ),
    "IMPLIED_ACCEPTANCE": (
        "merely continuing to use the service legally binds you to updated terms",
        "Can passive 'continued use' acceptance be replaced with explicit opt-in or email notice with a penalty-free exit?",
    ),
    "PERPETUAL_IRREVOCABLE_LICENSE": (
        "it grants permanent, non-revocable, royalty-free rights over submitted content or feedback",
        "Can the license be narrowed solely to operating the service during the active term and terminated on exit?",
    ),
    "AUTO_RENEWAL_LOCKIN": (
        "the agreement renews automatically unless you cancel within a strict window",
        "Can auto-renewal be converted to affirmative opt-in renewal or a shorter 15–30 day cancellation notice?",
    ),
    "LONG_NOTICE_WINDOW": (
        "missing a 60+ day advance notice window locks you into another full term",
        "Can the non-renewal notice deadline be shortened to 30 days with an automated reminder?",
    ),
    "UNCAPPED_INDEMNITY": (
        "the customer must defend and cover third-party claims without balanced vendor reciprocity",
        "Can indemnification be made mutual and subject to the overall liability cap with vendor IP indemnity included?",
    ),
    "ALL_CLAIMS_NO_CAP": (
        "it exposes you to open-ended financial damages with no monetary ceiling",
        "Can this clause be capped at 12 months of fees paid to match standard risk allocation?",
    ),
    "SOLE_DISCRETION": (
        "critical decisions are left to one side's unchecked 'sole discretion'",
        "Can 'sole discretion' be replaced with 'commercially reasonable judgment' and written justification?",
    ),
    "TERMINATE_WITHOUT_CAUSE": (
        "service can be cut off immediately without prior warning, cure time, or refund",
        "Can immediate suspension require prior notice (except severe security emergencies) plus a cure window?",
    ),
    "CLASS_ACTION_ARBITRATION": (
        "disputes must go to private arbitration and collective or jury claims are waived",
        "Is an arbitration opt-out window available, or can standard court venue be restored for IP/privacy claims?",
    ),
    "BROAD_DATA_SHARING": (
        "user or customer data may be shared with external partners, profiled, or used for AI training",
        "Can we add an explicit prohibition on selling data, behavioral ad sharing, and training models on Customer Data?",
    ),
    "INDEFINITE_RETENTION": (
        "data may be kept indefinitely rather than purged on a fixed post-termination schedule",
        "Can we mandate verified deletion or anonymization within 30 days after termination?",
    ),
    "NON_REFUNDABLE": (
        "fees are locked in as non-refundable even if the service underperforms or is terminated early",
        "Can we add a pro-rata refund of prepaid unused fees if terminated for vendor breach or SLA failure?",
    ),
    "AS_IS_DISCLAIMER": (
        "all performance, fitness, and reliability warranties are disclaimed outright",
        "Can we attach an explicit uptime SLA and a commitment that the service conforms to its documentation?",
    ),
    "VENDOR_CAP_EXCLUSION": (
        "the provider excludes virtually all financial liability or sets an ultra-low cap",
        "Can the liability cap be set mutually at 12 months of fees with carve-outs for data breach and willful misconduct?",
    ),
    "MISSING_RENEWAL_DEADLINE": (
        "auto-renewal is triggered without stating an exact opt-out deadline",
        "Can an explicit 30-day advance notice deadline and renewal reminder email be added?",
    ),
}


def _estimate_tokens(word_count: int) -> int:
    # Standard approximation: ~1.35 tokens per English/JSON word
    return int(round(word_count * 1.35))


def _build_clause_digest(clause: AnalyzedClause) -> dict[str, Any]:
    """Compress a clause into a minimal structured JSON payload for GenAI."""
    digest: dict[str, Any] = {
        "id": clause.span.clause_id,
        "cat": clause.classification.category,
        "risk": f"{clause.risk.score}/100 {clause.risk.level}",
        "asymmetry": clause.risk.asymmetry,
        "triggers": [t.label for t in clause.risk.triggers[:3]],
        "excerpt": clause.risk.extractive_summary[:130],
    }
    if clause.nlp_features.deadlines:
        digest["deadlines"] = clause.nlp_features.deadlines[:2]
    if clause.nlp_features.monetary_terms:
        digest["caps"] = clause.nlp_features.monetary_terms[:2]
    return digest


def _offline_clause_brief(clause: AnalyzedClause) -> GenAIClauseBrief:
    """Deterministic linguistic realization over pre-extracted NLP signals (zero API/network)."""
    triggers = clause.risk.triggers
    cat = clause.classification.category
    asym = clause.risk.asymmetry
    modality = clause.nlp_features.primary_modality.lower()

    if triggers:
        lead_rule = triggers[0].rule_id
        summary_point, default_question = TRIGGER_GUIDANCE.get(
            lead_rule,
            (
                f"it triggers '{triggers[0].label}' ({triggers[0].matched_phrase})",
                "Can this provision be narrowed with objective limits and mutual notice requirements?",
            ),
        )
        extra_context_parts: list[str] = []
        if len(triggers) > 1:
            extra_context_parts.append(f"It also flags {triggers[1].label.lower()}.")
        if clause.nlp_features.deadlines:
            extra_context_parts.append(f"Key timing extracted: {', '.join(clause.nlp_features.deadlines[:2])}.")
        if clause.nlp_features.monetary_terms:
            extra_context_parts.append(f"Financial cap/term noted: {', '.join(clause.nlp_features.monetary_terms[:2])}.")

        sentence_1 = (
            f"This {cat} clause carries a {clause.risk.level} risk score ({clause.risk.score}/100, {asym}) "
            f"with {modality} framing because {summary_point}."
        )
        sentence_2 = " ".join(extra_context_parts) if extra_context_parts else (
            f"Closest playbook match is {clause.classification.playbook_match_score:.0%} "
            f"('{clause.classification.nearest_playbook_title}')."
        )
        plain_english = f"{sentence_1} {sentence_2}".strip()
        review_question = default_question
    else:
        plain_english = (
            f"This {cat} clause scores {clause.risk.score}/100 ({clause.risk.level}, {asym}) "
            f"with primary {modality} obligations and no major red-flag patterns detected."
        )
        review_question = "Confirm extracted deadlines, party names, and scope match your commercial expectations."

    return GenAIClauseBrief(
        clause_id=clause.span.clause_id,
        plain_english=plain_english,
        review_question=review_question,
        backend_used="offline-deterministic",
        grounded_triggers=[t.label for t in triggers],
    )


def _offline_executive_tldr(
    doc_name: str,
    overall_score: int,
    overall_level: str,
    flagged: list[AnalyzedClause],
    missing: list[MissingProtection],
) -> str:
    if not flagged:
        base = f"{doc_name} shows a {overall_level} risk profile ({overall_score}/100) with largely balanced standard language."
    else:
        top_cats = ", ".join(dict.fromkeys(c.classification.category for c in flagged[:3]))
        base = (
            f"{doc_name} carries an overall {overall_level} risk score ({overall_score}/100), "
            f"driven primarily by {len(flagged)} flagged clause(s) across {top_cats}."
        )
    if missing:
        missing_names = ", ".join(m.category for m in missing[:3])
        return f"{base} Standard baseline protections not detected: {missing_names}."
    return f"{base} All core baseline contractual categories are present."


def _build_llm_prompt(
    doc_name: str,
    overall_score: int,
    overall_level: str,
    digests: list[dict[str, Any]],
    missing: list[MissingProtection],
) -> str:
    payload = {
        "document_name": doc_name,
        "overall_risk_score": overall_score,
        "overall_risk_level": overall_level,
        "missing_protections": [m.category for m in missing],
        "flagged_clause_digests": digests,
    }
    return (
        "You are a concise contract risk translator. Using ONLY the pre-extracted NLP JSON findings below, "
        "return valid JSON matching this exact structure:\n"
        "{\n"
        '  "executive_tldr": "Two concise plain-English sentences summarizing top risks and gaps.",\n'
        '  "briefs": [\n'
        '    {"clause_id": "C01", "plain_english": "Two short sentences.", "review_question": "One question?"}\n'
        "  ]\n"
        "}\n\n"
        "Include one separate object in \"briefs\" for EACH item in flagged_clause_digests. "
        "Do not invent facts or deadlines not present in the JSON.\n\n"
        f"NLP_DIGEST:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def _call_gemini(prompt: str, settings: Settings) -> dict[str, Any]:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 600,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": settings.gemini_api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=18) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"Gemini HTTP {exc.code}: {detail}") from exc

    candidates = raw.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    return json.loads(text)


def _call_openai(prompt: str, settings: Settings) -> dict[str, Any]:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    body = json.dumps(
        {
            "model": settings.openai_model,
            "temperature": 0.2,
            "max_tokens": 600,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Return strictly valid JSON grounded in the provided NLP digest."},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.openai_api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=18) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"OpenAI HTTP {exc.code}: {detail}") from exc

    choices = raw.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI returned no choices.")
    content = str(choices[0].get("message", {}).get("content", "")).strip()
    return json.loads(content)


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _call_groq(prompt: str, settings: Settings) -> dict[str, Any]:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    payload: dict[str, Any] = {
        "model": settings.groq_model,
        "temperature": 0.2,
        "max_completion_tokens": 1200,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return strictly valid JSON grounded in the provided NLP digest."},
            {"role": "user", "content": prompt},
        ],
    }
    if "gpt-oss" in settings.groq_model or "qwen" in settings.groq_model:
        payload["reasoning_effort"] = "low"

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.groq_api_key}",
            "User-Agent": "ClauseLens/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=18) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"Groq HTTP {exc.code}: {detail}") from exc

    choices = raw.get("choices") or []
    if not choices:
        raise RuntimeError("Groq returned no choices.")
    content = str(choices[0].get("message", {}).get("content", "")).strip()
    return _parse_json_object(content)


def _resolve_backend(settings: Settings) -> str:
    if settings.genai_mode == "off" or settings.max_genai_clauses == 0:
        return "off"
    if settings.genai_mode == "offline":
        return "offline"
    if settings.genai_mode in {"groq", "gemini", "openai"}:
        return settings.genai_mode
    # auto mode: prefer Groq/Gemini/OpenAI if configured, else offline fallback
    if settings.groq_api_key:
        return "groq"
    if settings.gemini_api_key:
        return "gemini"
    if settings.openai_api_key:
        return "openai"
    return "offline"


def generate_bounded_briefs(
    doc_name: str,
    doc_word_count: int,
    overall_score: int,
    overall_level: str,
    clauses: list[AnalyzedClause],
    missing: list[MissingProtection],
    settings: Settings,
) -> tuple[dict[str, GenAIClauseBrief], GenAIUsageMetrics]:
    """Run the tiny bounded GenAI step ONLY on top-K high/medium-risk clauses."""
    chosen_backend = _resolve_backend(settings)
    if chosen_backend == "off":
        return {}, GenAIUsageMetrics(
            mode_requested=settings.genai_mode,
            backend_used="disabled",
            clauses_sent_to_genai=0,
            total_clauses=len(clauses),
            doc_word_count=doc_word_count,
            nlp_workload_pct=100.0,
            genai_workload_pct=0.0,
            executive_tldr=_offline_executive_tldr(doc_name, overall_score, overall_level, [], missing),
        )

    # Gate: select ONLY high-priority flagged clauses meeting the risk threshold, capped at max_genai_clauses
    candidates = [
        c
        for c in clauses
        if c.risk.score >= settings.min_risk_score_for_genai
    ]
    candidates.sort(key=lambda c: c.risk.score, reverse=True)
    selected = candidates[: settings.max_genai_clauses]

    if not selected:
        tldr = _offline_executive_tldr(doc_name, overall_score, overall_level, [], missing)
        return {}, GenAIUsageMetrics(
            mode_requested=settings.genai_mode,
            backend_used="none-needed (all clauses low risk)",
            clauses_sent_to_genai=0,
            total_clauses=len(clauses),
            doc_word_count=doc_word_count,
            nlp_workload_pct=100.0,
            genai_workload_pct=0.0,
            executive_tldr=tldr,
        )

    digests = [_build_clause_digest(c) for c in selected]
    prompt = _build_llm_prompt(doc_name, overall_score, overall_level, digests, missing)
    # Count only the distilled digest words passed to GenAI (excluding static instructions for honest comparison,
    # or full serialized digest words)
    digest_words = len(json.dumps(digests).split())

    brief_map: dict[str, GenAIClauseBrief] = {}
    executive_tldr = ""
    fallback_reason: str | None = None
    actual_backend = chosen_backend

    if chosen_backend in {"groq", "gemini", "openai"}:
        model_label = (
            settings.groq_model
            if chosen_backend == "groq"
            else settings.gemini_model if chosen_backend == "gemini" else settings.openai_model
        )
        try:
            if chosen_backend == "groq":
                parsed = _call_groq(prompt, settings)
            elif chosen_backend == "gemini":
                parsed = _call_gemini(prompt, settings)
            else:
                parsed = _call_openai(prompt, settings)
            executive_tldr = str(parsed.get("executive_tldr", "")).strip()
            raw_briefs = parsed.get("briefs") or []
            by_id = {c.span.clause_id: c for c in selected}
            for item in raw_briefs:
                cid = str(item.get("clause_id", "")).strip()
                if cid in by_id:
                    brief_map[cid] = GenAIClauseBrief(
                        clause_id=cid,
                        plain_english=str(item.get("plain_english", "")).strip(),
                        review_question=str(item.get("review_question", "")).strip(),
                        backend_used=f"{chosen_backend}:{model_label}",
                        grounded_triggers=[t.label for t in by_id[cid].risk.triggers],
                    )
            actual_backend = f"{chosen_backend}:{model_label}"
        except Exception as exc:
            fallback_reason = f"{chosen_backend} unavailable ({exc}); fell back to offline synthesizer."
            actual_backend = "offline-deterministic"

    # Populate any missing clauses (or all clauses in offline mode) via deterministic offline synthesizer
    for clause in selected:
        if clause.span.clause_id not in brief_map:
            brief_map[clause.span.clause_id] = _offline_clause_brief(clause)
    if actual_backend == "offline":
        actual_backend = "offline-deterministic"

    if not executive_tldr:
        executive_tldr = _offline_executive_tldr(doc_name, overall_score, overall_level, selected, missing)

    output_words = len(executive_tldr.split()) + sum(
        len(b.plain_english.split()) + len(b.review_question.split()) for b in brief_map.values()
    )

    # Workload share reflects compact digest words vs. full document words processed by NLP
    denom = max(1, doc_word_count + digest_words)
    genai_pct = round((digest_words / denom) * 100.0, 1)
    nlp_pct = round(100.0 - genai_pct, 1)

    metrics = GenAIUsageMetrics(
        mode_requested=settings.genai_mode,
        backend_used=actual_backend,
        fallback_reason=fallback_reason,
        clauses_sent_to_genai=len(selected),
        total_clauses=len(clauses),
        doc_word_count=doc_word_count,
        genai_input_words=digest_words,
        genai_output_words=output_words,
        estimated_input_tokens=_estimate_tokens(len(prompt.split())),
        estimated_output_tokens=_estimate_tokens(output_words),
        nlp_workload_pct=nlp_pct,
        genai_workload_pct=genai_pct,
        executive_tldr=executive_tldr,
    )
    return brief_map, metrics
