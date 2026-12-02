"""spaCy NER, dependency-based deontic modality parsing, and legal pattern extractors."""

from __future__ import annotations

import re
from collections import Counter

from spacy.tokens import Span, Token

from clauselens.nlp.segmentation import get_spacy_nlp
from clauselens.schemas import ClauseNLPFeatures, DeonticSignal, ExtractedEntity, ModalityType

# Domain-specific legal regex extractors complementing spaCy NER
DEADLINE_RE = re.compile(
    r"\b(?:"
    r"(?:within|at\s+least|no\s+(?:later|less)\s+than|prior\s+to|for\s+a\s+period\s+of)\s+"
    r"\d{1,4}\s+(?:calendar\s+|business\s+)?(?:days?|weeks?|months?|years?|hours?)"
    r"|\d{1,4}[\-\s](?:day|week|month|year)\s+(?:written\s+)?(?:notice|period|term|window)"
    r")\b",
    re.I,
)

MONEY_CAP_RE = re.compile(
    r"(?:"
    r"(?:USD|US\$|\$|EUR|€|GBP|£)\s?\d[\d,]*(?:\.\d{1,2})?(?:\s?(?:million|thousand|billion|k|M))?"
    r"|\b\d{1,2}\s+months?(?:'|’)?\s+(?:of\s+)?(?:subscription\s+|service\s+)?fees?\b"
    r"|\bfees\s+paid\s+(?:in\s+the\s+(?:preceding|prior)\s+\d+\s+months?)\b"
    r")",
    re.I,
)

DEFINED_TERM_RE = re.compile(r'["“]([A-Z][A-Za-z0-9\s\-]{1,40})["”]')

LEGALESE_WORDS = frozenset(
    {
        "hereinafter",
        "hereof",
        "herein",
        "hereby",
        "hereto",
        "hereunder",
        "thereof",
        "therein",
        "thereby",
        "thereto",
        "thereunder",
        "notwithstanding",
        "aforesaid",
        "pursuant",
        "indemnify",
        "indemnification",
        "covenant",
        "irrevocable",
        "irrevocably",
        "perpetual",
        "perpetuity",
        "waive",
        "waiver",
        "forfeit",
        "forthwith",
        "whatsoever",
        "whomsoever",
        "severability",
        "fiduciary",
        "subrogate",
        "supersede",
        "injunctive",
        "unilateral",
        "unilaterally",
        "discretion",
        "consequential",
        "exemplary",
        "punitive",
        "liquidated",
        "arbitration",
    }
)

OBLIGATION_VERBS = frozenset({"shall", "must", "need", "required", "obligated", "agree", "agrees", "covenant", "covenants", "warrant", "warrants"})
PERMISSION_VERBS = frozenset({"may", "can", "permitted", "entitled", "authorized", "allowed"})
NEGATIVE_MARKERS = frozenset({"no", "not", "never", "neither", "nor", "without", "none", "prohibited", "restricted", "forbidden"})
CONDITION_PREFIXES = ("if ", "unless ", "except ", "provided that", "notwithstanding", "subject to", "in the event")
ENTITY_LABELS = frozenset({"ORG", "PERSON", "DATE", "MONEY", "PERCENT", "LAW", "GPE", "TIME"})


def _count_syllables(word: str) -> int:
    cleaned = re.sub(r"[^a-z]", "", word.lower())
    if not cleaned:
        return 0
    if len(cleaned) <= 3:
        return 1
    cleaned = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", cleaned)
    cleaned = re.sub(r"^y", "", cleaned)
    groups = re.findall(r"[aeiouy]{1,2}", cleaned)
    return max(1, len(groups))


def _compute_readability_grade(text: str, sentence_count: int) -> float:
    words = re.findall(r"[A-Za-z]+", text)
    if not words or sentence_count <= 0:
        return 0.0
    syllables = sum(_count_syllables(w) for w in words)
    words_per_sent = len(words) / sentence_count
    syllables_per_word = syllables / len(words)
    grade = 0.39 * words_per_sent + 11.8 * syllables_per_word - 15.59
    return round(max(1.0, min(24.0, grade)), 1)


def _find_subject_text(verb: Token) -> str | None:
    head = verb.head if verb.dep_ in {"aux", "auxpass"} else verb
    for child in head.children:
        if child.dep_ in {"nsubj", "nsubjpass"}:
            phrase = " ".join(t.text for t in child.subtree).strip()
            return phrase[:60] if phrase else None
    return None


def _has_negation(verb: Token, sent: Span) -> bool:
    head = verb.head if verb.dep_ in {"aux", "auxpass"} else verb
    for tok in (verb, head):
        for child in tok.children:
            if child.dep_ == "neg" or child.lower_ in NEGATIVE_MARKERS:
                return True
        if tok.lower_ in {"prohibited", "restricted", "forbidden"}:
            return True
    # Check subject determiner negation like "Neither party shall" or "No user may"
    for child in head.children:
        if child.dep_ in {"nsubj", "nsubjpass"}:
            if any(sub_tok.lower_ in {"no", "neither", "none"} for sub_tok in child.subtree):
                return True
    sent_lower = sent.text.lower()
    if any(marker in sent_lower for marker in ("under no circumstances", "in no event", "shall not", "may not", "must not")):
        return True
    return False


def _extract_deontic_signals(doc_sent: Span) -> list[DeonticSignal]:
    signals: list[DeonticSignal] = []
    sent_lower = doc_sent.text.strip().lower()
    has_condition_prefix = sent_lower.startswith(CONDITION_PREFIXES)

    for token in doc_sent:
        lemma = token.lemma_.lower()
        lower = token.lower_
        is_modal = token.tag_ == "MD" or lower in OBLIGATION_VERBS or lemma in OBLIGATION_VERBS or lower in PERMISSION_VERBS

        if not is_modal:
            # Also catch passive obligation phrases like "is prohibited from" or "is required to"
            if lower in {"prohibited", "restricted", "required", "obligated", "entitled", "permitted"}:
                is_modal = True
            else:
                continue

        negated = _has_negation(token, doc_sent)
        subject = _find_subject_text(token)

        if negated and (lower in OBLIGATION_VERBS or lower in PERMISSION_VERBS or lower in {"prohibited", "restricted"}):
            modality: ModalityType = "PROHIBITION"
        elif lower in {"prohibited", "restricted", "forbidden"}:
            modality = "PROHIBITION"
        elif lower in OBLIGATION_VERBS or lemma in {"agree", "warrant", "covenant"}:
            modality = "OBLIGATION"
        elif lower in PERMISSION_VERBS:
            modality = "PERMISSION"
        elif has_condition_prefix:
            modality = "CONDITION"
        else:
            modality = "DECLARATION"

        signals.append(
            DeonticSignal(
                modality=modality,
                modal_verb=token.text,
                subject=subject,
                negated=negated,
                evidence_sentence=doc_sent.text.strip(),
            )
        )

    if not signals and has_condition_prefix:
        signals.append(
            DeonticSignal(
                modality="CONDITION",
                modal_verb="(conditional)",
                subject=None,
                negated=False,
                evidence_sentence=doc_sent.text.strip(),
            )
        )

    return signals


def extract_clause_nlp_features(clause_text: str, model_name: str = "en_core_web_sm") -> ClauseNLPFeatures:
    """Run spaCy NER, dependency parsing, modality extraction, and readability analysis."""
    nlp = get_spacy_nlp(model_name)
    doc = nlp(clause_text)

    seen_entities: set[tuple[str, str]] = set()
    entities: list[ExtractedEntity] = []
    for ent in doc.ents:
        if ent.label_ in ENTITY_LABELS:
            clean = " ".join(ent.text.split())
            key = (clean.lower(), ent.label_)
            if clean and key not in seen_entities:
                seen_entities.add(key)
                entities.append(ExtractedEntity(text=clean, label=ent.label_, source="spacy"))

    deadlines = list(dict.fromkeys(m.group(0).strip() for m in DEADLINE_RE.finditer(clause_text)))
    for dl in deadlines:
        key = (dl.lower(), "DEADLINE")
        if key not in seen_entities:
            seen_entities.add(key)
            entities.append(ExtractedEntity(text=dl, label="DEADLINE", source="pattern"))

    monetary_terms = list(dict.fromkeys(m.group(0).strip() for m in MONEY_CAP_RE.finditer(clause_text)))
    for mt in monetary_terms:
        key = (mt.lower(), "MONETARY_CAP")
        if key not in seen_entities:
            seen_entities.add(key)
            entities.append(ExtractedEntity(text=mt, label="MONETARY_CAP", source="pattern"))

    defined_terms = list(dict.fromkeys(m.group(1).strip() for m in DEFINED_TERM_RE.finditer(clause_text)))

    sents = [s for s in doc.sents if s.text.strip()]
    all_signals: list[DeonticSignal] = []
    passive_sents = 0
    for sent in sents:
        all_signals.extend(_extract_deontic_signals(sent))
        if any(tok.dep_ in {"nsubjpass", "auxpass"} for tok in sent):
            passive_sents += 1

    if all_signals:
        # Priority order favors prohibitions & obligations over neutral declarations
        counts = Counter(sig.modality for sig in all_signals)
        if counts.get("PROHIBITION", 0) > 0 and counts["PROHIBITION"] >= counts.get("OBLIGATION", 0):
            primary_modality: ModalityType = "PROHIBITION"
        elif counts.get("OBLIGATION", 0) > 0:
            primary_modality = "OBLIGATION"
        elif counts.get("PERMISSION", 0) > 0:
            primary_modality = "PERMISSION"
        elif counts.get("CONDITION", 0) > 0:
            primary_modality = "CONDITION"
        else:
            primary_modality = counts.most_common(1)[0][0]
    else:
        primary_modality = "DECLARATION"

    alpha_tokens = [tok for tok in doc if tok.is_alpha]
    total_alpha = max(1, len(alpha_tokens))
    legalese_hits = sum(1 for tok in alpha_tokens if tok.lower_ in LEGALESE_WORDS)

    sent_count = max(1, len(sents))
    passive_ratio = round(passive_sents / sent_count, 3)
    avg_sent_len = round(total_alpha / sent_count, 1)
    readability_grade = _compute_readability_grade(clause_text, sent_count)
    legalese_density = round(legalese_hits / total_alpha, 4)

    return ClauseNLPFeatures(
        entities=entities,
        deadlines=deadlines,
        monetary_terms=monetary_terms,
        defined_terms=defined_terms,
        deontic_signals=all_signals,
        primary_modality=primary_modality,
        passive_ratio=passive_ratio,
        avg_sentence_length=avg_sent_len,
        readability_grade=readability_grade,
        legalese_density=legalese_density,
    )
