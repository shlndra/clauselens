"""Structural clause segmentation and sentence splitting for contracts and policies."""

from __future__ import annotations

import re
from functools import lru_cache

import spacy
from spacy.language import Language

from clauselens.schemas import ClauseSpan

# Patterns recognizing numbered clauses, sections, articles, markdown headers, and ALL-CAPS headers
HEADING_RE = re.compile(
    r"^(?:"
    r"(?:#{1,4}\s+.+)"
    r"|(?:(?:SECTION|ARTICLE|CLAUSE|PART)\s+(?:\d+(?:\.\d+)*|[IVXLCDM]+)\b.*)"
    r"|(?:\d+(?:\.\d+){0,3}[\.)]\s+[A-Z\"'].+)"
    r"|(?:[A-Z][A-Z0-9\s,&/\-]{3,65})$"
    r")"
)
NUMBERED_INLINE_RE = re.compile(r"^(\d+(?:\.\d+){0,3}[\.)])\s+([A-Z][^.:;\n]{2,65})[:.\-–—]\s+(.+)$")
MARKDOWN_PREFIX_RE = re.compile(r"^#{1,4}\s+")


@lru_cache(maxsize=2)
def get_spacy_nlp(model_name: str = "en_core_web_sm") -> Language:
    """Load and cache the spaCy pipeline, falling back to a blank English sentencizer if absent."""
    try:
        return spacy.load(model_name)
    except OSError:
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return nlp


def split_sentences(text: str, model_name: str = "en_core_web_sm") -> list[str]:
    """Split clause text into clean sentences using spaCy's dependency/sentencizer pipeline."""
    nlp = get_spacy_nlp(model_name)
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    return sentences if sentences else [text.strip()]


def _is_heading_only(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if MARKDOWN_PREFIX_RE.match(stripped):
        return True
    if re.match(r"^(?:SECTION|ARTICLE|CLAUSE|PART)\s+(?:\d+(?:\.\d+)*|[IVXLCDM]+)\b", stripped, re.I):
        return len(stripped.split()) <= 12 and not stripped.endswith(".")
    if re.match(r"^\d+(?:\.\d+){0,3}[\.)]?\s+[A-Za-z0-9\s,&/\-()]{2,65}$", stripped) and not stripped.endswith("."):
        return True
    if stripped.isupper() and 2 <= len(stripped.split()) <= 10:
        return True
    return False


def _extract_title_and_body(block: str, fallback_index: int) -> tuple[str, str]:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return f"Clause {fallback_index}", ""

    # If a document title banner precedes a section heading, keep the specific section heading
    while len(lines) >= 3 and _is_heading_only(lines[0]) and _is_heading_only(lines[1]):
        lines.pop(0)

    first = lines[0]
    if len(lines) >= 2 and _is_heading_only(first):
        clean_title = MARKDOWN_PREFIX_RE.sub("", first).strip(" :-–—")
        body = " ".join(lines[1:]).strip()
        return clean_title, body

    inline_match = NUMBERED_INLINE_RE.match(first)
    if inline_match:
        num, title_part, rest = inline_match.groups()
        clean_title = f"{num} {title_part}".strip()
        remaining = " ".join([rest, *lines[1:]]).strip()
        return clean_title, remaining

    joined = " ".join(lines).strip()
    # Derive concise fallback heading from opening numbered prefix or first few words
    num_prefix = re.match(r"^(\d+(?:\.\d+){0,3}[\.)])\s+", joined)
    if num_prefix:
        words = joined.split()[:6]
        return " ".join(words).rstrip(".,;:"), joined
    words = joined.split()[:6]
    short = " ".join(words).rstrip(".,;:")
    if len(joined.split()) > 6:
        short += "..."
    return short or f"Clause {fallback_index}", joined


def segment_clauses(raw_text: str, model_name: str = "en_core_web_sm") -> list[ClauseSpan]:
    """Segment a contract or policy into structured ClauseSpan objects."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    # Group lines into candidate blocks split by blank lines or major section boundaries
    blocks: list[str] = []
    current_lines: list[str] = []

    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            if current_lines:
                # Keep a standalone heading attached to the immediately following paragraph
                if len(current_lines) == 1 and _is_heading_only(current_lines[0]):
                    continue
                blocks.append("\n".join(current_lines))
                current_lines = []
            continue

        if current_lines and HEADING_RE.match(line) and not (
            len(current_lines) == 1 and _is_heading_only(current_lines[0])
        ):
            blocks.append("\n".join(current_lines))
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        blocks.append("\n".join(current_lines))

    # Merge any trailing orphan heading or stacked document banner with its body block
    merged_blocks: list[str] = []
    pending_headings: list[str] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) == 1 and _is_heading_only(lines[0]):
            pending_headings.append(lines[0])
            continue
        if pending_headings:
            # If multiple headings stacked (e.g., document title + Section 1), keep the innermost specific heading
            chosen_heading = pending_headings[-1]
            merged_blocks.append(f"{chosen_heading}\n{block}")
            pending_headings.clear()
        else:
            merged_blocks.append(block)
    if pending_headings and merged_blocks:
        merged_blocks[-1] = f"{merged_blocks[-1]}\n{pending_headings[-1]}"
    elif pending_headings:
        merged_blocks.append(pending_headings[-1])

    clauses: list[ClauseSpan] = []
    search_cursor = 0
    idx = 0

    for block in merged_blocks:
        idx += 1
        title, body = _extract_title_and_body(block, idx)
        if not body:
            continue
        # Skip ultra-short decorative headers/signature divider lines (< 5 words)
        word_count = len(re.findall(r"\b\w+\b", body))
        if word_count < 5 and len(merged_blocks) > 1:
            continue

        sentences = split_sentences(body, model_name=model_name)

        # Split exceptionally long monolithic blocks (>280 words) into readable sub-clauses
        if word_count > 280 and len(sentences) >= 4:
            mid = len(sentences) // 2
            sub_chunks = [
                (f"{title} (Part 1)", sentences[:mid]),
                (f"{title} (Part 2)", sentences[mid:]),
            ]
        else:
            sub_chunks = [(title, sentences)]

        for sub_title, sub_sents in sub_chunks:
            sub_text = " ".join(sub_sents).strip()
            sub_words = len(re.findall(r"\b\w+\b", sub_text))
            start_pos = normalized.find(sub_sents[0][:30], search_cursor)
            if start_pos == -1:
                start_pos = search_cursor
            end_pos = min(len(normalized), start_pos + len(sub_text))
            search_cursor = end_pos

            clause_num = len(clauses) + 1
            clauses.append(
                ClauseSpan(
                    clause_id=f"C{clause_num:02d}",
                    index=clause_num,
                    section_title=sub_title,
                    text=sub_text,
                    sentences=sub_sents,
                    start_char=start_pos,
                    end_char=end_pos,
                    word_count=sub_words,
                )
            )

    return clauses
