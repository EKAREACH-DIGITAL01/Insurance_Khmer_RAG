"""Lightweight evidence ranking and bounded public-service page completion."""

import re

from khmer_rag.config import CONTEXT_K
from khmer_rag.retrieval.query import normalize_search_text, question_years


def rank_evidence(question, results):
    """Prefer a named reference and requested statistical year within retrieved candidates.

    This never promotes arbitrary corpus chunks or treats RRF as confidence.
    Year checks use the passage/title, not the scrape date or URL upload year.
    """
    compact = re.sub(r"[\s«»\"“”]+", "", normalize_search_text(question))
    years = question_years(question)
    normalized = normalize_search_text(question).casefold()
    sections = set(
        re.findall(r"(?:ផ្នែក|ចំណុច|section)\s*([0-9]+(?:\.[0-9]+){1,3})(?![0-9.])", normalized)
    )
    glossary_requested = "សទ្ទានុក្រម" in normalized or "glossary" in normalized
    ranked = []
    for score, chunk in results:
        meta = chunk.get("metadata", {})
        title = re.sub(r"[\s«»\"“”]+", "", normalize_search_text(meta.get("document_name", "")))
        multiplier = 1.35 if len(title) >= 14 and title in compact else 1.0
        if sections and normalize_search_text(meta.get("section_reference", "")) in sections:
            multiplier *= 2.2
        if glossary_requested:
            for term in meta.get("glossary_terms", []):
                term = normalize_search_text(term).casefold()
                if term and re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", normalized):
                    multiplier *= 2.2
                    break
        if years and meta.get("document_type") in {"statistics", "publication"}:
            evidence_years = question_years(
                meta.get("document_name", "") + " " + chunk.get("text", "")
            )
            if years <= evidence_years:
                multiplier *= 1.15
            elif evidence_years and not years & evidence_years:
                multiplier *= 0.65
        ranked.append((score * multiplier, chunk))
    return sorted(ranked, key=lambda result: result[0], reverse=True)


def complete_service_page(selected, corpus, char_budget=6500):
    """Keep a retrieved checklist's same-page requirements together when they fit."""
    if not selected:
        return selected
    score, first = selected[0]
    meta = first.get("metadata", {})
    pages = meta.get("page_numbers")
    if meta.get("document_type") != "public_service" or not pages:
        return selected
    siblings = [
        c
        for c in corpus
        if c.get("metadata", {}).get("document_id") == meta.get("document_id")
        and c.get("metadata", {}).get("page_numbers") == pages
    ]
    siblings.sort(key=lambda c: c["metadata"].get("sequence", 0))
    if (
        not siblings
        or len(siblings) > CONTEXT_K
        or sum(len(c["text"]) for c in siblings) > char_budget
    ):
        return selected
    used = {c["chunk_id"] for c in siblings}
    return ([(score, c) for c in siblings] + [r for r in selected if r[1]["chunk_id"] not in used])[
        :CONTEXT_K
    ]
