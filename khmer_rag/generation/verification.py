"""Conservative output checks, not a substitute for human factual review."""

import re
from decimal import Decimal

from khmer_rag.retrieval.query import normalize_search_text

NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def numeric_values(text, strip_list_labels=False):
    text = normalize_search_text(text)
    if strip_list_labels:
        text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    return {
        str(Decimal(match.group().replace(",", "")).normalize()) for match in NUMBER.finditer(text)
    }


def unsupported_numbers(answer, context_results):
    """Flag novel numbers. Matching values do NOT prove matching metric, year or unit."""
    evidence = "\n".join(
        chunk.get("text", "") + "\n" + chunk.get("metadata", {}).get("document_name", "")
        for _, chunk in context_results
    )
    return sorted(numeric_values(answer, strip_list_labels=True) - numeric_values(evidence))
