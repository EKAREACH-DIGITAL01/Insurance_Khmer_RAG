"""Conservative Khmer query repair; source text and user messages stay intact."""

import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache

_KHMER_RUN = re.compile(r"[\u1780-\u17d3]+")
_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")

# Only domain vocabulary is repairable. People, company names, numbers and
# short words are deliberately excluded from fuzzy spelling correction.
DOMAIN_TERMS = (
    "ធានារ៉ាប់រង",
    "បុព្វលាភ",
    "អាយុជីវិត",
    "ខ្នាតតូច",
    "គ្រឹះស្ថាន",
    "ក្រុមហ៊ុន",
    "បណ្ណសន្យា",
    "ថ្នាក់ដឹកនាំ",
    "រចនាសម្ព័ន្ធ",
    "និយ័តករ",
    "របាយការណ៍",
    "ប្រចាំឆ្នាំ",
    "បោះពុម្ពផ្សាយ",
    "សេវាសាធារណៈ",
    "អាជ្ញាប័ណ្ណ",
    "សំណង",
    "អនុក្រឹត្យ",
    "ប្រកាស",
    "មាត្រា",
    "ប្រការ",
)
_ALIASES = {
    "ធានរបង": "ធានារ៉ាប់រង",
    "ធានារាប់រង": "ធានារ៉ាប់រង",
    "ធានារ៉ាបរង": "ធានារ៉ាប់រង",
    "ធានារ៉ាប់រ៉ង": "ធានារ៉ាប់រង",
    "បុព្វលាផ": "បុព្វលាភ",
    "គ្រិះស្ថាន": "គ្រឹះស្ថាន",
    "របាយការណ": "របាយការណ៍",
}


def normalize_search_text(text):
    """Unify Unicode, invisible separators, Khmer spacing and digit scripts."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFC", text or ""))
    text = re.sub(r"(?<=[\u1780-\u17d3])\s+(?=[\u1780-\u17d3])", "", text)
    return re.sub(r"\s+", " ", text).strip().translate(_DIGITS)


def question_years(text):
    return set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", normalize_search_text(text)))


def _repair_run(match):
    run = match.group()
    if len(run) > 512:
        return run
    protected = [
        (m.start(), m.end()) for term in DOMAIN_TERMS for m in re.finditer(re.escape(term), run)
    ]
    candidates = []
    for term in DOMAIN_TERMS:
        if len(term) < 8:
            continue
        budget = 2 if len(term) >= 12 else 1
        for start in range(len(run)):
            for size in range(len(term) - budget, len(term) + budget + 1):
                end = start + size
                if end > len(run) or any(start < b and end > a for a, b in protected):
                    continue
                candidate = run[start:end]
                # Preserve both boundaries to avoid eating adjoining Khmer words.
                if candidate[:2] != term[:2] or candidate[-1:] != term[-1:]:
                    continue
                matcher = SequenceMatcher(None, candidate, term, autojunk=False)
                edits = sum(
                    max(b - a, d - c) for op, a, b, c, d in matcher.get_opcodes() if op != "equal"
                )
                if 0 < edits <= budget and matcher.ratio() >= 0.87:
                    candidates.append((edits, -matcher.ratio(), start, end, term))
    selected = []
    for edits, ratio, start, end, term in sorted(candidates):
        if any(start < b and end > a for a, b, _ in selected):
            continue
        if any(
            e == edits and r == ratio and s == start and t != term for e, r, s, _, t in candidates
        ):
            continue
        selected.append((start, end, term))
    for start, end, term in sorted(selected, reverse=True):
        run = run[:start] + term + run[end:]
    return run


@lru_cache(maxsize=256)
def prepare_query(question):
    """Return normalized original and repaired forms, without guessing entities."""
    original = normalize_search_text(question)
    corrected = original
    for wrong, right in _ALIASES.items():
        corrected = re.sub(
            re.escape(wrong),
            lambda m: wrong if corrected.startswith(right, m.start()) else right,
            corrected,
        )
    corrected = _KHMER_RUN.sub(_repair_run, corrected)
    return tuple(dict.fromkeys((original, corrected)))


def lexical_evidence_matches(question, chunk):
    """Allow a weak dense match only when meaningful query text is supported."""
    query = normalize_search_text(question).lower()
    for filler in (
        "សូមប្រាប់",
        "តើ",
        "មានអ្វីខ្លះ",
        "ជាអ្វី",
        "ប៉ុន្មាន",
        "មាន",
        "ចំនួន",
        "សម្រាប់",
        "ក្នុង",
        "នៅ",
        "ប្រទេស",
        "កម្ពុជា",
        "ឆ្នាំ",
        "ធានារ៉ាប់រង",
        "?",
        "។",
    ):
        query = query.replace(filler, "")
    query = re.sub(r"[\s0-9?។,៖:.!]+", "", query)
    if len(query) < 8:
        return False
    metadata = chunk.get("metadata", {})
    evidence = normalize_search_text(
        (metadata.get("document_name") or "") + " " + (chunk.get("text") or "")
    ).lower()
    grams = {query[i : i + 3] for i in range(len(query) - 2)}
    numbers = set(re.findall(r"\d+", normalize_search_text(question)))
    return sum(g in evidence for g in grams) / len(grams) >= 0.85 and numbers <= set(
        re.findall(r"\d+", evidence)
    )
