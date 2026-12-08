# Khmer Query and Answer Validation

Validated on 2026-12-06 against the existing local corpus of 3,092 chunks.

## Implemented Behavior

- Normalize Khmer digit scripts, invisible separators and whitespace for search.
- Search original and repaired forms for common insurance spelling mistakes.
- Run lexical search before declining weak dense retrieval, with topic and number checks.
- Exclude zero-score keyword candidates and preserve raw similarity diagnostics.
- Read company counts from source paragraphs, respecting reporting year and insurance type.
- Preserve policy-table year columns and reject shortcuts for unsupported years.
- Keep relevant retrieved context when adding a structured source.
- Generate biographies from their retrieved text rather than a fixed summary.
- Ask for a document name when a legal article number matches multiple laws.
- Avoid interpreting total premiums as premiums for an individual insurance type.
- Stop repetition at the backend, and flag provider output-limit truncation.
- Preserve the last answer item instead of silently deleting an unpunctuated tail.
- Deduplicate source references and narrow them for deterministic answers.

## Retrieval Measurement

Command: `.venv/bin/python scripts/25_evaluate_query_robustness.py --dense`

The test uses the locally cached BGE-M3 model, FAISS index, rebuilt in-memory BM25,
runtime context selection and structured-source fallback. It does not run OCR,
rebuild stored embeddings, start a chatbot server, or call a generation API.

| Query processing | Expected document in selected context |
| --- | --- |
| Original wording with the updated retrieval rules | 16 / 17 |
| Normalized wording plus spelling repair | 17 / 17 |

The fixture covers management, premiums, company counts, annual publications,
institution listings, policy counts and claims guidance. It includes valid
queries and spelling, spacing, invisible-separator and numeral variants. This
is a small regression set, not an independent accuracy benchmark. The original
column is an ablation of query repair, not a measurement of the old release.

## Answer Checks and Limits

Offline tests exercise source-derived counts, wrong-year rejection, insurance
type preservation, ambiguous legal articles, missing evidence, token budgets,
truncation, repetition, queue events and existing UI behavior using fake
generators. This verifies code behavior, not natural-language answer quality.

No live generation was evaluated because the local generation server was not
running. Source retrieval success does not prove that a model answers correctly.
The original corpus can still contain OCR errors, navigation text, missing
pages, incomplete tables and outdated statistics. These changes do not certify
website coverage or fix missing information. A Khmer reviewer should evaluate
live answers against source pages before a public demo.

Restart an existing chatbot process to load these modules and refresh its BM25
cache. No re-extraction or FAISS rebuild is required for this update.
