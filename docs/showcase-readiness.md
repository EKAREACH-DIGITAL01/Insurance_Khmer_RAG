# Showcase Readiness: 2026-12-07

## Current Repair Status

**Improved local candidate, not yet production-ready.** The first targeted run
used 48 of its approved 60 Gemini requests and stopped on HTTP 429. After the
user confirmed a reset and approved a new 30-request run with the same key,
one OCR request succeeded and the second returned HTTP 429 again. Both ledgers
are quota-stopped; no retries or key rotation followed either quota error.
The new page remains pending because its wording and a year still disagree
with the source image. There were 50 maintenance API attempts across the two
approved runs, not 50 completed extractions. Subsequent work was offline only.
The chatbot was not started, hosted or pushed to Git. Generator settings in
`.env` were not changed.

| Original blocker | Current state |
| --- | --- |
| 38 empty pages in included PDFs | 12 restored, 5 reviewed navigation/divider pages excluded, 21 still unresolved |
| 11 inconsistent tables | All 11 repaired in reviewed overlays; zero inconsistent-column exclusions in the new audit |
| Truncated/disconnected answers | Offline-tested rejection and completion notice; no successful new live validation yet |
| Provider timeouts | SDK retries disabled; hosted requests attempted once with bounded waits; no live proof of resolution |

The reviewed overlay contains 28 page decisions: 23 inclusions and 5 navigation
exclusions. Five entries use explicit manual image transcription, including one
contents-page marker; the others use saved Gemini output with source-image
corrections. These are **AI-assisted reviews, not human-certified Khmer OCR**.
All original PDFs, page images and OCR records are retained. A non-empty API
response was not treated as proof of accurate extraction: candidates with wrong
names, years, terms or reversed meanings remain outside the index.

The new corpus has 3,264 chunks, including all 49 student documents and their
1,435 unchanged chunk records. Its 858 unlabelled numeric lines still remain
excluded; repairing the 11 table shapes does not certify every chart or table.
The new chunk metadata preserves numbered publication sections for same-page
subsections and glossary entry terms separately from definition text.

Current artifacts:

- `data/ocr_review_plan.json`: input/PDF hashes, decisions and exact corrections.
- `data/12_ocr_repairs/irc-v3-reviewed/review.json`: finalized overlay hashes.
- `data/11_curated_corpus/irc-v3/audit.json`: current coverage and exclusion audit.
- `vector_db/BAAI-BGE-M3-irc-v3/`: selected index for the next application start.
- `reports/corpus_validation/repair-budget-2026-12-06.json`: 48-request quota-stopped ledger.
- `reports/corpus_validation/repair-budget-2026-12-07.json`: 2-request quota-stopped follow-up.
- `reports/corpus_validation/repair-status-2026-12-07.json`: consolidated handoff and remaining-page list.

The remaining pages use physical PDF page numbers, not printed footer numbers:

| Document ID | Unresolved pages |
| --- | --- |
| `website_file_2f70838051e2` | 3, 4 |
| `website_file_39f076910114` | 1, 5, 6, 8, 9, 26 |
| `website_file_78fb671a8a7d` | 9, 11 |
| `website_file_a2a9f95557bc` | 8, 11, 12, 56, 59, 60 |
| `website_file_c4a172db1586` | 72 |
| `website_file_db047ce07365` | 6, 7, 36, 37 |

## Current Verification

101 offline tests pass, including incomplete streams, hosted retry prevention,
quota-stop persistence, reviewed-overlay hashes, malformed OCR batches, numbered
section matching and glossary labels. These tests do not prove live generation
quality. The repaired-corpus retrieval comparison and four page-specific evidence
checks are recorded separately; they are not generated-answer accuracy scores.

| Measurement | V2 | Repaired V3 |
| --- | ---: | ---: |
| Expected source, all 504 questions | 491/504 | 491/504 |
| Student exact chunk | 393/400 | 393/400 |
| Existing literal evidence checks | 6/6 | 6/6 |
| Four new page-specific repair checks | 0/4 | 4/4 |

The 504-case comparison is `reports/corpus_validation/hybrid-v3-structured.json`.
Every question retained its previous source/chunk/evidence pass-or-fail result;
there were no offsetting regressions hidden by the aggregate. The new checks
are in `repair-evidence-v3-final.json` and were designed after reviewing the
repairs, not held out. A separate gated typo run passed 17/17 cases (16/17 using
only the original query). Five retained-target source misses remain; eight
legacy cases target deliberately excluded navigation pages.

FAISS count, dimensions, normalization and the prepared-chunk hash were verified.
All 1,435 student records compare equal to the original. The active pointer
selects V3, with V2 and the original index retained for rollback. No application
server was launched. Ruff lint/format and `git diff --check` pass. Unit component
tests still emit the existing Streamlit iframe deprecation warning; browser
acceptance testing was not performed.

No new answer-generation requests were made in either repair run because OCR hit
quota first. The six complete answers, one truncated answer and two timeouts
below are historical results from the earlier, separately approved run. The
current generation changes therefore still require live testing on the actual
intended generator. A fresh approved run after quota reset must use a new ledger;
never clear the existing quota latch or rotate accounts to continue it.

See the [script guide](../scripts/README.md) for offline rebuild, evaluation,
activation and rollback commands. Further repairs should target only unresolved
pages and reuse unchanged embeddings, not re-extract the entire website or the
student's 49 PDFs.

## Historical V2 Assessment

Everything below records the 2026-12-06 v2 baseline before the targeted repair.
Its corpus counts, test count, active-pointer statement and first release gate
are historical, not the current repair status above.

## Status

Improved local showcase candidate, not yet approved for unrestricted production.
The chatbot was not started or hosted. This assessment covers the cached IRC
corpus already on disk, not a fresh crawl or proof of whole-website coverage.
No new bulk Gemini OCR was run, and no credentials or chat history were published.

## Changes

- Preserved all 49 student legal documents and their 1,435 chunk records unchanged.
- Rebuilt website chunks by category, physical PDF page, section and table structure.
- Repeated table headers and metric labels in split tables, kept related rows together,
  and completed same-page public-service checklists within a bounded context budget.
- Removed navigation, download scaffolding and logo URLs from searchable text.
- Kept source URLs, titles, pages, extraction status and snapshot dates in metadata.
- Added named-document/year ranking while retaining alternative relevant references.
- Added conservative Khmer query repair without rewriting source facts or people's names.
- Added final unsupported-number rejection, source-page links and completion diagnostics.
- Built a separate validated index with exact-text vector reuse and explicit rollback.
- Fixed OCR resume logic: empty/truncated JSON checkpoints are not successful extractions.

## Corpus Audit

Local artifacts:

- `data/11_curated_corpus/irc-v2/chunks.json`
- `data/11_curated_corpus/irc-v2/audit.json`
- `vector_db/BAAI-BGE-M3-irc-v2/`

The new index contains 3,217 chunks from 247 document IDs: 49 student documents
and 198 website documents. The original index has 3,092 chunks and remains intact.

| Category | Chunks | Strategy |
| --- | ---: | --- |
| Law | 255 | Preserve student chunks |
| Sub-decree | 251 | Preserve student chunks |
| Prakas | 783 | Preserve student chunks |
| Guidance | 146 | Preserve student chunks |
| Publication | 885 | Page/section boundaries, bilingual tables, repeated headers |
| Statistics | 305 | Metric groups, reporting columns, units and table notes |
| Public service | 259 | Page-local requirements/checklists; bounded page completion |
| Website law/regulation | 174 | Page/section chunks, separate from preserved student records |
| Home | 47 | Cleaned body text and headings |
| Knowledge | 42 | Article/page prose and headings |
| News | 28 | Cleaned article bodies |
| Insurance institutions | 22 | Category boundaries and structured directory text |
| Social programs | 20 | Cleaned article bodies |

All 247 raw PDF files are accounted for: 49 student originals, 145 mapped website
PDFs, 50 exact duplicates of student PDFs, and 3 visually reviewed unofficial
English translations. Raw files were retained. Three English publication copies
were excluded from indexing in favor of the six Khmer PDFs.

The 145 mapped website PDFs have 778 corresponding cached OCR page records.
**40 records across 7 PDFs contain empty text**, including 36 pages across five
of the six Khmer publications. Two empty pages belong to an excluded English
copy; 38 empty pages concern included documents. The six Khmer publications have
347 physical pages in total, not 347 verified usable extractions. Visual samples
confirmed that at least some empty records correspond to visible text, including
a glossary page, rather than blank paper. Their exact document/page lists are
in `audit.json`. These pages need targeted extraction and review.

The audit also excludes 11 inconsistent tables and 858 unlabelled numeric lines
that cannot safely be interpreted as chart/table facts. The raw text is retained
in the audit; affected pages carry quality flags. These exclusions trade coverage
for avoiding invented associations between numbers and labels.

448 navigation listings, 155 download stubs, 4 empty web bodies and the 3 English
publication copies are excluded. The known `UNSC Resolutions` navigation marker
fell from 658 chunks to zero; this is a specific contamination check, not proof
that all boilerplate has been identified. Events/announcements have no substantive
retained bodies in this cache and are not certified covered categories.

## Retrieval Evaluation

Report: `reports/corpus_validation/hybrid-v2-final.json`.

504 questions: 481 legacy gold prompts, 17 typo variants and 6 targeted source
evidence checks. Both indexes use the same updated retrieval logic. BGE-M3 query
vectors are cached. No generation API is used for this benchmark.

| Measurement | Baseline | Candidate |
| --- | ---: | ---: |
| Expected source, all 504 questions | 493/504 | 491/504 |
| Expected source, 496 retained targets | 485/496 | 491/496 |
| Student exact expected chunk | 392/400 | 393/400 |
| Institutions expected source | 6/10 | 10/10 |
| Statistics expected source | 8/10 | 10/10 |
| Targeted literal source evidence | 6/6 | 6/6 |
| Typo expected source | 17/17 | 17/17 |

Eight legacy website law/regulation questions target navigation pages deliberately
removed from the candidate. They remain visible as failures in the full denominator;
they were not silently relabelled as passes. Five retained-target source misses and
seven student exact-chunk misses also remain. The reinsurance-definition question
lost its expected law source after expansion, although glossary/report alternatives
were retrieved; this is recorded as a regression, not presumed correct.

Script 28 measures selected context before the complete runtime gates, not answer
accuracy. Legacy gold answers include noisy or clipped source dumps and are not
independently human-validated. The targeted fixtures are a small diagnostic set,
not a held-out certification benchmark. A separate script-25 run including its
relevance gate passed 17/17 cases (16/17 without normalization/repair).

## Live Generation Review

The approved limit was ten API requests using one key, with no quota rotation.
The first restricted-network attempt failed DNS resolution before reaching Google.
The network-enabled run attempted eight requests with `gemini-3.6-flash`:

- Six completed source-backed factual answers: 2025 company count, branch count,
  February 2026 premiums, policy count, directory associations and a service fee.
- The broad health-insurance article overview hit `finish_reason=length`.
- The management question timed out; the runner stopped without retrying it.

The first six contained the expected core facts, but the premium answer added an
unnecessary rounded amount and the policy answer had awkward Khmer wording.
Zero numeric flags does not mean perfect wording or verified metric associations.
The run used shared context/prompt helpers, not the full UI or deterministic shortcuts.

Report: `reports/corpus_validation/live-showcase-network-2026-12-06.json`.
One further request tested the concise article-summary prompt with lower Gemini
reasoning effort, but also timed out. The runner stopped before the missing-year
case. There were nine Google request attempts total, seven returned responses
(one truncated), two timeouts, no key rotation and no quota error reported.
No more requests were made. A timed-out request can still have been processed by
the provider and is counted against the approval limit.

Follow-up report: `reports/corpus_validation/live-showcase-followup-2026-12-06.json`.
The revised prompt/provider options passed unit tests but have no successful live
follow-up yet. Do not merge configurations into a single accuracy percentage or
claim that the timeout/truncation problem is resolved.

The request option follows Google's [OpenAI compatibility documentation](https://aistudio.google.com/docs/openai#thinking).
Lower reasoning effort is a bounded configuration change, not a guarantee of
completion. Existing streaming code explicitly marks length-limited answers incomplete.

## Local Verification

85 offline tests pass, including OCR checkpoint validity, table boundaries,
query repair, source-page links, unsupported numbers, streaming failure handling,
feedback and UI component rendering. Ruff lint/format and `git diff --check` pass.
Streamlit's existing iframe API emits deprecation warnings in component tests;
browser interaction was not tested in this no-start run.

The prepared chunk-file hash matches the candidate's recorded build hash.
All 1,435 preserved student records compare equal to the baseline. The active
index pointer selects the candidate on the next start; the original index is
retained for rollback. No `.env` generator configuration was changed: the local
launcher still uses the local model, and the Gemini checks do not switch it.

## Release Gates

1. Recover or explicitly review the 38 empty OCR pages in included documents and
   the 11 quarantined tables. Rebuild a new index version and rerun comparisons.
2. Have a fluent Khmer insurance reviewer approve question/answer/page triples for
   every category, including ambiguous names, comparisons, fees and missing years.
3. Complete live tests on the actual intended generator and streaming path. Local
   SeaLLM results cannot be inferred from these Gemini checks.
4. Check source links, copy, feedback, mobile layout, interruption and concurrent
   requests in the real browser before the demonstration. Unit UI tests are not
   browser acceptance tests; the user's no-start preference was respected.
5. Before public hosting, add authentication, per-user conversation isolation,
   rate limits, secrets rotation, privacy controls, backups and monitoring.

Do not claim that the assistant knows everything on the IRC website or that a
high source-recall score proves factual accuracy. For a controlled demo, prefer
reviewed questions with explicit reporting periods and inspect the linked page.
