# Data and Evaluation Commands

Run these commands from the project root using the project's Python environment.
Numbered filenames are retained so the student's workflow and existing command
history continue to work. These commands may write datasets, reports, or indexes;
they are separate from the offline tests under `tests/`.

| Stage | Commands | Outputs |
| --- | --- | --- |
| IRC collection | `00_scrape_irc_website.py` | Website cache and source metadata |
| Website PDF OCR | `00c_extract_irc_pdf_text_gemini.py` | Gemini text and extraction progress |
| Original PDF processing | `01_convert_pdf_to_png.py` through `05_clean_documents.py` | Page images, extracted and cleaned documents |
| Category-aware chunking | `06_chunk_documents.py`, `07_merge_chunked_documents.py` | Chunk records and merged corpus |
| Embeddings | `08_generate_embeddings.py` | Model-specific FAISS indexes and metadata |
| Retriever comparisons | `09_compare_embedding_models.py`, `10_compare_retrieval_modes.py` | Comparison reports |
| Human golden-question review | `11_human_golden_question_evaluation.py`, `12_human_golden_question_evaluation_report.py` | Human review database and report |
| Generator evaluation | `13_generate_model_answers.py` through `16_evaluate_safety_gates.py` | Generated answers, judge input, model and safety reports |
| Dataset documentation | `17_generate_data_card.py` | Data card |
| Feedback export | `18_export_chat_feedback.py` | Saved answer reactions |
| Corpus smoke test | `19_rag_smoke_tests.py` | Retrieval and source coverage checks |
| Source organization | `20_reclassify_website_categories.py`, `21_arrange_irc_raw_sources.py` | Category assignments and raw asset layout |
| Quality audit | `22_rag_quality_audit.py` | Corpus quality report |
| Legacy incremental embeddings | `23_rebuild_bge_incremental.py` | Historical workflow; prefer script 27 for content-checked reuse |
| Website golden questions | `24_prepare_website_gold_questions.py` | Website-category evaluation questions |
| Khmer query regression | `25_evaluate_query_robustness.py` | Original/repaired-query source recall, optionally with the relevance gate |
| Curated corpus preparation | `26_prepare_corpus.py` | Versioned page-aware chunks and extraction audit |
| Curated index build/activation | `27_build_curated_index.py` | Resumable exact-text vector reuse and validated active pointer |
| Comparative retrieval evaluation | `28_evaluate_corpus.py` | Baseline/candidate source recall and targeted evidence checks |
| Opt-in live answer evaluation | `29_evaluate_live_showcase.py` | At most 10 calls, one key, no retries, source/answer records |
| Targeted OCR repair candidates | `30_repair_ocr_pages.py` | Audited pages only, shared request ledger, stop on quota |
| Offline OCR review finalization | `31_finalize_ocr_review.py` | Hash-bound corrections and reviewed page overlays |

Category definitions live in `khmer_rag/categories.py`; the old helper import is
a compatibility wrapper. Evaluation commands 10, 13, 16, and 19 import shared
runtime helpers. Their old report files remain historical results, not evidence
that the current corpus and generation settings have been reevaluated.

## Versioned Website Corpus

These preparation commands use local cached data and models. They do not run
OCR, call the answer API, change the original 49 student documents, or start
the chatbot. Choose a new version name for each later rebuild:

```sh
python scripts/31_finalize_ocr_review.py \
  --plan data/ocr_review_plan.json --audit data/11_curated_corpus/irc-v2/audit.json \
  --output data/12_ocr_repairs/irc-v3-reviewed
python scripts/26_prepare_corpus.py --output data/11_curated_corpus/irc-next \
  --repairs data/12_ocr_repairs/irc-v3-reviewed
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/27_build_curated_index.py \
  --chunks data/11_curated_corpus/irc-next/chunks.json \
  --baseline vector_db/BAAI-BGE-M3-irc-v3 \
  --output vector_db/BAAI-BGE-M3-irc-next
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/28_evaluate_corpus.py \
  --baseline vector_db/BAAI-BGE-M3-irc-v3 \
  --candidate vector_db/BAAI-BGE-M3-irc-next \
  --output reports/corpus_validation/hybrid-next.json
```

Review `audit.json` before activation: existing page files can have empty text,
tables can be excluded for ambiguous columns, and navigation targets are not
substantive evidence. Script 28 measures selected-context retrieval, not factual
answer accuracy or the complete runtime scope/relevance gates. Run script 25
with `--dense --index-dir ...` separately for its small gated regression suite.
Use `--cases tests/fixtures/ocr_repair_evidence_cases.json` in script 28 for the
separate page-specific repair checks. These fixtures do not replace the 504-case
comparison. The four repair checks were designed after reviewing the repairs;
they are diagnostic regressions, not held-out accuracy measurements.

After review, activate without starting the chatbot:

```sh
python scripts/27_build_curated_index.py \
  --output vector_db/BAAI-BGE-M3-irc-next --activate
```

Rollback uses the same command with `--output vector_db/BAAI-BGE-M3-irc-v2`.
An existing server must be restarted to load either version. The builder refuses
to overwrite the baseline or a currently active index. The versioned corpus,
index caches, active pointer and local reports are ignored by Git; transfer
reviewed artifacts separately when deploying to another machine.

## Live Answer Checks

Only run this with approval for API usage. It sends the questions and retrieved
source excerpts to Google using one configured key. It stops on the first error,
including quota errors, and refuses to overwrite an existing report. Each
approved run has a persistent shared ledger: every attempt, including a timeout,
consumes one request. Reusing the ledger preserves the total cap across invocations.

```sh
python scripts/29_evaluate_live_showcase.py \
  --index-dir vector_db/BAAI-BGE-M3-irc-v3 \
  --output reports/corpus_validation/new-approved-live-run.json \
  --budget reports/corpus_validation/new-approved-budget.json --total-cap 10 \
  --model YOUR_CONFIGURED_GEMINI_MODEL --max-calls 10 --allow-api
```

Use repeated `--case CASE_ID` arguments to test a smaller subset. This script
uses shared retrieval, prompt, streaming and provider-limit helpers but bypasses the UI, deterministic
shortcuts and runtime gates. Inspect answer completeness, Khmer wording, years,
units and passage-level support manually; a numeric check is not full verification.

## OCR Recovery

Prefer script 30 for targeted repair. It reads only included empty pages and
inconsistent tables from an audit, writes pending candidates separately, and
never replaces original OCR. Use the same approved `--budget` and `--total-cap`
as the live evaluator if they belong to the same approved run. It has no key
rotation or automatic API retries. A quota error permanently stops that ledger;
do not clear it, change keys, or create a replacement run without fresh approval.
The 2026-12-06 repair ledger stopped after 48 of 60 requests on HTTP 429. The
separately approved 2026-12-07 follow-up also stopped on HTTP 429 after 2 of 30
requests. Both are closed to further API calls.

New text is not automatically trusted. Review it against the source image, add
explicit decisions/corrections to `data/ocr_review_plan.json`, and pin both the
input JSON and source PDF SHA-256. Script 31 creates reviewed overlays and a
hash-bound manifest; script 26 accepts them only with `--repairs`. Manual image
transcriptions are identified as such, not represented as Gemini results. These
are AI-assisted checks, not approval by a fluent Khmer insurance reviewer.
Script 30 also accepts `--thinking-level LOW|MEDIUM|HIGH` and records the choice;
support depends on the selected model. See Google's
[thinking controls](https://ai.google.dev/gemini-api/docs/thinking).
Unreviewed candidates and original images stay on disk. Existing candidate files
are not overwritten; use a new output directory for an approved re-extraction.

Script 00c now resumes empty or truncated page checkpoints instead of silently
skipping them. It saves only normally finished, non-empty page results. A truly
blank page requires explicit review before setting `blank_reviewed` in its cache.
Do not delete the original PDFs or completed page records to retry failed pages.
The legacy OCR runner still has multi-key/bulk options: do not use those to evade
quotas, and do not start it without a separately agreed extraction request budget.
