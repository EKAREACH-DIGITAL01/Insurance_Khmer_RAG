# Architecture and Debugging

## Runtime Boundaries

`app.py` calls `configure_runtime()` before importing the application. This loads
the environment and configures the model cache before any machine-learning
library is imported. Importing `app` alone does not render a page, open SQLite,
contact a generator, or load a model.

`ui/application.py` initializes session state and routes the page. Diagnostics
read the saved message without loading models or requiring a reachable generator.
The UI resource adapter caches expensive embedding, FAISS, metadata, and BM25
objects. Request-specific values such as the diagnostics message ID are read
on every rerun, not stored in module globals.

The backend does not import Streamlit or command-line scripts. It receives its
client, retriever, indexes, corpus, output queue, and cancellation event through
`run_pipeline_in_thread()`. Source-specific fallback searches receive that same
corpus explicitly.

```mermaid
flowchart TD
    App[app.py] --> UI[ui.application]
    UI --> State[ui.session and storage]
    UI --> Resources[ui.resources]
    UI --> Chat[ui.chat and ui.streaming]
    Chat --> Pipeline[pipeline]
    Pipeline --> Gates[language and policy]
    Pipeline --> Search[retrieval.search]
    Search --> Context[retrieval.context]
    Context --> Evidence[provisions and answers]
    Evidence --> Prompts[generation.prompts]
    Prompts --> Stream[generation.stream]
    Stream --> Queue[phase / token / done / error events]
    Queue --> Chat
```

## Ownership

| Change | Module |
| --- | --- |
| Greeting wording or Khmer tokenization | `language.py` |
| Question scope rules | `policy.py` |
| Retrieval thresholds or model paths | `config.py` |
| Dense/BM25 search and fusion | `retrieval/search.py` |
| Khmer query normalization and spelling repair | `retrieval/query.py` |
| Context size and document selection | `retrieval/context.py` |
| Named-source/year ranking and complete service pages | `retrieval/evidence.py` |
| Exact article/provision answers | `provisions.py` |
| Structured website answer shortcuts | `answers.py` |
| Prompt instructions | `generation/prompts.py` |
| Provider request options and retries | `generation/stream.py` |
| Token counting and model discovery | `generation/client.py` |
| Answer normalization | `text.py` |
| Conservative unsupported-number rejection | `generation/verification.py` |
| Chat layout and action buttons | `ui/` and `assets/ui/` |
| Conversations and evaluation feedback | `storage.py` |
| Category assignment shared with ingestion | `categories.py` |
| Cached corpus cleaning, provenance and page-level chunks | `ingestion/cleaning.py`, `ingestion/chunking.py`, `ingestion/dataset.py` |
| OCR checkpoint completeness | `ingestion/ocr.py` |
| Source-hash-bound OCR review overlays | `ingestion/repairs.py`, `data/ocr_review_plan.json` |
| Maintenance API caps and quota-stop ledger | `api_budget.py` |
| Exact-text embedding reuse and active version selection | `ingestion/indexing.py` |

## Request and State Flow

1. The UI stores a submitted question in session state. Greeting-only messages
   receive the fixed Khmer reply with no sources or diagnostics row.
2. `ui/streaming.py` starts a worker and saves its queue and cancellation event
   in session state so Streamlit reruns can resume consuming it.
3. The pipeline checks language and scope, retrieves candidates, selects source
   context, and resolves a verbatim or structured answer when applicable.
4. Other questions go through the generator. Hosted requests have no automatic
   retries. Local requests may retry only before any text has been emitted;
   HTTP 4xx failures are never retried. The SDK retry layer is disabled. The
   stream closes on completion, error, or cancellation. Empty/disconnected and
   length-limited responses are incomplete, not successful answers.
   The frequency penalty is sent only to local llama-server. Supported Gemini
   thinking models use configurable low reasoning effort by default.
5. The UI consumes `phase`, `token`, `canned_response`, `out_of_domain`, `done`,
   and `error` events. `commit_message()` writes completed state through to SQLite.
   The `done` payload carries the final normalized answer, not just timings.
   A generated number absent from the selected evidence replaces the final
   answer with an insufficient-evidence response and removes its source list.
   This checks numeric presence, not the correctness of its entity, unit or year.
   Raw streamed text can be visible before this final check.
   An automatically truncated or looping answer is replaced with a short Khmer
   incomplete-answer notice and no sources. Explicit user cancellation is separate.
   Hosted output allowance is bounded at 4,096-8,192 tokens, including reasoning
   headroom. Connect/idle-read waits are bounded; the stream also checks a
   180-second elapsed limit between chunks, not a hard wall-clock cancellation
   during a blocking read. These protections do not guarantee provider completion.

The saved message dictionary and queue event payloads retain the existing
schema. Old conversations can be reopened. `static/documents/` still exposes
local legal PDFs through hard links or copies; website sources retain their URLs.
PDF sources carry physical page numbers and open the first cited page using
`#page=N`. Multiple chunks from one document merge their page references.

## Dataset and Index Versions

The original 49 student documents retain their existing chunk objects. Website
documents are rebuilt from cached HTML bodies and Gemini page JSON, preserving
page boundaries and table headers rather than flattening every category into
one character splitter. Incomplete OCR and ambiguous tables are recorded in the
audit and source metadata. Empty cache files do not count as successful OCR.
Numbered publication sections stay attached to same-page child chunks; glossary
entry terms are recorded from the label column, not from incidental mentions in
definitions. Explicit section and glossary requests can boost those matching
retrieved candidates without scanning unrelated corpus text into the context.

Reviewed OCR is an explicit overlay, never an in-place edit of the original
extraction. The review plan pins the input and PDF hashes; the loader verifies
the source and finalized overlay hashes. Include/exclude decisions remain
auditable. Contents pages can be excluded from answer evidence while the raw
page image stays archived. Unreviewed text cannot enter through this path.

The index builder reuses an embedding only when the model and full embedding
text match. New vectors are checkpointed, checked for dimension and normalization,
and written to a separate version directory. Activation validates the artifacts
before atomically replacing `vector_db/active_index.json`; it never starts a server.
Both the app and launcher use that pointer. Restart after activation or rollback.

The measured corpus and unresolved data gaps are documented in
[showcase readiness](showcase-readiness.md).

## Debugging

Run the fast checks from the repository root:

```sh
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

Pipeline failures log the exception class with the responsible module. Set `LOG_LEVEL=DEBUG`
for additional stream cleanup diagnostics. Application log messages do not
deliberately include questions, retrieved documents, or credentials; provider exception text is not exposed in the UI. Inspect infrastructure logs before sharing them.

For a wrong answer, start with the answer's information button. Confirm the
retrieved document, year, page metadata, and raw text before changing the prompt.
FAISS similarity is used for the relevance gate; fused RRF scores have a different
scale and must not be substituted for similarity scores. Both original and
repaired query forms are searched. A weak dense score can proceed when a
structured source is available or keyword evidence has strong coverage of the
meaningful question text and its requested numbers. Diagnostics record this
as `lexical_rescue` and retain the actual dense score.

For missing data, inspect extraction outputs and the chunk metadata, then run
the corpus smoke test. Do not restart OCR merely because generation failed.
For a provider error, inspect the endpoint, model ID, and `generation/stream.py`.
For presentation issues, edit `assets/ui/chat.css` or the relevant UI component.

## Refactor Validation

The refactor preserves the existing data paths, source IDs, models, prompt text,
greeting wording, answer rules, and persistence schema. Changes beyond relocation:

- FAISS padding indices no longer resolve to the last chunk in a small corpus.
- Failed and cancelled generator streams close their connections reliably.
- Source-specific fallback lookup uses the supplied corpus instead of globals.
- Diagnostics can open when the generator is offline.
- Evaluation commands share runtime helpers instead of copied implementations.

Offline tests cover these behaviors with controlled inputs and a temporary SQLite
database. They do not measure generation quality, execute JavaScript in a browser,
or replace a model-backed retrieval evaluation.

## Remaining Limitations

`answers.py` still has narrow rules tied to particular source documents. Company
counts now come from the retrieved paragraph with its reporting year; the
hardcoded biography was removed so it goes through grounded generation.
Policy tables validate column years and requested periods, and premium totals
are not reused for questions about specific insurance types. These rules are
not a general parser for every table or annual report. Prompt instructions
improve grounding but cannot certify every generated statement.

Spelling repair uses a small insurance vocabulary and conservative edit limits.
It is not a general Khmer spell checker. New aliases need tests for both repaired
queries and correct phrases that must remain unchanged. Corpus text is not
rewritten by the query repair layer.

Some presentation helpers still target Streamlit's browser DOM through static scripts in `st.iframe`. The pinned Streamlit version keeps current behavior;
upgrade it with browser interaction checks for copy, scrolling, and resizing.

The numbered data and research scripts retain their command interfaces. They
are not all import-safe libraries. Experiment-specific model launchers, output
budgets, and historical reports remain separate from the live pipeline.

The BM25 cache assumes the corpus is unchanged during a server process. After
rebuilding the index, restart the application to reload matching metadata and
rankers. OIDC identity gates all UI access in production. Every history operation is scoped
to the issuer/subject owner. SQLite provides persistent rolling request limits;
process-wide worker admission bounds model concurrency. See [production operations](production.md).
