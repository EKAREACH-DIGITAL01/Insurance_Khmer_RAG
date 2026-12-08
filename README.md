# Khmer Insurance Assistant

A Khmer RAG chatbot for Cambodian insurance information, built on the student's
49 legal PDFs and an expanded Insurance Regulator of Cambodia website corpus.
It uses BGE-M3 embeddings, FAISS and BM25 retrieval, and a local llama-server or
an OpenAI-compatible generator endpoint.

## Production deployment

The repository includes a non-root Docker image, OIDC sign-in, per-user history,
persistent SQLite storage, request limits, startup validation and CI checks.
Follow [the deployment guide](docs/production.md) for credentials, HTTPS,
backups, monitoring and release acceptance. The software can be configured for a
single-instance deployment; public launch still requires live-provider/OIDC tests
and Khmer corpus review. No production credentials are included.

## Run Locally

Use Python 3.12 and the existing project environment:

```sh
source .venv/bin/activate
python start_chatbot.py
```

The launcher checks the local models and index, starts llama-server, and opens
the Streamlit application. With a generator already running:

```sh
streamlit run app.py
```

For a fresh checkout, create a virtual environment and install
`requirements.txt`. Run `python install_models.py` to install the required
local models. `vector_db/active_index.json` selects the versioned index; without
that pointer the app uses the shipped `vector_db/BAAI-BGE-M3-irc-v3/`.
`ACTIVE_INDEX_DIR` overrides the pointer for reproducible deployments. The embedding model must
match the model recorded in `embedding_model_info.json`.

## Project Layout

```text
app.py                    Streamlit entry point
start_chatbot.py          Local model/server launcher
install_models.py        Model installation
khmer_rag/
  bootstrap.py           Environment and logging setup
  config.py              Runtime settings and project paths
  language.py            Khmer greetings and tokenization
  policy.py              Scope checks
  text.py                Source and answer text cleanup
  answers.py             Source-specific website answer rules
  provisions.py          Verbatim legal provision lookup
  pipeline.py            Retrieval-to-answer orchestration
  storage.py             SQLite conversations and feedback
  categories.py          Shared IRC category definitions
  sources.py             Document IDs and source labels
  ingestion/             Audited cleaning, structure-aware chunks, versioned indexes
  retrieval/             Search, ranking, and context selection
  generation/            Prompts, token limits, and streaming client
  ui/                    Streamlit pages, session state, and resource caches
assets/ui/               CSS and browser scripts
scripts/                 Numbered data and evaluation commands
tests/                   Offline regression tests
data/                    Source documents and processing outputs
vector_db/               Generated retrieval indexes
reports/                 Recorded evaluation results
docs/                    Architecture, research, and operations notes
```

`history.py` and `scripts/irc_website_categories.py` preserve the old import
paths. New code imports `khmer_rag.storage` and `khmer_rag.categories` directly.
The existing data folders, script names, SQLite schema, and model paths remain
compatible with the student's workflow.

## Configuration

Settings live in `khmer_rag/config.py`. The app loads `.env` at startup; it is
not committed. Environment variables take precedence over `.env` values.

| Setting | Purpose |
| --- | --- |
| `GENERATOR_BASE_URL` | OpenAI-compatible endpoint; local default is `http://localhost:8080/v1` |
| `GENERATOR_MODEL` | Model ID served by that endpoint |
| `GENERATOR_API_KEY` | Hosted generator credential |
| `GEMINI_REASONING_EFFORT` | `low` (default), `medium`, or `high` for supported Gemini thinking models |
| `EMBEDDING_LOCAL_FILES_ONLY` | Require embeddings to load from the local cache |
| `HF_HOME` | Optional model cache location |
| `LOG_LEVEL` | Console logging level, normally `INFO` |

Hosted deployments should set the model ID explicitly. Gemini credentials used
for PDF extraction are separate from the chat generator configuration. The
runtime also accepts the existing Gemini and OpenAI environment aliases.

## Development Checks

The fast tests use fake generators and temporary databases. They do not start
the chatbot server, call external APIs, download models, or alter your corpus.

```sh
python -m pip install -r requirements-test.txt -r requirements-dev.txt
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

Tests cover module boundaries, Khmer greetings, exact provision lookup,
retrieval ranking, queue events, streaming cancellation, provider options,
feedback persistence, and Streamlit rendering. CI runs the same fast checks and builds/validates the Linux production container.

For a model-backed corpus check, run this separately with BGE-M3 installed:

```sh
python scripts/19_rag_smoke_tests.py
python scripts/25_evaluate_query_robustness.py --dense
```

See [architecture and debugging](docs/architecture.md) for the request flow,
module ownership, troubleshooting, and known limitations. See the
[script guide](scripts/README.md) for dataset and evaluation commands.

## Evaluation Status

The latest local corpus and retrieval assessment is in
[showcase readiness](docs/showcase-readiness.md). It records the preserved
student dataset, category-aware website chunks, empty OCR pages, comparative
retrieval results, targeted OCR repairs, quota status and the bounded live Gemini test. This is a showcase candidate,
not a certification of complete website coverage or production accuracy.

The original experiments are preserved in `reports/` and the
[experiment guide](docs/experiment-guide.md). Those scores describe their
recorded corpus, models, and configuration; they are not new quality measurements
for this refactor. Evaluation commands now import shared runtime helpers, but
their model comparisons and gold-answer token budgets remain experiment-specific.

Code restructuring does not certify factual accuracy. Corpus coverage, OCR
quality, year-specific statistics, and generated answers still require evaluation
against verified source documents.

## Khmer Questions and Source Accuracy

The query layer normalizes invisible separators, Khmer spacing, and digit
scripts. It repairs common insurance spelling mistakes and small internal
edits in a restricted domain vocabulary. Original and repaired forms are both
searched; the original message is preserved in chat. It does not attempt a
general Khmer spell checker or guess people/company names.

Keyword search runs before the relevance gate. Strong topic matches can rescue
a weak dense match, but RRF scores are never treated as cosine confidence.
Diagnostics record the search forms and whether keyword evidence rescued a query.

Structured statistics answers read figures from source text and respect the
requested year and insurance type. Other questions use source-grounding rules
covering entities, units, dates, conflicting evidence, and missing information.
Output limits accommodate Khmer text on hosted providers; truncated responses
are replaced with an incomplete-answer notice instead of saved as finished answers.
Hosted requests have no automatic retries. Query-only changes do not require OCR or a FAISS rebuild.
The new source-aware corpus has its own rebuilt index. Restart an existing app
after switching index versions so FAISS, metadata and BM25 reload together.

The query regression command uses the existing corpus and cached embeddings.
It never starts the chatbot or calls a generation API. See
[the validation record](docs/khmer-query-validation.md) for measured scope and limitations.

## Dataset Updates

Use scripts 26-28 to prepare, build and compare a new version before activating
it. Existing Gemini page text and exact-content embeddings are reused; the
student's 49 documents are not re-extracted. See the
[versioned workflow](scripts/README.md#versioned-website-corpus) for commands and
rollback. Raw documents, generated indexes, local audit reports, credentials
and chat history are not automatically published to GitHub.
