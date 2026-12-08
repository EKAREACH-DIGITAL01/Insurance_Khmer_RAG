# Production deployment

The supported deployment is **one Streamlit process in one Docker container**,
behind an HTTPS reverse proxy, using OIDC sign-in and a persistent local SQLite
volume. Do not run multiple replicas: worker admission is process-wide and SQLite
WAL requires a local filesystem. A shared PostgreSQL store and distributed request
limits are prerequisites for horizontal scaling.

The repository includes the curated V3 index and 49 original legal PDFs. Website
PDF citations link to their public IRC locations. The application serves the legal
PDFs publicly at `/app/static/documents/`; never place confidential documents in
these directories. Chats, diagnostic records and feedback require their owner's
sign-in. Existing local history remains owned by `local` and is inaccessible in
production; it is not assigned to the first person who logs in.

## Configure and launch

1. Provision a Linux Docker host with at least 6 GB available RAM and sufficient
   disk space for the image, model cache, history and backups. The Compose memory
   limit is 6 GB; load-test on the actual host before increasing concurrency.
2. Copy `.env.example` to `.env.production`. Set the actual generator endpoint,
   model ID and API key. The generator must implement OpenAI-compatible chat
   completions with streaming. No provider credential is included in Git.
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`. Register an
   OIDC application, set its client credentials and HTTPS callback, and generate
   a random cookie secret with `python -c 'import secrets; print(secrets.token_urlsafe(48))'`.
   Restrict both secret files to the deployment operator; the container UID 10001
   needs read access to the mounted `secrets.toml` (for example with a filesystem
   ACL or by setting its group to 10001 and mode 0640). Never commit either file.
4. Restrict sign-ins at your identity provider, or set `AUTH_ALLOWED_EMAILS` to a
   comma-separated allowlist. The latter requires a boolean `email_verified=true`
   claim. Empty means all accounts accepted by the configured OIDC application.
   OIDC must supply `iss`, `sub` and `exp`; expired sessions must sign in again.
5. Run `docker compose --env-file .env.production config --quiet`, then
   `docker compose --env-file .env.production up --build -d`.
6. Put an HTTPS proxy in front of `127.0.0.1:8501` and preserve WebSocket upgrades.
   `deploy/Caddyfile.example` provides a host-based Caddy configuration. Set the
   same domain in the provider and Streamlit callback URL. Port 8501 is bound only
   to loopback. For Railway, use the Dockerfile, set the same environment values,
   mount persistent storage at `/app/storage`, and provide the secrets file at
   `/app/.streamlit/secrets.toml`. Railway's `PORT` is supported.
7. Check `docker compose logs --tail=100 chatbot` and `docker compose ps`.
   The entrypoint checks configuration, release artifact hashes, index consistency, database directory
   access and the cached embedding model before starting Streamlit. The health
   probe at `/_stcore/health` measures server liveness, not provider availability.
8. Run `docker compose exec chatbot python -m khmer_rag.preflight --provider` to
   check the endpoint's model listing without inference. Some compatible endpoints
   do not list models; in that case validate the configured ID through a bounded
   real chat test. Complete the acceptance checks below on the actual host.

The image runs as UID/GID 10001, drops capabilities in Compose, uses bounded logs,
and installs CPU-only Torch. The BGE-M3 model revision is pinned in the image and
index metadata. It loads offline at runtime. `ACTIVE_INDEX_DIR` explicitly selects
V3 in Docker; locally it overrides `vector_db/active_index.json`, then the V3
fallback applies. Restart after index or model changes: the model, dense index,
metadata and BM25 ranker are process caches.

## Limits and privacy

Defaults: 2,000 characters per question, five submissions per rolling minute,
100 per user per rolling day, 1,000 across the deployment per rolling day, and two
concurrent workers. Admission counts failed, cancelled and greeting submissions.
The SQLite request ledger survives reconnects and restarts; entries older than
24 hours are removed during admission. Limits are counts, not a provider spending
cap: configure a separate spend cap with the provider.

The worker deadline is 240 seconds. It tells generation to stop and returns a
controlled timeout. Native model calls or a blocked network read cannot be killed
safely by Python; a timed-out worker keeps its concurrency slot until it exits.
Provider HTTP connect/read timeouts are bounded; hosted inference is never retried
automatically. The UI does not display raw provider exception text. Server logs
record exception classes without question text or response bodies. HTTP libraries
may still log endpoint paths; do not put credentials in endpoint URLs.

Questions and retrieved excerpts are sent to the configured generator. Chats,
answers, citations, diagnostics and feedback are stored in the persistent volume.
Users can delete their conversations; deletion cascades to messages and feedback.
Backups retain deleted data until the operator removes those backups. Establish
and communicate your retention policy before onboarding real users. Protect the
volume and backups with host access controls and disk encryption.

## Backup, restore and rollback

Create a transactionally consistent backup, including WAL data:

```sh
docker compose exec chatbot python -m khmer_rag.maintenance /app/storage/backups/history-2026-12-08.db
docker compose cp chatbot:/app/storage/backups/history-2026-12-08.db ./backups/history-2026-12-08.db
```

Use a unique dated destination; backups never overwrite a file. Transfer backups
to restricted storage outside the host and test restoration regularly. A raw copy
of a running SQLite database can miss committed WAL transactions.

To restore: stop the container, retain the old database and both `-wal`/`-shm`
sidecars under a separate recovery directory, place the verified backup at the
configured database path, assign UID/GID 10001 and mode 0600, then start and check
two independent accounts. Never restore a database beneath a running process.
The startup migration adds an owner column without modifying old payloads.

Tag and retain the last verified image before each release. Roll back the image
and its bundled index together, keeping the same persistent volume. If a schema
migration is incompatible with an older image, restore its matching backup while
the service is stopped. Never delete the named volume with `down --volumes`
unless permanent history deletion is intended.

## Release verification (2026-12-08)

- 127 offline tests, Ruff lint/format, dependency consistency and whitespace checks.
- Local cached BGE-M3 encodes correctly against 3,264 V3 vectors of dimension 1,024;
  index counts, unique chunk IDs and vector normalization are checked.
- 504 retrieval cases: 491 expected sources, 393/400 exact student chunks,
  6/6 literal-evidence checks. Eight legacy targets are excluded navigation pages;
  five available-source misses remain. This is retrieval evaluation, not answer
  accuracy. Full results: `reports/production_readiness/retrieval-2026-12-08.json`.
- Khmer typo regression: 17/17 with query repair; 16/17 original-only.
- Browser acceptance passed greeting, streaming with real retrieval, source links,
  copy, feedback, diagnostics and reopening saved history using a local test provider
  and temporary history. This cannot certify actual provider output or OIDC callbacks.
  Copy handlers now survive Streamlit reruns; retired iframe APIs were replaced.
- The GitHub workflow runs offline tests and builds/tests the Linux container.
  The local Docker CLI is installed, but its daemon/application is unavailable.
  A local container build was therefore not completed.

Before public launch, configure and test real OIDC callbacks, then verify two
accounts cannot read/change each other's history or diagnostics. Test actual
provider streaming, cancellation, quotas, source downloads, copy, feedback,
restart persistence, backup restoration, HTTPS and a narrow-screen browser.
Measure latency and memory at the configured concurrency before admitting users.

Corpus acceptance remains a separate release gate: 21 OCR pages are unresolved,
and the reviewed overlays are AI-assisted rather than human-certified Khmer.
A fluent Khmer insurance reviewer must approve representative source/answer/page
triples and confirm that known gaps are acceptable for the intended audience.
See `docs/showcase-readiness.md` for the exact limitations. Passing software tests
or a container build does not resolve those source-accuracy requirements.
