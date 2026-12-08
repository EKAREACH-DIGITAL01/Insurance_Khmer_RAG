FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/models/retriever/.cache \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    APP_ENV=production \
    AUTH_MODE=oidc \
    EMBEDDING_LOCAL_FILES_ONLY=true \
    ACTIVE_INDEX_DIR=BAAI-BGE-M3-irc-v3 \
    CHAT_DB_PATH=/app/storage/chat_history.db

WORKDIR /app
RUN groupadd --gid 10001 chatbot && useradd --uid 10001 --gid chatbot --create-home chatbot
COPY requirements.txt .
# Install CPU wheels explicitly to avoid pulling CUDA into a CPU deployment.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.1 torchvision==0.27.1 \
    && pip install -r requirements.txt \
    && pip check
# Pin the embedding snapshot that is already used by this project's index.
ARG EMBEDDING_REVISION=5617a9f61b028005a4858fdac845db406aefb181
ENV EMBEDDING_REVISION=${EMBEDDING_REVISION}
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', revision=os.environ['EMBEDDING_REVISION'])"

COPY --chown=chatbot:chatbot app.py ./
COPY --chown=chatbot:chatbot khmer_rag ./khmer_rag
COPY --chown=chatbot:chatbot assets/ui ./assets/ui
COPY --chown=chatbot:chatbot assets/logo ./assets/logo
COPY --chown=chatbot:chatbot .streamlit/config.toml ./.streamlit/config.toml
COPY --chown=chatbot:chatbot vector_db/BAAI-BGE-M3-irc-v3 ./vector_db/BAAI-BGE-M3-irc-v3
COPY --chown=chatbot:chatbot data/01_source_documents/laws ./data/01_source_documents/laws
COPY --chown=chatbot:chatbot data/01_source_documents/prakas ./data/01_source_documents/prakas
COPY --chown=chatbot:chatbot data/01_source_documents/sub_decrees ./data/01_source_documents/sub_decrees
COPY --chown=chatbot:chatbot data/01_source_documents/guidance ./data/01_source_documents/guidance
COPY --chown=chatbot:chatbot deploy/entrypoint.sh deploy/index-manifest.json ./deploy/
RUN mkdir -p /app/storage /app/static/documents \
    && chown -R chatbot:chatbot /app/storage /app/static \
    && chmod +x /app/deploy/entrypoint.sh
USER chatbot
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8501') + '/_stcore/health', timeout=4)"
ENTRYPOINT ["/app/deploy/entrypoint.sh"]
