#!/bin/sh
set -eu
umask 077
cd /app
python -m khmer_rag.preflight --models
exec python -m streamlit run app.py \
  --server.address=0.0.0.0 \
  --server.port="${PORT:-8501}" \
  --server.headless=true
