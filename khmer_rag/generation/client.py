"""Generator discovery, token counting, and output limits."""

import httpx
import requests
from openai import OpenAI

from khmer_rag.config import (
    DEMO_OUTPUT_HARD_CAP,
    GEN_TOKEN_HEADROOM,
    GENERATOR_MODEL,
    LLAMA_SERVER_ROOT,
    LLAMA_SERVER_URL,
    MAX_TOKENS_FLOOR,
    PROMPT_TOKEN_MARGIN,
    SERVER_CTX_SIZE,
    SERVER_OUTPUT_HARD_CAP,
    USES_LOCAL_LLAMA_SERVER,
    env_value,
)


def create_generator_client(*, base_url, api_key):
    """One retry layer only, with bounded connection and idle-read waits."""
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        max_retries=0,
        timeout=httpx.Timeout(90.0, connect=10.0, write=30.0, pool=10.0),
    )


def count_tokens(text):
    """Real token count via llama-server's native /tokenize endpoint (not an
    estimate -- character-based heuristics are especially wrong for Khmer).
    Returns None if the server doesn't support it / is unreachable."""
    tokenize_url = env_value("GENERATOR_TOKENIZE_URL")
    if not tokenize_url and not USES_LOCAL_LLAMA_SERVER:
        return None
    tokenize_url = tokenize_url or f"{LLAMA_SERVER_ROOT}/tokenize"
    try:
        resp = requests.post(tokenize_url, json={"content": text}, timeout=10)
        resp.raise_for_status()
        tokens = resp.json().get("tokens", [])
        return len(tokens)
    except Exception:
        return None


def choose_max_tokens_live(context_results, prompt_tokens=None, *, local=None):
    """Per-query output cap for production (no expected answer available).

    Multi-section answers can span more than one chunk. Hosted reasoning models
    also charge thinking against the output cap; give them a separate bounded
    allowance, without increasing the local server's context window."""
    local = USES_LOCAL_LLAMA_SERVER if local is None else local
    chunk_tokens = []
    for _score, chunk in context_results:
        t = count_tokens(chunk.get("text") or "") if local else None
        if not t:
            text = chunk.get("text") or ""
            khmer_chars = sum("\u1780" <= char <= "\u17ff" for char in text)
            t = int(khmer_chars * 1.5 + (len(text) - khmer_chars) / 3)
        chunk_tokens.append(t)

    base = sum(sorted(chunk_tokens, reverse=True)[:2])
    if not local:
        return max(4096, min(int(base * GEN_TOKEN_HEADROOM) + 2048, 8192))
    if not base:
        max_tokens = MAX_TOKENS_FLOOR
    else:
        want = int(base * GEN_TOKEN_HEADROOM)
        max_tokens = max(MAX_TOKENS_FLOOR, min(want, SERVER_OUTPUT_HARD_CAP))

    if prompt_tokens:
        room = SERVER_CTX_SIZE - prompt_tokens - PROMPT_TOKEN_MARGIN
        if room <= 0:
            raise ValueError("Retrieved context exceeds the generator context window.")
        max_tokens = min(max_tokens, room)

    return min(max_tokens, DEMO_OUTPUT_HARD_CAP)


def get_loaded_model():
    if GENERATOR_MODEL:
        return GENERATOR_MODEL
    try:
        response = requests.get(f"{LLAMA_SERVER_URL}/models", timeout=5)
        response.raise_for_status()
        data = response.json()
        return data["data"][0]["id"]
    except Exception:
        return "No Model Loaded"
