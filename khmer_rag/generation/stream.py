"""Generator requests, cancellation, and retries before the first output."""

import logging
import time
from collections.abc import Iterator
from threading import Event

from openai import OpenAI

from khmer_rag.config import (
    GEN_FREQUENCY_PENALTY,
    GEN_MAX_RETRIES,
    GEN_RETRY_BACKOFF,
    USES_LOCAL_LLAMA_SERVER,
    env_value,
)

logger = logging.getLogger(__name__)


class GenerationIncompleteError(RuntimeError):
    """No confirmed complete answer was received from the provider."""


class GenerationTruncatedError(GenerationIncompleteError):
    """The provider stopped at its output limit, not a complete answer."""


def provider_options(model, *, local=False):
    """Keep provider-only options out of other compatible API requests."""
    if local:
        return {"frequency_penalty": GEN_FREQUENCY_PENALTY}
    if model.lower().startswith(("gemini-2.5-", "gemini-3", "gemini-4")):
        effort = env_value("GEMINI_REASONING_EFFORT", default="low").lower()
        if effort not in {"low", "medium", "high"}:
            raise ValueError("GEMINI_REASONING_EFFORT must be low, medium or high")
        return {"reasoning_effort": effort}
    return {}


def stream_answer(
    client: OpenAI,
    model: str,
    prompt: str,
    max_tokens: int,
    stop_event: Event,
    *,
    local: bool | None = None,
) -> Iterator[str]:
    """Yield text deltas; never restart an answer the user has already seen."""
    request = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    local = USES_LOCAL_LLAMA_SERVER if local is None else local
    request.update(provider_options(model, local=local))

    emitted = False
    attempts = GEN_MAX_RETRIES if local else 1
    deadline = time.monotonic() + 180
    for attempt in range(1, attempts + 1):
        if stop_event.is_set():
            return
        response = None
        finish_reason = None
        try:
            response = client.chat.completions.create(**request)
            for chunk in response:
                if stop_event.is_set():
                    return
                if time.monotonic() >= deadline:
                    raise GenerationIncompleteError("The answer exceeded its time limit.")
                if not getattr(chunk, "choices", None):
                    continue
                delta = getattr(chunk.choices[0], "delta", None)
                content = getattr(delta, "content", None)
                if content:
                    emitted = True
                    yield content
                finish_reason = getattr(chunk.choices[0], "finish_reason", None) or finish_reason
                if finish_reason == "length":
                    raise GenerationTruncatedError("The generator reached its output limit.")
            if not emitted or finish_reason != "stop":
                raise GenerationIncompleteError("The provider did not confirm a complete answer.")
            return
        except GenerationIncompleteError:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if emitted or attempt == attempts or (status is not None and 400 <= status < 500):
                raise
            logger.warning("Generator request failed before output; retry %s/%s", attempt, attempts)
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    logger.debug("Failed to close generator stream", exc_info=True)
        if stop_event.wait(GEN_RETRY_BACKOFF):
            return
