"""Persistent request caps for sequential, explicitly approved maintenance runs."""

import hashlib
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from khmer_rag.ingestion.dataset import read_json, write_json


def gemini_key():
    value = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEYS", "")
    )
    key = next((part.strip() for part in value.split(",") if part.strip()), "")
    if not key:
        raise ValueError("No Gemini key configured")
    return key


def api_error_details(exc):
    """Keep allowlisted quota diagnostics, never messages, URLs or credentials.

    The native Google and OpenAI-compatible clients expose different error
    envelopes. Neither the exception string nor the complete body is safe to log.
    """
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        status = None
    result = {"http_status": status}
    body = getattr(exc, "body", None) or getattr(exc, "details", None)
    if isinstance(body, list) and len(body) == 1:
        body = body[0]
    if not isinstance(body, dict):
        return result
    error = body.get("error", body)
    if not isinstance(error, dict):
        return result
    if error.get("status") in {
        "RESOURCE_EXHAUSTED",
        "INVALID_ARGUMENT",
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "NOT_FOUND",
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
        "INTERNAL",
    }:
        result["provider_status"] = error["status"]
    details = error.get("details", [])
    if not isinstance(details, list):
        return result
    violations = []
    for detail in details:
        if not isinstance(detail, dict):
            continue
        if detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
            delay = detail.get("retryDelay", "")
            if isinstance(delay, str) and re.fullmatch(r"\d{1,7}(?:\.\d{1,9})?s", delay):
                result["retry_delay_seconds"] = float(delay[:-1])
        if detail.get("@type") != "type.googleapis.com/google.rpc.QuotaFailure":
            continue
        entries = detail.get("violations", [])
        if not isinstance(entries, list):
            continue
        for entry in entries[:20]:
            if not isinstance(entry, dict):
                continue
            safe = {}
            metric = entry.get("quotaMetric", "")
            if isinstance(metric, str) and re.fullmatch(
                r"generativelanguage\.googleapis\.com/[a-z0-9_]{1,100}", metric
            ):
                safe["metric"] = metric
            quota_id = entry.get("quotaId", "")
            if isinstance(quota_id, str) and re.fullmatch(
                r"(?:Generate|Embed|Batch)[A-Za-z0-9_-]{1,110}", quota_id
            ):
                safe["id"] = quota_id
            value = entry.get("quotaValue")
            if isinstance(value, (int, str)) and not isinstance(value, bool):
                if re.fullmatch(r"\d{1,16}", str(value)):
                    safe["limit"] = int(value)
            if safe:
                violations.append(safe)
    if violations:
        result["quota_violations"] = violations
    return result


class RequestPacer:
    """Space sequential request starts; this does not retry failed requests."""

    def __init__(self, interval):
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("Request interval must be finite and non-negative")
        self.interval = interval
        self.next_start = 0.0

    def wait(self):
        delay = self.next_start - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.next_start = time.monotonic() + self.interval


class RequestBudget:
    """Checkpoint attempts before sending; failed requests still consume the cap.

    Run maintenance commands sequentially with the same ledger. No key rotation,
    automatic cap increases or retry after a recorded quota error is allowed.
    """

    def __init__(self, path, key, limit):
        self.path = Path(path)
        fingerprint = hashlib.sha256(key.encode()).hexdigest()
        self.data = (
            read_json(self.path)
            if self.path.exists()
            else {
                "limit": limit,
                "key_fingerprint": fingerprint,
                "quota_stopped": False,
                "attempts": [],
            }
        )
        if self.data["limit"] != limit or self.data["key_fingerprint"] != fingerprint:
            raise ValueError("The approved budget and key cannot change within a run")

    def save(self):
        pending = self.path.with_suffix(".pending.json")
        write_json(pending, self.data)
        os.replace(pending, self.path)

    def reserve(self, purpose):
        if self.data["quota_stopped"]:
            raise ValueError("Run stopped on quota; no further requests are permitted")
        if len(self.data["attempts"]) >= self.data["limit"]:
            raise ValueError("Approved request cap reached")
        self.data["attempts"].append(
            {
                "purpose": purpose,
                "status": "attempted",
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        self.save()

    def finish(self, status, http_status=None):
        self.data["attempts"][-1].update(status=status, http_status=http_status)
        if http_status == 429:
            self.data["quota_stopped"] = True
        self.save()

    def fail(self, exc):
        diagnostics = api_error_details(exc)
        self.data["attempts"][-1]["diagnostics"] = diagnostics
        self.finish(type(exc).__name__, diagnostics["http_status"])
        return diagnostics
