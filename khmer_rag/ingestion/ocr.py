"""Checks for resumable OCR checkpoints, independent of any provider SDK."""


def cached_page_complete(page):
    """An existing JSON file is not proof that OCR returned usable text."""
    if page.get("blank_reviewed") is True:
        return True
    reason = str(page.get("finish_reason") or "STOP").rsplit(".", 1)[-1].upper()
    return reason == "STOP" and bool((page.get("raw_text") or "").strip())


def completed_response_reason(response):
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return "NO_CANDIDATE"
    reason = getattr(candidates[0], "finish_reason", None)
    return str(getattr(reason, "value", reason) or "UNKNOWN").rsplit(".", 1)[-1].upper()


def validate_batch(extracted, batch):
    """Accept exactly the requested pages, with explicit quality flags."""
    pages = extracted.get("pages") if isinstance(extracted, dict) else None
    if not isinstance(pages, list):
        raise ValueError("Missing OCR pages array")
    for page in pages:
        if (
            not isinstance(page, dict)
            or not isinstance(page.get("document_id"), str)
            or type(page.get("page")) is not int
            or page["page"] < 1
            or not isinstance(page.get("raw_text"), str)
            or type(page.get("blank")) is not bool
            or type(page.get("unreadable")) is not bool
        ):
            raise ValueError("Malformed OCR page or missing quality flags")
        if page["blank"] and page["raw_text"].strip():
            raise ValueError("Blank OCR page also contains text")
    expected = {(doc_id, page) for doc_id, page, _, _ in batch}
    actual = [(p["document_id"], p["page"]) for p in pages]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Missing, duplicate or unexpected OCR pages")
    return {(p["document_id"], p["page"]): p for p in pages}
