"""Hash-bound, explicitly reviewed page overlays; original OCR stays immutable."""

import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reviewed_pages(directory, document_id, source_pdf):
    if directory is None:
        return {}
    directory = Path(directory)
    manifest = json.loads((directory / "review.json").read_text(encoding="utf-8"))
    entries = [e for e in manifest["pages"] if e["document_id"] == document_id]
    if not entries:
        return {}
    source_hash = sha256(source_pdf)
    result = {}
    for entry in entries:
        page = entry["page"]
        path = directory / document_id / f"page_{page:04d}.json"
        if entry["decision"] not in {"include", "exclude_navigation", "exclude_blank"}:
            raise ValueError("Unreviewed OCR cannot enter the corpus")
        if source_hash != entry["source_pdf_sha256"] or sha256(path) != entry["repair_sha256"]:
            raise ValueError(f"Stale OCR review: {document_id}:{page}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["document_id"] != document_id or data["page"] != page or page in result:
            raise ValueError("Duplicate or mismatched reviewed page")
        if data.get("finish_reason") != "STOP" or data.get("unreadable"):
            raise ValueError("Incomplete OCR requires a new extraction")
        if entry["decision"] == "include" and not data.get("raw_text", "").strip():
            raise ValueError("Empty OCR cannot be included")
        result[page] = {**data, "review": entry}
    return result
