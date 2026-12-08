#!/usr/bin/env python3
"""Apply explicit source-image review decisions offline, preserving every input file."""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from khmer_rag.ingestion.chunking import page_blocks
from khmer_rag.ingestion.dataset import read_json, write_json
from khmer_rag.ingestion.repairs import sha256


def apply_corrections(text, entry):
    if "transcription" in entry:
        text = entry["transcription"]
    for old, new in entry.get("replace", []):
        if old not in text:
            raise ValueError(f"Correction no longer matches: {old[:60]}")
        text = text.replace(old, new)
    if "table_header" in entry:
        header = entry["table_header"]
        separator = "| " + " | ".join(["---"] * (header.count("|") - 1)) + " |"
        lines, in_table = [], False
        for line in text.splitlines():
            is_row = line.strip().startswith("|")
            if is_row and not in_table:
                lines.extend([header, separator])
            if not re.fullmatch(r"[|:\s-]+", line) or not is_row:
                lines.append(line)
            in_table = is_row
        text = "\n".join(lines)
    # Printed footer numbers and decorative image placeholders are not document facts.
    text = re.sub(r"(?m)^\s*(?:ទំព័រ(?:ទី)?\s*[:៖]?\s*)[០-៩\d]+\s*$", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    docs = {d["document_id"]: d for d in read_json(args.audit)["documents"]}
    manifest = {
        "review_level": "AI source-image review, not human-certified transcription",
        "pages": [],
    }
    for entry in read_json(args.plan)["pages"]:
        doc_id, page = entry["document_id"], entry["page"]
        source = ROOT / entry["input"]
        if (
            sha256(source) != entry["input_sha256"]
            or sha256(docs[doc_id]["raw_pdf"]) != entry["source_pdf_sha256"]
        ):
            raise ValueError(f"Review input changed: {doc_id}:{page}; inspect it again")
        original = read_json(source)
        if "transcription" not in entry and (
            original.get("finish_reason", "STOP") != "STOP" or original.get("unreadable")
        ):
            raise ValueError(f"Incomplete extraction: {doc_id}:{page}")
        text = apply_corrections(original.get("raw_text", ""), entry)
        _, issues, _ = page_blocks(text, docs[doc_id]["category"])
        if entry["decision"] == "include" and (not text or issues):
            raise ValueError(f"Unresolved repair {doc_id}:{page}: {issues}")
        data = {
            **original,
            "document_id": doc_id,
            "page": page,
            "raw_text": text,
            "review_status": "reviewed",
            "review_level": manifest["review_level"],
            "review_notes": entry["notes"],
            "input_sha256": sha256(source),
            "finish_reason": "STOP",
            "unreadable": False,
            "table_issues": [],
            "source_pdf_sha256": sha256(docs[doc_id]["raw_pdf"]),
            "corrections": entry.get("replace", []),
            "extraction_method": "manual_source_image_transcription"
            if "transcription" in entry
            else "gemini_with_source_image_corrections",
        }
        path = args.output / doc_id / f"page_{page:04d}.json"
        write_json(path, data)
        manifest["pages"].append(
            {
                "document_id": doc_id,
                "page": page,
                "decision": entry["decision"],
                "notes": entry["notes"],
                "source_pdf_sha256": data["source_pdf_sha256"],
                "repair_sha256": sha256(path),
            }
        )
    write_json(args.output / "review.json", manifest)
    print(f"Saved {len(manifest['pages'])} reviewed overlays; original OCR unchanged")


if __name__ == "__main__":
    main()
