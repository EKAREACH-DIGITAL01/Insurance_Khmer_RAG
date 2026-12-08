"""Build an auditable corpus from cached OCR and website bodies, never the network."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from khmer_rag.categories import WEBSITE_CATEGORY_LABEL_KH
from khmer_rag.ingestion.chunking import chunk_pages
from khmer_rag.ingestion.cleaning import (
    clean_pdf_page,
    clean_web_text,
    normalize_source,
    readable_title,
)
from khmer_rag.ingestion.repairs import reviewed_pages

ENGLISH_PUBLICATION_COPIES = {
    "website_file_ea0a6e39a7f9",
    "website_file_723cfd5541c1",
    "website_file_646db1aa65d3",
}
STUDENT_TYPES = {"law", "sub_decree", "prakas", "guidance"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pdf_page_count(path):
    from pdf2image import pdfinfo_from_path

    return int(pdfinfo_from_path(str(path), timeout=15)["Pages"])


def _title(metadata, raw_pages, parent):
    title = readable_title(metadata.get("document_name"))
    if not title and parent:
        title = parent.get("title", "")
    if not title and raw_pages:
        lines = normalize_source(raw_pages[0][1]).splitlines()
        title = " ".join(line.strip("#* ") for line in lines[:4] if line.strip())
    return title or metadata.get("document_id", "IRC document")


def build_dataset(root, baseline, output, repairs=None):
    root, baseline, output = Path(root), Path(baseline), Path(output)
    original = read_json(baseline / "khmer_insurance_metadata.json")
    # The student's extraction/chunking is the baseline, not regenerated from website files.
    student = [
        c
        for c in original
        if c["metadata"].get("document_type") in STUDENT_TYPES
        and not c["metadata"].get("document_id", "").startswith("website_")
    ]
    if len({c["metadata"]["document_id"] for c in student}) != 49:
        raise ValueError(
            "Expected the preserved 49-document student corpus; refusing a partial build"
        )
    chunks = list(student)
    metadata = read_json(root / "data/document_metadata.json")
    cache = [
        read_json(p) for p in sorted((root / "data/00_irc_website_scrape/pages").glob("*.json"))
    ]
    pages_by_id = {p["document_id"]: p for p in cache}
    parents = {}
    for page in cache:
        if "article?post=" in page.get("url", ""):
            for url in page.get("links", []):
                if isinstance(url, str) and url.lower().endswith(".pdf"):
                    parents.setdefault(url, page)
    pdfs = {}
    review_path = root / "data/source_review_overrides.json"
    reviews = read_json(review_path).get("excluded_file_hashes", {}) if review_path.exists() else {}
    student_hashes = {}
    raw_inventory = []
    source_pdfs = sorted((root / "data/01_source_documents").rglob("*.pdf"))
    for path in source_pdfs:
        if path.parent.name in {"laws", "sub_decrees", "prakas", "guidance"}:
            student_hashes[hashlib.sha256(path.read_bytes()).hexdigest()] = path.stem
    for path in source_pdfs:
        match = re.match(r"(website_file_[a-f0-9]+)", path.name)
        if match:
            pdfs[match[1]] = path
        elif path.name.startswith("raw_"):
            fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
            duplicate = student_hashes.get(fingerprint)
            review = reviews.get(fingerprint)
            raw_inventory.append(
                {
                    "path": str(path.relative_to(root)),
                    "sha256": fingerprint,
                    "student_duplicate_of": duplicate,
                    "status": "preserved_student_duplicate"
                    if duplicate
                    else (
                        "reviewed_" + review["reason"] if review else "unmapped_pdf_needs_review"
                    ),
                    "review": review,
                }
            )
    cleaned = {
        read_json(p)["document_id"]: read_json(p)
        for p in sorted((root / "data/06_cleaned_documents").rglob("*.json"))
    }
    inventory, excluded, issues = [], [], []
    duplicate_bodies = {}
    for doc_id in sorted(set(cleaned) | set(pdfs)):
        doc = cleaned.get(doc_id, {})
        meta = {**metadata.get(doc_id, {}), "document_id": doc_id}
        category = doc.get("category") or meta.get("document_type") or "website"
        if doc_id in pdfs:
            category = pdfs[doc_id].parent.name
        meta.update(
            document_type_kh=WEBSITE_CATEGORY_LABEL_KH.get(category, category),
            source_url=meta.get("source_url") or doc.get("source_url", ""),
            snapshot_date=doc.get("scraped_at", ""),
        )
        # Legacy release_date was often the scrape date. Do not label it publication date.
        meta.pop("release_date", None)
        parent = parents.get(meta["source_url"])
        if parent:
            meta["source_page_url"] = parent["url"]
        raw_dir = root / "data/03_raw_pages_irc_gemini" / doc_id
        overlays = reviewed_pages(repairs, doc_id, pdfs[doc_id]) if doc_id in pdfs else {}
        raw_pages = []
        for path in sorted(raw_dir.glob("page_*.json")):
            raw = read_json(path)
            raw = overlays.get(int(raw["page"]), raw)
            raw_pages.append((int(raw["page"]), raw.get("raw_text", "")))
        entry = {
            "document_id": doc_id,
            "category": category,
            "source_url": meta["source_url"],
            "cached_ocr_pages": len(raw_pages),
            "raw_pdf": str(pdfs.get(doc_id, "")),
            "reviewed_repair_pages": sorted(overlays),
        }
        if doc_id in pdfs:
            try:
                count = pdf_page_count(pdfs[doc_id])
                entry["pdf_pages"] = count
                entry["missing_pages"] = sorted(
                    set(range(1, count + 1)) - {p for p, _ in raw_pages}
                )
                entry["empty_pages"] = [
                    p
                    for p, text in raw_pages
                    if not text.strip()
                    and overlays.get(p, {}).get("review", {}).get("decision") != "exclude_blank"
                ]
            except Exception as exc:
                entry["page_count_error"] = str(exc)
        if doc_id in ENGLISH_PUBLICATION_COPIES:
            entry["status"] = "excluded_english_publication_copy"
            inventory.append(entry)
            continue
        if doc_id in pdfs:
            review = reviews.get(hashlib.sha256(pdfs[doc_id].read_bytes()).hexdigest())
            if review:
                entry.update(status="excluded_" + review["reason"], source_review=review)
                inventory.append(entry)
                continue
        meta["document_name"] = _title(meta, raw_pages, parent)
        entry["document_name"] = meta["document_name"]
        prepared = []
        if raw_pages:
            for page, text in raw_pages:
                review = overlays.get(page, {}).get("review", {})
                if review.get("decision", "include") != "include":
                    excluded.append(
                        {
                            "document_id": doc_id,
                            "page": page,
                            "reason": review["decision"],
                            "review": review["notes"],
                        }
                    )
                    continue
                # Contents pages are navigation, not evidence for the described section.
                if re.match(r"^[#*\s]*(?:មាតិកា|TABLE OF CONTENTS|Contents)(?:\s|\*|$)", text, re.I):
                    excluded.append(
                        {"document_id": doc_id, "page": page, "reason": "contents_page"}
                    )
                    continue
                clean, removed = clean_pdf_page(text)
                issues.extend({**issue, "document_id": doc_id, "page": page} for issue in removed)
                if clean:
                    prepared.append((page, clean))
            meta["extraction_method"] = (
                "reviewed_gemini_overlay" if overlays else "cached_gemini_pages"
            )
            meta["extraction_complete"] = not (
                entry.get("missing_pages")
                or entry.get("empty_pages")
                or entry.get("page_count_error")
            )
        elif doc_id in pdfs:
            # Do not silently fall back to an older unverified PDF extraction.
            entry["status"] = "missing_cached_ocr"
            inventory.append(entry)
            continue
        else:
            page = pages_by_id.get(doc_id)
            text = clean_web_text(page["text"] if page else doc.get("cleaned_text", ""))
            source_path = urlparse(meta["source_url"]).path
            if source_path.endswith("/article/list") and doc_id != "website_publication_catalog":
                entry["status"] = "excluded_listing_navigation"
                inventory.append(entry)
                continue
            if len(text) < 80:
                entry["status"] = "excluded_empty_body"
                inventory.append(entry)
                continue
            # An article linking to a PDF often contains only a date and download control.
            prose = re.sub(r"https?://\S+|Publish date:[^\n]*|[\d០-៩\W]+", "", text)
            if page and "article?post=" in page.get("url", "") and len(prose) < 180:
                entry["status"] = "excluded_download_stub"
                inventory.append(entry)
                continue
            fingerprint = hashlib.sha256(text.encode()).hexdigest()
            if fingerprint in duplicate_bodies:
                entry.update(status="duplicate_body", duplicate_of=duplicate_bodies[fingerprint])
                inventory.append(entry)
                continue
            duplicate_bodies[fingerprint] = doc_id
            prepared = [(None, text)]
            meta["extraction_method"] = "cached_website_text"
        if not prepared:
            entry["status"] = "excluded_no_searchable_text"
            inventory.append(entry)
            continue
        document_chunks, chunk_issues = chunk_pages(doc_id, category, prepared, meta)
        issues.extend({**issue, "document_id": doc_id} for issue in chunk_issues)
        page_flags = {}
        for issue in issues:
            if issue.get("document_id") == doc_id and issue["reason"] != "page_number_footer":
                page_flags.setdefault(issue.get("page"), set()).add(issue["reason"])
        for chunk in document_chunks:
            flags = set().union(
                *(page_flags.get(page, set()) for page in chunk["metadata"]["page_numbers"])
            )
            if flags:
                chunk["metadata"]["page_quality_flags"] = sorted(flags)
        chunks.extend(document_chunks)
        entry.update(status="included", chunks=len(document_chunks))
        inventory.append(entry)
    ids = [c["chunk_id"] for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chunk IDs")
    report = {
        "scope": "Local cached IRC crawl only; not proof of current whole-site coverage",
        "student_documents_preserved": 49,
        "student_chunks_preserved": len(student),
        "baseline_chunks": len(original),
        "candidate_chunks": len(chunks),
        "category_chunks": dict(Counter(c["metadata"]["document_type"] for c in chunks)),
        "document_statuses": dict(Counter(d["status"] for d in inventory)),
        "issue_counts": dict(Counter(i["reason"] for i in issues)),
        "pdfs_with_missing_pages": sum(bool(d.get("missing_pages")) for d in inventory),
        "pdfs_with_empty_ocr_pages": sum(bool(d.get("empty_pages")) for d in inventory),
        "empty_ocr_pages": sum(len(d.get("empty_pages", [])) for d in inventory),
        "included_empty_ocr_pages": sum(
            len(d.get("empty_pages", [])) for d in inventory if d["status"] == "included"
        ),
        "reviewed_repair_pages": sum(len(d.get("reviewed_repair_pages", [])) for d in inventory),
        "repair_directory": str(repairs) if repairs else None,
        "pdf_page_count_errors": sum(bool(d.get("page_count_error")) for d in inventory),
        "raw_pdf_files": len(source_pdfs),
        "unmapped_pdf_files": sum(
            d["status"] == "unmapped_pdf_needs_review" for d in raw_inventory
        ),
        "navigation_contaminated_chunks": sum("UNSC Resolutions" in c["text"] for c in chunks),
        "documents": inventory,
        "raw_file_inventory": raw_inventory,
        "excluded_pages": excluded,
        "issues": issues,
    }
    write_json(output / "chunks.json", chunks)
    write_json(output / "audit.json", report)
    return report
