"""Document identifiers and source category labels."""

import re
from urllib.parse import urlsplit, urlunsplit

from khmer_rag.categories import WEBSITE_CATEGORY_LABEL_KH

_CHUNK_SUFFIX_RE = re.compile(r"_chunk_(?:\d+|[a-f0-9]{12})$")

SOURCE_PDF_DIRS = {
    "law": "laws",
    "prakas": "prakas",
    "sub_decree": "sub_decrees",
    "guidance": "guidance",
}

DOCUMENT_TYPE_KH = {
    "law": "ច្បាប់",
    "prakas": "ប្រកាស",
    "guidance": "គោលការណ៍ណែនាំ",
    "sub_decree": "អនុក្រឹត្យ",
    "website": "ទំព័រគេហទំព័រ",
}


DOCUMENT_TYPE_KH.update(WEBSITE_CATEGORY_LABEL_KH)


def document_id_for_chunk(chunk_id):
    """ "law_04_chunk_9" -> "law_04"."""
    return _CHUNK_SUFFIX_RE.sub("", str(chunk_id))


def source_reference(metadata, fallback_url=None):
    """A source label and safe URL, optionally pointing at its first cited PDF page."""
    name = metadata.get("document_name") or "IRC document"
    pages = sorted({p for p in metadata.get("page_numbers", []) if isinstance(p, int) and p > 0})
    url = metadata.get("source_url") or fallback_url
    if not url:
        return name, None
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} and not str(url).startswith("app/static/documents/"):
        return name, None
    if pages and parsed.path.lower().endswith(".pdf"):
        name += " (ទំព័រ " + ", ".join(str(p) for p in pages) + ")"
        url = urlunsplit(parsed._replace(fragment=f"page={pages[0]}"))
    return name, url
