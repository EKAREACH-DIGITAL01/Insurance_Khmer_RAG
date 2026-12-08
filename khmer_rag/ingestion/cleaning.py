"""Remove known website chrome without rewriting source facts or Khmer spelling."""

import re
import unicodedata

UUID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}(?:\.pdf)?", re.I)


def normalize_source(text):
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\r\n", "\n").replace("\ufeff", "").replace("\u200b", "")
    text = re.sub(r"<br\s*/?>", " / ", text, flags=re.I)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def readable_title(title, fallback=""):
    title = UUID.sub("", title or "").strip(" -_\n")
    return title or fallback


def clean_web_text(text):
    """Keep the body and API-enriched content after the duplicated site footer.

    The bilingual banner ends the navigation on cached IRC pages. Footer
    boundaries are anchored to the contact block, not individual common words.
    """
    text = normalize_source(text)
    lines = text.splitlines()
    banner = next(
        (i for i, line in enumerate(lines[:100]) if "- Insurance Regulator of Cambodia (" in line),
        None,
    )
    if banner is not None:
        lines = lines[banner + 1 :]
    copyright_rows = [i for i, line in enumerate(lines) if "©2022" in line]
    if copyright_rows:
        end = copyright_rows[-1] + 1
        # The footer repeats contact information, sometimes without a second copyright.
        while end < len(lines) and lines[end].strip() in {"", ":", "យើងទទួល", "We accept"}:
            end += 1
        footer = next(
            (i for i, line in enumerate(lines[:end]) if "071 258 0896" in line),
            copyright_rows[0],
        )
        start = footer
        while start > 0 and (
            not lines[start - 1].strip()
            or lines[start - 1].strip()
            in {
                "និយ័តករធានារ៉ាប់រងកម្ពុជា",
                "INSURANCE REGULATOR of CAMBODIA",
                "INSURANCE REGULATOR OF CAMBODIA",
                "ប្រព័ន្ធផ្សព្វផ្សាយសង្គម",
                "Social Media",
            }
        ):
            start -= 1
        body = lines[:start]
        # Article sidebars are repeated promotions, not part of the article.
        promo = next(
            (
                i
                for i, line in enumerate(body)
                if line in {"ការអប់រំផ្សព្វផ្សាយ", "Educational Broadcasting"}
            ),
            len(body),
        )
        # Only strip when both promoted categories occur, protecting education articles.
        if any(line in {"កម្មវិធីសង្គម", "Social Programs"} for line in body[promo + 1 :]):
            body = body[:promo]
        lines = body + [""] + lines[end:]
    seen_blocks = set()
    output = []
    for block in re.split(r"\n\s*\n", "\n".join(lines)):
        kept = []
        for line in block.splitlines():
            if re.match(r"^(?:Category:|Content type:|Download file:)", line):
                continue
            line = re.sub(r"\s*\| Logo: https?://\S+", "", line)
            kept.append(line)
        block = "\n".join(kept).strip()
        if block and block not in seen_blocks:
            output.append(block)
            seen_blocks.add(block)
    return "\n\n".join(output)


def clean_pdf_page(text):
    """Separate unlabelled chart coordinates from prose. Preserve the raw OCR elsewhere."""
    lines = normalize_source(text).splitlines()
    excluded = []
    output = []
    meaningful = [i for i, line in enumerate(lines) if line.strip()]
    numeric = {i for i in meaningful if re.fullmatch(r"[\d០-៩\s,%.()+−\-]+", lines[i].strip())}
    chart_rows = set()
    for pos, i in enumerate(meaningful):
        if i in numeric and any(
            j in numeric for j in meaningful[max(0, pos - 1) : pos + 2] if j != i
        ):
            chart_rows.add(i)
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Chart extraction often supplies only positions/numbers, not series-to-year links.
        page_number = meaningful and i == meaningful[-1] and re.fullmatch(r"[\d០-៩]{1,3}", stripped)
        if i in chart_rows or page_number:
            excluded.append(
                {
                    "reason": "page_number_footer" if page_number else "unlabelled_numeric_line",
                    "text": line,
                }
            )
        else:
            output.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(output)).strip(), excluded
