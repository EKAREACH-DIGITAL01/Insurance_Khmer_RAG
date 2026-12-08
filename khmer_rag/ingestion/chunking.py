"""Page- and structure-aware chunking for IRC website documents.

Tables repeat headers and carry explicit row-group labels. Unresolvable table
shapes stay in the audit, never in model context. No text is silently truncated.
"""

import hashlib
import re
from dataclasses import dataclass

import regex

from khmer_rag.ingestion.cleaning import normalize_source

LIMITS = {
    "statistics": 1500,
    "publication": 1600,
    "public_service": 2400,
    "law_regulation": 1800,
    "insurance_institutions": 1600,
}
HEADING = re.compile(
    r"^(?:#{1,6}\s|\*\*.+\*\*$|(?:ផ្នែកទី|ជំពូកទី|មាត្រា|ប្រការ)\s*[០-៩\d]+|"
    r"[០-៩\d]+(?:\.[០-៩\d]+){1,3}[.៖:]?\s)"
)
DIRECTORY_HEADING = re.compile(r"^.+ / .+: \d+$")
DIRECTORY_SECTIONS = {
    "សមាគម",
    "ក្រុមហ៊ុនធានារ៉ាប់រងទូទៅ",
    "ក្រុមហ៊ុនធានារ៉ាប់រងអាយុជីវិត",
    "ក្រុមហ៊ុនធានារ៉ាប់រងខ្នាតតូច",
    "ក្រុមហ៊ុនធានារ៉ាប់រងបន្ត",
    "ក្រុមហ៊ុនជើងសាធានារ៉ាប់រង",
    "Association",
    "General Insurance",
    "Life Insurance",
    "Micro Insurance",
    "Reinsurance",
    "Insurance Broker",
}


@dataclass
class Block:
    text: str
    kind: str = "prose"
    heading: str = ""


def split_prose(text, limit):
    """Prefer sentence/line boundaries, falling back to Unicode grapheme clusters."""
    units = re.split(r"(?<=[។៕.!?])\s+|\n", text)
    result, current = [], ""
    for unit in units:
        if not unit.strip():
            continue
        if len(current) + len(unit) + 1 > limit and current:
            result.append(current)
            current = ""
        if len(unit) > limit:
            part = ""
            for cluster in regex.findall(r"\X", unit):
                if len(part) + len(cluster) > limit:
                    result.append(part)
                    part = ""
                part += cluster
            current = part
        else:
            current = (current + "\n" + unit).strip()
    if current:
        result.append(current)
    return result


def table_blocks(lines, limit):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    separator = next(
        (i for i, row in enumerate(rows) if all(re.fullmatch(r"[:\s-]+", c) for c in row)),
        None,
    )
    if separator is None:
        # Checklists without a header are valid: retain whole rows, do not infer columns.
        groups = []
        for line in lines:
            if groups and len(groups[-1]) + len(line) < limit:
                groups[-1] += "\n" + line
            else:
                groups.append(line)
        return [Block(g, "checklist") for g in groups], []
    if not separator or len({len(row) for row in rows[:separator]}) != 1:
        return [], [{"reason": "multirow_table_header", "text": "\n".join(lines)}]
    header = [
        " / ".join(dict.fromkeys(cell for cell in column if cell))
        for column in zip(*rows[:separator])
    ]
    data = rows[separator + 1 :]
    widths = {len(row) for row in data}
    # Gemini sometimes omits the blank second header above an insurance-class column.
    # Repair only when every data row has that extra column and the next header is a year.
    if (
        len(header) >= 2
        and widths <= {len(header), len(header) + 1}
        and len(header) + 1 in widths
        and re.search(r"[12១២][០-៩\d]{3}", header[1])
    ):
        old_width = len(header)
        # Short rows must contain a number directly after the metric, proving a missing
        # class cell. Other mixed-width tables remain ambiguous and are not repaired.
        if any(
            len(row) == old_width and not re.fullmatch(r"[\d០-៩,.()%\s-]+", row[1]) for row in data
        ):
            return [], [{"reason": "inconsistent_table_columns", "text": "\n".join(lines)}]
        header = [header[0], "", *header[1:]]
        data = [[row[0], "", *row[1:]] if len(row) == old_width else row for row in data]
        widths = {len(row) for row in data}
    if widths != {len(header)} or len(header) < 2:
        return [], [{"reason": "inconsistent_table_columns", "text": "\n".join(lines)}]
    prefix = "| " + " | ".join(header) + " |\n| " + " | ".join(["---"] * len(header)) + " |"
    row_groups, parent = [], ""
    for row in data:
        if not row_groups or (row[0] and row[0] != parent):
            row_groups.append([])
        if row[0]:
            parent = row[0]
        elif parent:
            row[0] = parent
        row_groups[-1].append("| " + " | ".join(row) + " |")
    groups, current = [], prefix
    for row_group in row_groups:
        # Keep a metric's life/general/total rows together whenever the group fits.
        if len(current) + len("\n".join(row_group)) + 1 > limit and current != prefix:
            groups.append(Block(current, "table"))
            current = prefix
        for line in row_group:
            if len(current) + len(line) + 1 > limit and current != prefix:
                groups.append(Block(current, "table"))
                current = prefix
            current += "\n" + line
    if current != prefix:
        groups.append(Block(current, "table"))
    return groups, []


def page_blocks(text, category, heading=""):
    limit = LIMITS.get(category, 1400)
    lines = normalize_source(text).splitlines()
    blocks, issues, pending = [], [], []

    def flush():
        if pending:
            for part in split_prose("\n".join(pending), limit):
                blocks.append(Block(part, "prose", heading))
            pending.clear()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|"):
            flush()
            table = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table.append(lines[i])
                i += 1
            table_parts, table_issues = table_blocks(table, limit)
            # Carry table notes (units and inclusion rules) into every table fragment.
            note = next(
                (s for s in lines[i : i + 4] if re.match(r"\*?(?:Note:|កំណត់សម្គាល់|ចំណាំ)", s, re.I)), ""
            )
            for part in table_parts:
                part.heading = heading
                if note:
                    part.text += "\n" + note
            blocks.extend(table_parts)
            issues.extend(table_issues)
            continue
        if HEADING.match(line) or (
            category == "insurance_institutions"
            and (DIRECTORY_HEADING.match(line) or line in DIRECTORY_SECTIONS)
        ):
            flush()
            heading = line.strip("#* ")
            pending.append(line)
        elif line:
            pending.append(line)
        elif pending and len("\n".join(pending)) > limit // 2:
            flush()
        i += 1
    flush()
    return blocks, issues, heading


def glossary_terms(text):
    """Read entry labels, not incidental mentions in the definition column."""
    if not re.search(r"Key\s+Words|ពាក្យគន្លឹះ", text, re.I):
        return []
    terms = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or not re.fullmatch(r"[០-៩\d]+", cells[0].strip("* ")):
            continue
        terms.extend(term.strip("* `") for term in cells[1].split("/"))
    return list(dict.fromkeys(term for term in terms if len(term) >= 4))


def chunk_pages(document_id, category, pages, metadata):
    chunks, issues, heading = [], [], ""
    seen = set()
    for page, text in pages:
        blocks, page_issues, heading = page_blocks(text, category, heading)
        issues.extend({**issue, "page": page} for issue in page_issues)
        section = ""
        for block in blocks:
            identity = (page, block.text)
            if identity in seen or not block.text.strip():
                continue
            seen.add(identity)
            digest = hashlib.sha256(f"{page}:{block.text}".encode()).hexdigest()[:12]
            if category == "publication":
                numbered = re.match(r"^([០-៩\d]+(?:\.[០-៩\d]+){1,3})(?:[.៖:\s]|$)", block.heading)
                if numbered:
                    section = numbered.group(1)
            heading_path = block.heading
            if section and not heading_path.startswith(section):
                heading_path = f"{section} / {heading_path}"
            meta = {
                **metadata,
                "document_id": document_id,
                "document_type": category,
                "category": category,
                "page_numbers": [page] if page else [],
                "heading_path": heading_path,
                "chunk_kind": block.kind,
                "chunking_method": f"{category}_{block.kind}_v2",
                "chunk_size": len(block.text),
                "sequence": len(chunks),
            }
            if section:
                meta["section_reference"] = section
            terms = glossary_terms(block.text) if category == "publication" else []
            if terms:
                meta["glossary_terms"] = terms
            prefix = "\n".join(
                dict.fromkeys(
                    filter(
                        None,
                        [meta.get("document_name"), meta.get("document_type_kh"), heading_path],
                    )
                )
            )
            chunks.append(
                {
                    "chunk_id": f"{document_id}_chunk_{digest}",
                    "text": block.text,
                    "embedding_text": f"{prefix}\n{block.text}".strip(),
                    "metadata": meta,
                }
            )
    return chunks, issues
