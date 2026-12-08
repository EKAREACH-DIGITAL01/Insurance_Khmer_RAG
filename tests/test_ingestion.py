import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from khmer_rag.ingestion.chunking import chunk_pages, page_blocks, split_prose, table_blocks
from khmer_rag.ingestion.cleaning import clean_pdf_page, clean_web_text, readable_title
from khmer_rag.ingestion.dataset import build_dataset, write_json
from khmer_rag.ingestion.indexing import content_key, resolve_index_directory
from khmer_rag.ingestion.ocr import cached_page_complete, completed_response_reason


class OCRTests(unittest.TestCase):
    def test_empty_checkpoint_is_not_success(self):
        self.assertFalse(cached_page_complete({"page": 1, "raw_text": ""}))
        self.assertFalse(cached_page_complete({"raw_text": "   "}))
        self.assertTrue(cached_page_complete({"raw_text": "Text from legacy OCR"}))

    def test_truncated_text_requires_retry_but_reviewed_blank_does_not(self):
        self.assertFalse(
            cached_page_complete({"raw_text": "partial", "finish_reason": "MAX_TOKENS"})
        )
        self.assertTrue(cached_page_complete({"raw_text": "", "blank_reviewed": True}))

    def test_provider_finish_reason_is_checked(self):
        response = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="STOP")])
        self.assertEqual(completed_response_reason(response), "STOP")
        response.candidates[0].finish_reason = "MAX_TOKENS"
        self.assertNotEqual(completed_response_reason(response), "STOP")
        self.assertEqual(completed_response_reason(SimpleNamespace()), "NO_CANDIDATE")


class CleaningTests(unittest.TestCase):
    def test_navigation_and_footer_not_article_content(self):
        raw = (
            "Title\nSandbox\nUNSC Resolutions\n"
            "និយ័តករធានារ៉ាប់រងកម្ពុជា - Insurance Regulator of Cambodia (IRC)\n"
            "Article body\nINSURANCE REGULATOR of CAMBODIA\n071 258 0896\n"
            "gad@irc.gov.kh\n©2022 copyright\nAPI article detail\nContent type: image"
        )
        clean = clean_web_text(raw)
        self.assertIn("Article body", clean)
        self.assertIn("API article detail", clean)
        self.assertNotIn("UNSC", clean)
        self.assertNotIn("gad@", clean)
        self.assertNotIn("Content type:", clean)

    def test_source_facts_and_single_year_are_not_rewritten(self):
        text = "របាយការណ៍ប្រចាំឆ្នាំ\n២០២៥\nអំពីទីផ្សារធានារ៉ាប់រងកម្ពុជា\n\nចំនួន ៣៩ ក្រុមហ៊ុន។"
        clean, _ = clean_pdf_page(text)
        self.assertEqual(clean, text)

    def test_chart_coordinates_not_presented_as_table(self):
        clean, excluded = clean_pdf_page(
            "រូបភាព ៧\n18 18 18\n13 14 15\n\n2023 2024 2025\nប្រភព៖ IRC\n១០"
        )
        self.assertNotIn("18 18", clean)
        self.assertEqual(len(excluded), 4)

    def test_titles_do_not_expose_uuid_filenames(self):
        self.assertEqual(
            readable_title("Annual Report - 92c7b84f-41fb-4327-b8c0-f3e63d05e72a.pdf"),
            "Annual Report",
        )


class ChunkingTests(unittest.TestCase):
    def test_publication_children_keep_numbered_section_on_same_page(self):
        text = (
            "#### ៦.៣.៣.២. ការត្រួតពិនិត្យ\n\n##### ក. អធិការកិច្ច\nអត្ថបទ។\n\n##### ខ. SupTech\nបច្ចេកវិទ្យា។"
        )
        records, _ = chunk_pages("strategy", "publication", [(30, text), (31, "New page")], {})
        child = next(c for c in records if "SupTech" in c["text"])
        self.assertEqual(child["metadata"]["section_reference"], "៦.៣.៣.២")
        self.assertIn("៦.៣.៣.២ / ខ. SupTech", child["embedding_text"])
        self.assertNotIn("section_reference", records[-1]["metadata"])

    def test_glossary_terms_come_from_entry_labels_only(self):
        text = "| No. | Key Words | Description |\n| --- | --- | --- |\n| ៩០ | **ជើងសាធានារ៉ាប់រង** / Insurance Broker | A definition mentioning Insurance Agent |"
        records, _ = chunk_pages("glossary", "publication", [(42, text)], {})
        self.assertEqual(
            records[0]["metadata"]["glossary_terms"], ["ជើងសាធានារ៉ាប់រង", "Insurance Broker"]
        )

    def test_metric_group_is_not_split_just_to_fill_previous_chunk(self):
        rows = [
            "| Metric | Class | 2025 |",
            "| --- | --- | --- |",
            "| Assets | | " + "1" * 60 + " |",
            "| Premium | Life | 20 |",
            "| | General | 30 |",
            "| | Total | 50 |",
        ]
        blocks, _ = table_blocks(rows, 180)
        premium = next(b.text for b in blocks if "Premium" in b.text)
        self.assertIn("Life", premium)
        self.assertIn("General", premium)
        self.assertIn("Total", premium)

    def test_table_splits_repeat_headers_and_parent_metric(self):
        rows = [
            "| Metric | Class | 2025 USD |",
            "| --- | --- | --- |",
            "| Premium | Life | 20 |",
            "| | General | 30 |",
            "| | Total | 50 |",
        ]
        blocks, issues = table_blocks(rows, 110)
        self.assertFalse(issues)
        self.assertGreater(len(blocks), 1)
        for block in blocks:
            self.assertIn("2025 USD", block.text)
        self.assertIn("| Premium | Total | 50 |", blocks[-1].text)

    def test_bilingual_header_is_not_quarantined(self):
        blocks, issues = table_blocks(
            ["| ពាក្យ | បរិយាយ |", "| Term | Definition |", "| --- | --- |", "| Policy | Contract |"],
            500,
        )
        self.assertFalse(issues)
        self.assertIn("ពាក្យ / Term", blocks[0].text)

    def test_missing_class_header_and_cells_have_unambiguous_repair(self):
        rows = [
            "| Market | 2025 USD | 2024 USD |",
            "| --- | --- | --- |",
            "| Asset | 100 | 90 |",
            "| Premium | Life | 20 | 19 |",
            "| | General | 30 | 29 |",
        ]
        blocks, issues = table_blocks(rows, 1000)
        self.assertFalse(issues)
        self.assertIn("| Asset |  | 100 | 90 |", blocks[0].text)
        self.assertIn("| Premium | General | 30 | 29 |", blocks[0].text)

    def test_ambiguous_columns_are_reported_not_guessed(self):
        blocks, issues = table_blocks(["| A | B |", "| --- | --- |", "| x | 1 | 2 |"], 500)
        self.assertEqual(blocks, [])
        self.assertEqual(issues[0]["reason"], "inconsistent_table_columns")

    def test_single_column_header_with_extra_cells_does_not_crash(self):
        blocks, issues = table_blocks(["| Metric |", "| --- |", "| x | 10 |"], 500)
        self.assertEqual(blocks, [])
        self.assertEqual(issues[0]["reason"], "inconsistent_table_columns")

    def test_table_notes_follow_each_split(self):
        rows = "| Metric | 2025 USD |\n| --- | --- |\n| Premium | 20 |\n\n*Note: Includes microinsurance"
        blocks, _, _ = page_blocks(rows, "statistics")
        self.assertIn("Includes microinsurance", next(b.text for b in blocks if b.kind == "table"))

    def test_page_and_section_provenance_survive(self):
        chunks, _ = chunk_pages(
            "annual",
            "publication",
            [(14, "**៤.១. ក្រុមហ៊ុន**\n\nចំនួន ៣៩ ក្រុមហ៊ុន។")],
            {"document_name": "Report"},
        )
        self.assertEqual(chunks[0]["metadata"]["page_numbers"], [14])
        self.assertIn("ក្រុមហ៊ុន", chunks[0]["metadata"]["heading_path"])
        self.assertIn("៣៩", chunks[0]["text"])

    def test_long_khmer_is_preserved_not_silently_truncated(self):
        text = "ធានារ៉ាប់រង" * 100
        pieces = split_prose(text, 130)
        self.assertEqual("".join(pieces), text)
        self.assertTrue(all(len(p) <= 130 for p in pieces))

    def test_changed_text_changes_chunk_id(self):
        first, _ = chunk_pages("a", "publication", [(1, "ចំនួន ៣៩។")], {})
        second, _ = chunk_pages("a", "publication", [(1, "ចំនួន ៤០។")], {})
        self.assertNotEqual(first[0]["chunk_id"], second[0]["chunk_id"])

    def test_embedding_does_not_contain_logo_or_source_url(self):
        chunks, _ = chunk_pages(
            "a", "knowledge", [(1, "Source text")], {"source_url": "https://example.com/a.pdf"}
        )
        self.assertNotIn("https://", chunks[0]["embedding_text"])


class IndexTests(unittest.TestCase):
    def test_vectors_keyed_by_text_and_model_not_id(self):
        self.assertNotEqual(content_key("old", "bge"), content_key("new", "bge"))
        self.assertNotEqual(content_key("old", "bge"), content_key("old", "other"))

    def test_active_pointer_defaults_and_rejects_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(resolve_index_directory(root), root.resolve() / "BAAI-BGE-M3")
            write_json(root / "active_index.json", {"directory": "../outside"})
            with self.assertRaises(ValueError):
                resolve_index_directory(root)


class DatasetTests(unittest.TestCase):
    def test_hash_review_applies_to_mapped_pdf_not_only_raw_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student = [
                {
                    "chunk_id": str(i),
                    "text": "Preserved",
                    "metadata": {
                        "document_id": f"student_{i}",
                        "document_type": "law",
                    },
                }
                for i in range(49)
            ]
            write_json(root / "baseline/khmer_insurance_metadata.json", student)
            write_json(root / "data/document_metadata.json", {})
            pdf = (
                root
                / "data/01_source_documents/law_regulation/website_file_abcdef__translation.pdf"
            )
            pdf.parent.mkdir(parents=True)
            pdf.write_bytes(b"translation-pdf")
            write_json(
                root / "data/source_review_overrides.json",
                {
                    "excluded_file_hashes": {
                        hashlib.sha256(pdf.read_bytes()).hexdigest(): {
                            "reason": "unofficial_english_translation"
                        },
                    }
                },
            )
            with patch("khmer_rag.ingestion.dataset.pdf_page_count", return_value=1):
                report = build_dataset(root, root / "baseline", root / "output")
            self.assertEqual(report["candidate_chunks"], 49)
            self.assertEqual(
                report["documents"][0]["status"], "excluded_unofficial_english_translation"
            )
            self.assertEqual(report["included_empty_ocr_pages"], 0)


if __name__ == "__main__":
    unittest.main()
