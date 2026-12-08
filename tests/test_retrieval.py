import unittest
from unittest.mock import Mock

import numpy as np

from khmer_rag.language import khmer_aware_tokenize
from khmer_rag.provisions import resolve_provision_lookup
from khmer_rag.retrieval.context import select_context_chunks, select_used_sources
from khmer_rag.retrieval.evidence import complete_service_page, rank_evidence
from khmer_rag.retrieval.search import (
    merge_query_results,
    reciprocal_rank_fusion,
    search_bm25,
    search_faiss,
)
from khmer_rag.sources import document_id_for_chunk, source_reference


def chunk(document, number=1, text="អត្ថបទ។", **metadata):
    return {
        "chunk_id": f"{document}_chunk_{number}",
        "text": text,
        "metadata": {"document_id": document, "document_name": document, **metadata},
    }


class RetrievalTests(unittest.TestCase):
    def test_explicit_section_matches_both_digit_scripts_not_number_prefix(self):
        wrong = chunk("strategy", section_reference="៦.៣.៣.២០")
        right = chunk("strategy", 2, section_reference="៦.៣.៣.២")
        for query in ("ផ្នែក ៦.៣.៣.២", "section 6.3.3.2"):
            self.assertEqual(rank_evidence(query, [(1, wrong), (0.9, right)])[0][1], right)
        self.assertEqual(rank_evidence("បុព្វលាភ 6.3%", [(1, wrong), (0.9, right)])[0][1], wrong)

    def test_named_glossary_entry_beats_incidental_definition_mention(self):
        wrong = chunk(
            "glossary", text="Mentions Insurance Broker", glossary_terms=["Insurance Agent"]
        )
        right = chunk("glossary", 2, glossary_terms=["Insurance Broker"])
        self.assertEqual(
            rank_evidence("សទ្ទានុក្រម Insurance Broker", [(1, wrong), (0.9, right)])[0][1], right
        )
        self.assertEqual(
            rank_evidence("glossary Insurance Brokerage", [(1, wrong), (0.9, right)])[0][1], wrong
        )

    def test_statistical_year_uses_evidence_not_scrape_date(self):
        wrong = chunk("a", text="ឆ្នាំ២០២០", document_type="statistics", release_date="2026-08-25")
        right = chunk("b", text="ឆ្នាំ២០២៦", document_type="statistics")
        result = rank_evidence("បុព្វលាភឆ្នាំ២០២៦", [(1, wrong), (0.9, right)])
        self.assertEqual(result[0][1], right)

    def test_service_page_keeps_checklist_in_source_order(self):
        records = [
            chunk("service", i, document_type="public_service", page_numbers=[1], sequence=i)
            for i in range(3)
        ]
        result = complete_service_page([(1, records[2])], records)
        self.assertEqual([c for _, c in result], records)
        self.assertEqual(
            complete_service_page([(1, records[2])], records, char_budget=1), [(1, records[2])]
        )

    def test_versioned_chunk_id_still_resolves_document(self):
        self.assertEqual(
            document_id_for_chunk("website_file_abc_chunk_a1b2c3d4e5f6"), "website_file_abc"
        )

    def test_pdf_citations_merge_pages_without_mutating_chunks(self):
        a = chunk("a", page_numbers=[14])
        b = chunk("a", 2, page_numbers=[15])
        source = select_used_sources([(1, a), (0.8, b)])[0][1]
        self.assertEqual(source["metadata"]["page_numbers"], [14, 15])
        self.assertEqual(a["metadata"]["page_numbers"], [14])

    def test_pdf_link_opens_cited_page_and_rejects_script_urls(self):
        label, url = source_reference(
            {
                "document_name": "Report",
                "source_url": "https://irc.gov.kh/a.pdf",
                "page_numbers": [14],
            }
        )
        self.assertIn("14", label)
        self.assertEqual(url, "https://irc.gov.kh/a.pdf#page=14")
        self.assertIsNone(source_reference({"source_url": "javascript:alert(1)"})[1])

    def test_zero_keyword_scores_do_not_supply_arbitrary_context(self):
        index = Mock()
        index.get_scores.return_value = np.zeros(2)
        results, _ = search_bm25("សំណួរ", index, [chunk("a"), chunk("b")])
        self.assertEqual(results, [])

    def test_query_merge_retains_raw_best_score_once(self):
        a, b = chunk("a"), chunk("b")
        result = merge_query_results([[(0.3, a), (0.4, b)], [(0.9, a)]])
        self.assertEqual(result, [(0.9, a), (0.4, b)])

    def test_article_references_accept_either_digit_script(self):
        for query in ("មាត្រា 10", "មាត្រា១០"):
            self.assertIn("មាត្រា១០", khmer_aware_tokenize(query))
        self.assertNotIn("ប្រការ១០", khmer_aware_tokenize("មាត្រា 10"))

    def test_fusion_rewards_agreement_and_keeps_raw_results(self):
        a, b = chunk("a"), chunk("b")
        dense = [(0.9, a), (0.8, b)]
        fused = reciprocal_rank_fusion([dense, [(20, b)]])
        self.assertEqual(fused[0][1], b)
        self.assertEqual(len(fused), 2)
        self.assertEqual(dense[0][0], 0.9)

    def test_faiss_padding_does_not_return_last_document(self):
        index = Mock()
        index.search.return_value = (np.array([[0.8, -1, -1]]), np.array([[0, -1, -1]]))
        records = [chunk("law")]
        result, _ = search_faiss(np.zeros((1, 3)), index, records)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][1], records[0])

    def test_context_caps_diverse_documents(self):
        records = [(1, chunk(doc, number)) for number in range(4) for doc in ("a", "b", "c", "d")]
        selected = select_context_chunks(records)
        self.assertEqual(len(selected), 6)
        self.assertTrue(
            all(
                sum(c["metadata"]["document_id"] == doc for _, c in selected) <= 2
                for doc in ("a", "b", "c", "d")
            )
        )

    def test_dominant_document_keeps_adjacent_provisions(self):
        records = [(1, chunk("law", i)) for i in range(6)]
        selected = select_context_chunks(records)
        self.assertEqual(len(selected), 4)

    def test_dominant_document_retains_alternative_reference(self):
        records = [(1, chunk("new", i)) for i in range(6)] + [(0.8, chunk("old"))]
        selected = select_context_chunks(records)
        self.assertIn("old", [c["metadata"]["document_id"] for _, c in selected])

    def test_exact_provision_does_not_match_number_prefix(self):
        law = "ច្បាប់ធានារ៉ាប់រង"
        candidates = [
            (1, chunk(law, 100, "មាត្រា ១០០ - មិនមែនចម្លើយ។")),
            (0.8, chunk(law, 10, "មាត្រា ១០ - ចម្លើយពេញលេញ។")),
        ]
        self.assertEqual(
            resolve_provision_lookup(f"{law} មាត្រា 10", candidates), ["មាត្រា ១០ - ចម្លើយពេញលេញ។"]
        )

    def test_named_law_does_not_borrow_another_laws_provision(self):
        candidates = [
            (1, chunk("ច្បាប់ក", text="មាត្រា ១ - អត្ថបទ។")),
            (0.9, chunk("ច្បាប់ខ", text="មាត្រា ១០ - អត្ថបទផ្សេង។")),
        ]
        answer = resolve_provision_lookup("ច្បាប់ក មាត្រា 10", candidates)
        self.assertIn("រកមិនឃើញ", answer[0])

    def test_ambiguous_article_asks_for_document_instead_of_guessing(self):
        candidates = [
            (1, chunk("ច្បាប់ក", text="មាត្រា ១០ - អត្ថបទក។")),
            (0.9, chunk("ច្បាប់ខ", text="មាត្រា ១០ - អត្ថបទខ។")),
        ]
        answer = resolve_provision_lookup("មាត្រា 10 និយាយអំពីអ្វី?", candidates)
        self.assertIn("សូមបញ្ជាក់", answer[0])
        self.assertNotIn("អត្ថបទក", answer[0])

    def test_sources_prefer_documents_over_photos(self):
        photo = chunk("photo", source_url="https://irc.gov.kh/photo.png")
        pdf = chunk("law", source_url="https://irc.gov.kh/law.pdf")
        self.assertEqual(select_used_sources([(1, photo), (0.8, pdf)]), [(0.8, pdf)])

    def test_sources_deduplicate_chunks_before_applying_limit(self):
        records = [(1, chunk("a", i)) for i in range(4)] + [(0.8, chunk("b"))]
        sources = select_used_sources(records)
        self.assertEqual([c["metadata"]["document_id"] for _, c in sources], ["a", "b"])
