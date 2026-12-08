import unittest

from khmer_rag.language import khmer_aware_tokenize
from khmer_rag.retrieval.query import (
    DOMAIN_TERMS,
    lexical_evidence_matches,
    normalize_search_text,
    prepare_query,
)
from tests.test_retrieval import chunk


class KhmerQueryTests(unittest.TestCase):
    def test_common_and_unlisted_missing_marks(self):
        for typo, expected in (
            ("ធានរបង", "ធានារ៉ាប់រង"),
            ("ធានារាប់រង", "ធានារ៉ាប់រង"),
            ("ក្រុមហុន", "ក្រុមហ៊ុន"),
            ("អាជ្ញាបណ្ណ", "អាជ្ញាប័ណ្ណ"),
            ("របាយការណ", "របាយការណ៍"),
            ("បុព្វលាផ", "បុព្វលាភ"),
        ):
            with self.subTest(typo=typo):
                variants = prepare_query(f"តើ{typo}មានអ្វីខ្លះ?")
                self.assertIn(typo, variants[0])
                self.assertEqual(variants[-1], f"តើ{expected}មានអ្វីខ្លះ?")

    def test_valid_vocabulary_is_not_overcorrected(self):
        for term in DOMAIN_TERMS:
            question = f"តើ{term}មានអ្វីខ្លះ?"
            self.assertEqual(prepare_query(question), (question,))

    def test_names_amounts_years_negation_and_reference_numbers_survive(self):
        question = "ក្រុមហុន ABC ប៊ូ ច័ន្ទភីរូ មិនមាន 82,541.50 USD ឆ្នាំ២០២៦ មាត្រា១០០"
        corrected = prepare_query(question)[-1]
        self.assertIn("ABC", corrected)
        self.assertIn("ប៊ូច័ន្ទភីរូ", corrected)
        self.assertIn("មិនមាន 82,541.50 USD", corrected)
        self.assertIn("ឆ្នាំ2026", corrected)
        self.assertIn("មាត្រា100", corrected)

    def test_digit_scripts_and_invisible_spacing_share_tokens(self):
        a = "បុព្វលាភឆ្នាំ២០២៥"
        b = "បុព្វ\u200bលាភ ឆ្នាំ2025"
        self.assertEqual(normalize_search_text(a), normalize_search_text(b))
        self.assertEqual(khmer_aware_tokenize(a), khmer_aware_tokenize(b))

    def test_lexical_rescue_needs_topic_and_requested_numbers(self):
        source = chunk("service", text="សេវាសាធារណៈឆ្នាំ២០២៥")
        self.assertTrue(lexical_evidence_matches("តើសេវាសាធារណៈឆ្នាំ2025មានអ្វីខ្លះ?", source))
        self.assertFalse(lexical_evidence_matches("តើសេវាសាធារណៈឆ្នាំ2026មានអ្វីខ្លះ?", source))
        self.assertFalse(lexical_evidence_matches("តើធានារ៉ាប់រងជាអ្វី?", source))
        self.assertFalse(lexical_evidence_matches("តើអាកាសធាតុមានលក្ខណៈដូចម្តេច?", source))
