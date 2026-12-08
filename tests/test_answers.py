import unittest

from khmer_rag.answers import (
    INSURANCE_COMPANY_COUNT_SOURCE_DOC_ID,
    POLICY_COUNT_SOURCE_DOC_ID,
    augment_curated_context,
    extract_gross_premium_answer,
    extract_insurance_company_count_answer,
    extract_management_answer,
    extract_policy_count_answer,
    has_curated_source_candidate,
    resolve_curated_source_answer,
)
from tests.test_retrieval import chunk

POLICY_TABLE = """ចំនួនបណ្ណសន្យារ៉ាប់រង
| ប្រភេទ | 2021 | 2020 |
| ធានារ៉ាប់រងទូទៅ | 256,460 | 208,450 |
| ធានារ៉ាប់រងអាយុជីវិត | 485,249 | 398,688 |
| ធានារ៉ាប់រងខ្នាតតូច | 301,856 | 345,621 |
| សរុប | 1,043,565 | 952,759 |
"""


class CuratedAnswerTests(unittest.TestCase):
    def test_management_does_not_count_department_labels_as_people(self):
        source = chunk(
            "website_homepage_management_structure",
            text=(
                "រចនាសម្ព័ន្ធថ្នាក់ដឹកនាំ\nថ្នាក់ដឹកនាំ ន.ធ.ក. រួមមាន៖\n"
                "លោក ក - អគ្គនាយក\nលោកស្រី ខ - អគ្គនាយករង\n"
                "នាយកដ្ឋានស្រាវជ្រាវ\nនាយកដ្ឋានត្រួតពិនិត្យ"
            ),
        )
        answer = extract_management_answer([(1, source)])
        self.assertIn("1. លោក ក", answer)
        self.assertIn("2. លោកស្រី ខ", answer)
        self.assertNotIn("3.", answer)
        self.assertIn("មិនបង្ហាញឈ្មោះអ្នកដឹកនាំទេ", answer)

    def test_management_without_named_people_does_not_invent_a_list(self):
        source = chunk(
            "website_homepage_management_structure",
            text=("ថ្នាក់ដឹកនាំ ន.ធ.ក. រួមមាន៖\nនាយកដ្ឋានត្រួតពិនិត្យ"),
        )
        self.assertIsNone(extract_management_answer([(1, source)]))

    def test_company_counts_are_extracted_and_year_scoped(self):
        text = (
            "គិតត្រឹមឆ្នាំ២០២៥ ទីផ្សារធានារ៉ាប់រងកម្ពុជាមានក្រុមហ៊ុនធានារ៉ាប់រងសរុបចំនួន ៤០ "
            "ក្នុងនោះ៖ ក្រុមហ៊ុនធានារ៉ាប់រងអាយុជីវិតចំនួន ១៤។"
        )
        source = chunk(INSURANCE_COMPANY_COUNT_SOURCE_DOC_ID, text=text)
        results = [(1, source)]
        answer = extract_insurance_company_count_answer("ក្រុមហ៊ុនធានារ៉ាប់រងមានប៉ុន្មានឆ្នាំ2025?", results)
        self.assertEqual(answer, text)
        self.assertNotIn("៣៩", answer)
        answer = extract_insurance_company_count_answer(
            "ក្រុមហ៊ុនធានារ៉ាប់រងអាយុជីវិតមានប៉ុន្មានឆ្នាំ2025?", results
        )
        self.assertIn("១៤", answer)
        self.assertNotIn("៤០", answer)
        question = "ក្រុមហ៊ុនធានារ៉ាប់រងមានប៉ុន្មានឆ្នាំ2026?"
        self.assertIsNone(extract_insurance_company_count_answer(question, results))
        self.assertFalse(has_curated_source_candidate(question, [], [source]))

    def test_publication_contents_are_not_replaced_by_catalog(self):
        source = chunk("website_publication_catalog", text="របាយការណ៍ប្រចាំឆ្នាំ\n- របាយការណ៍២០២៥")
        self.assertIsNone(
            resolve_curated_source_answer("របាយការណ៍ប្រចាំឆ្នាំនិយាយអំពីអ្វី?", [(1, source)], 0.8)
        )

    def test_company_shortcut_does_not_answer_other_metrics(self):
        source = chunk(
            INSURANCE_COMPANY_COUNT_SOURCE_DOC_ID, text="គិតត្រឹមឆ្នាំ២០២៥ ក្រុមហ៊ុនធានារ៉ាប់រងសរុបចំនួន ៣៩។"
        )
        for question in (
            "ក្រុមហ៊ុនធានារ៉ាប់រងមានសាខាចំនួនប៉ុន្មាន?",
            "ក្រុមហ៊ុនធានារ៉ាប់រងមានបុព្វលាភប៉ុន្មាន?",
            "ក្រុមហ៊ុនធានារ៉ាប់រងមានចំនួនបណ្ណសន្យាប៉ុន្មាន?",
        ):
            self.assertIsNone(extract_insurance_company_count_answer(question, [(1, source)]))

    def test_fallback_search_uses_only_the_supplied_corpus(self):
        question = "ចំនួនបណ្ណសន្យារ៉ាប់រងមានការប្រែប្រួលដូចម្តេច?"
        corpus = [chunk(POLICY_COUNT_SOURCE_DOC_ID, text=POLICY_TABLE)]
        self.assertFalse(has_curated_source_candidate(question, [], []))
        self.assertTrue(has_curated_source_candidate(question, [], corpus))
        selected = augment_curated_context(question, [], [], corpus)
        self.assertEqual(selected[0][1], corpus[0])

    def test_policy_count_preserves_labels_values_and_decrease(self):
        question = "ចំនួនបណ្ណសន្យារ៉ាប់រងមានការប្រែប្រួលដូចម្តេច?"
        result = [(1, chunk(POLICY_COUNT_SOURCE_DOC_ID, text=POLICY_TABLE))]
        answer = extract_policy_count_answer(question, result)
        self.assertIsNotNone(answer)
        self.assertIn("ធានារ៉ាប់រងខ្នាតតូច", answer)
        self.assertIn("345,621", answer)
        self.assertIn("301,856", answer)
        self.assertIn("ថយចុះ", answer)
        self.assertNotIn("ធានរបង", answer)

    def test_premium_lookup_requires_the_requested_year(self):
        source = chunk(
            "website_homepage_gross_premium_statistics",
            text="2025 Total Gross Premium 367,048,905 USD",
        )
        self.assertIn("367,048,905", extract_gross_premium_answer("បុព្វលាភឆ្នាំ២០២៥", [(1, source)]))
        self.assertIsNone(extract_gross_premium_answer("បុព្វលាភឆ្នាំ២០២៤", [(1, source)]))
        self.assertIsNone(extract_gross_premium_answer("បុព្វលាភអាយុជីវិតឆ្នាំ២០២៥", [(1, source)]))
        self.assertIsNone(extract_gross_premium_answer("បុព្វលាភឆ្នាំ២០២៤និង២០២៥", [(1, source)]))

    def test_policy_counts_respect_single_year_and_missing_period(self):
        results = [(1, chunk(POLICY_COUNT_SOURCE_DOC_ID, text=POLICY_TABLE))]
        answer = extract_policy_count_answer("ចំនួនបណ្ណសន្យាធានារ៉ាប់រងឆ្នាំ2020?", results)
        self.assertIn("952,759", answer)
        self.assertNotIn("1,043,565", answer)
        self.assertIsNone(extract_policy_count_answer("ចំនួនបណ្ណសន្យាធានារ៉ាប់រងឆ្នាំ2026?", results))

    def test_curated_preference_retains_other_relevant_context(self):
        preferred = chunk(POLICY_COUNT_SOURCE_DOC_ID, text=POLICY_TABLE)
        other = chunk("other", text="ឯកសារបន្ថែម។")
        context = augment_curated_context("ចំនួនបណ្ណសន្យារ៉ាប់រង?", [(0.8, other)], [(1, preferred)])
        self.assertEqual([c for _, c in context], [preferred, other])
