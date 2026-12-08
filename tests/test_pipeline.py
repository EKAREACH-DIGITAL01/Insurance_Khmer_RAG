import queue
import unittest
from threading import Event
from unittest.mock import Mock, patch

from khmer_rag.generation.stream import GenerationTruncatedError
from khmer_rag.language import GREETING_RESPONSE_TEXT, INSUFFICIENT_EVIDENCE_TEXT
from khmer_rag.pipeline import INCOMPLETE_ANSWER_TEXT, run_pipeline_in_thread
from khmer_rag.runtime import ERROR_TEXT
from tests.test_retrieval import chunk


class PipelineTests(unittest.TestCase):
    @patch("khmer_rag.pipeline.count_tokens", return_value=None)
    @patch("khmer_rag.pipeline.choose_max_tokens_live", return_value=512)
    @patch("khmer_rag.pipeline.encode_query", return_value=([], 0.01))
    def test_unsupported_generated_number_does_not_enter_final_answer(self, *mocks):
        records = [chunk("source", text="ចំនួន ៣៩ នៅឆ្នាំ២០២៥។")]
        ranked = [(0.9, records[0])]
        with (
            patch("khmer_rag.pipeline.search_faiss", return_value=(ranked, 0.01)),
            patch("khmer_rag.pipeline.search_bm25", return_value=(ranked, 0.01)),
            patch("khmer_rag.pipeline.stream_answer", return_value=iter(["ចំនួន 82,541។"])),
        ):
            events = self.run_pipeline("តើស្ថិតិធានារ៉ាប់រងបង្ហាញអ្វីខ្លះ?", records)
        payload = events[-1][1]
        self.assertEqual(payload["answer"], INSUFFICIENT_EVIDENCE_TEXT)
        self.assertEqual(payload["source_results"], [])
        self.assertEqual(payload["verification"]["status"], "rejected_unsupported_numbers")

    def run_pipeline(self, question, records=()):
        output = queue.Queue()
        run_pipeline_in_thread(
            question, "test", Mock(), Mock(), {}, Mock(), Mock(), records, output, Event()
        )
        events = []
        while not output.empty():
            events.append(output.get_nowait())
        return events

    @patch("khmer_rag.pipeline.encode_query")
    def test_greeting_skips_retrieval_and_returns_no_sources(self, encode):
        events = self.run_pipeline("សួស្ដី")
        encode.assert_not_called()
        kind, payload = events[-1]
        self.assertEqual(kind, "canned_response")
        self.assertEqual(payload["answer"], GREETING_RESPONSE_TEXT)
        self.assertEqual(payload["results"], [])

    @patch("khmer_rag.pipeline.encode_query")
    def test_english_is_rejected_before_retrieval(self, encode):
        events = self.run_pipeline("What is insurance?")
        encode.assert_not_called()
        self.assertEqual(events[-1][1]["reason"], "not_khmer")

    @patch("khmer_rag.pipeline.encode_query", return_value=([], 0.01))
    @patch("khmer_rag.pipeline.search_faiss", return_value=([], 0.01))
    @patch("khmer_rag.pipeline.stream_answer")
    def test_empty_retrieval_declines_without_generation(self, stream, search, encode):
        events = self.run_pipeline("តើធានារ៉ាប់រងជាអ្វី?")
        stream.assert_not_called()
        self.assertEqual(events[-1][1]["reason"], "low_score")

    @patch("khmer_rag.pipeline.count_tokens", return_value=None)
    @patch("khmer_rag.pipeline.choose_max_tokens_live", return_value=512)
    @patch("khmer_rag.pipeline.encode_query", return_value=([], 0.01))
    def test_generated_answer_has_context_and_diagnostics(self, encode, tokens, count):
        records = [chunk("law", text="ធានារ៉ាប់រងជាកិច្ចសន្យា។")]
        ranked = [(0.9, records[0])]
        with (
            patch("khmer_rag.pipeline.search_faiss", return_value=(ranked, 0.01)),
            patch("khmer_rag.pipeline.search_bm25", return_value=(ranked, 0.01)),
            patch("khmer_rag.pipeline.stream_answer", return_value=iter(["ចម្លើយ", "។"])),
        ):
            events = self.run_pipeline("តើធានារ៉ាប់រងជាអ្វី?", records)
        self.assertEqual([value for kind, value in events if kind == "token"], ["ចម្លើយ", "។"])
        kind, result = events[-1]
        self.assertEqual(kind, "done")
        self.assertEqual(result["context_results"][0][1], records[0])
        self.assertEqual(result["best_score"], 0.9)
        self.assertIn("faiss", result["score_lookup"][records[0]["chunk_id"]])

    @patch("khmer_rag.pipeline.encode_query", side_effect=RuntimeError("index mismatch"))
    def test_failure_emits_safe_error_and_logs_exception_type(self, encode):
        with self.assertLogs("khmer_rag.pipeline", level="ERROR") as captured:
            events = self.run_pipeline("តើធានារ៉ាប់រងជាអ្វី?")
        self.assertEqual(events[-1], ("error", ERROR_TEXT))
        self.assertIn("RuntimeError", captured.output[0])
        self.assertNotIn("index mismatch", captured.output[0])

    @patch("khmer_rag.pipeline.count_tokens", return_value=None)
    @patch("khmer_rag.pipeline.choose_max_tokens_live", return_value=512)
    @patch("khmer_rag.pipeline.encode_query", return_value=([], 0.01))
    def test_typo_searches_both_forms_and_keeps_original_in_prompt(self, encode, tokens, count):
        question = "តើធានារាប់រងជាអ្វី?"
        records = [chunk("law", text="ធានារ៉ាប់រងជាកិច្ចសន្យា។")]
        ranked = [(0.9, records[0])]
        with (
            patch("khmer_rag.pipeline.search_faiss", return_value=(ranked, 0.01)),
            patch("khmer_rag.pipeline.search_bm25", return_value=(ranked, 0.01)) as bm25,
            patch("khmer_rag.pipeline.stream_answer", return_value=iter(["ចម្លើយ។"])) as stream,
        ):
            events = self.run_pipeline(question, records)
        self.assertEqual(encode.call_count, 2)
        self.assertEqual(bm25.call_count, 2)
        self.assertIn(question, stream.call_args.args[2])
        self.assertEqual(events[-1][1]["query_variants"][-1], "តើធានារ៉ាប់រងជាអ្វី?")

    @patch("khmer_rag.pipeline.count_tokens", return_value=None)
    @patch("khmer_rag.pipeline.choose_max_tokens_live", return_value=512)
    @patch("khmer_rag.pipeline.encode_query", return_value=([], 0.01))
    def test_strong_lexical_evidence_can_rescue_weak_dense_search(self, encode, tokens, count):
        records = [chunk("service", text="សេវាសាធារណៈឆ្នាំ២០២៥")]
        with (
            patch("khmer_rag.pipeline.search_faiss", return_value=([(0.2, records[0])], 0.01)),
            patch("khmer_rag.pipeline.search_bm25", return_value=([(20, records[0])], 0.01)),
            patch("khmer_rag.pipeline.stream_answer", return_value=iter(["ចម្លើយ។"])),
        ):
            events = self.run_pipeline("តើសេវាសាធារណៈឆ្នាំ2025មានអ្វីខ្លះ?", records)
        self.assertEqual(events[-1][0], "done")
        self.assertTrue(events[-1][1]["lexical_rescue"])
        self.assertEqual(events[-1][1]["best_score"], 0.2)

    @patch("khmer_rag.pipeline.count_tokens", return_value=None)
    @patch("khmer_rag.pipeline.choose_max_tokens_live", return_value=512)
    @patch("khmer_rag.pipeline.encode_query", return_value=([], 0.01))
    def test_truncated_answer_is_flagged_and_not_published_as_complete(self, encode, tokens, count):
        def partial_stream(*args):
            yield "ចម្លើយមិនទាន់ពេញលេញ"
            raise GenerationTruncatedError()

        records = [chunk("law", text="ធានារ៉ាប់រងជាកិច្ចសន្យា។")]
        ranked = [(0.9, records[0])]
        with (
            patch("khmer_rag.pipeline.search_faiss", return_value=(ranked, 0.01)),
            patch("khmer_rag.pipeline.search_bm25", return_value=(ranked, 0.01)),
            patch("khmer_rag.pipeline.stream_answer", side_effect=partial_stream),
        ):
            events = self.run_pipeline("តើធានារ៉ាប់រងជាអ្វី?", records)
        self.assertEqual(events[-1][0], "done")
        self.assertTrue(events[-1][1]["incomplete"])
        self.assertEqual(events[-1][1]["answer"], INCOMPLETE_ANSWER_TEXT)
        self.assertEqual(events[-1][1]["source_results"], [])
        self.assertIn(("token", "ចម្លើយមិនទាន់ពេញលេញ"), events)

    @patch("khmer_rag.pipeline.encode_query")
    def test_oversized_question_is_rejected_before_retrieval(self, encode):
        events = self.run_pipeline("ក" * 2001)
        encode.assert_not_called()
        self.assertEqual(events[-1][0], "error")
