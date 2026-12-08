import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from khmer_rag.generation.client import choose_max_tokens_live, create_generator_client
from khmer_rag.generation.stream import (
    GenerationIncompleteError,
    GenerationTruncatedError,
    provider_options,
    stream_answer,
)
from khmer_rag.generation.verification import unsupported_numbers
from khmer_rag.language import GREETING_RESPONSE_TEXT, is_khmer_greeting
from khmer_rag.text import has_repetition_loop, normalize_answer_text


def delta(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class Stream:
    def __init__(self, items):
        self.items = items
        self.closed = False

    def __iter__(self):
        for item in self.items:
            if isinstance(item, Exception):
                raise item
            yield item
        yield SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop")])

    def close(self):
        self.closed = True


class GenerationTests(unittest.TestCase):
    def test_sdk_retries_are_disabled_and_timeout_is_bounded(self):
        client = create_generator_client(base_url="http://localhost:9999/v1", api_key="test")
        try:
            self.assertEqual(client.max_retries, 0)
            self.assertEqual(client.timeout.read, 90)
            self.assertEqual(client.timeout.connect, 10)
        finally:
            client.close()

    @patch("khmer_rag.generation.stream.USES_LOCAL_LLAMA_SERVER", False)
    def test_hosted_timeout_is_not_retried(self):
        client = Mock()
        client.chat.completions.create.side_effect = TimeoutError("temporary")
        with self.assertRaises(TimeoutError):
            list(stream_answer(client, "gemini-3.6-flash", "prompt", 8192, Event()))
        self.assertEqual(client.chat.completions.create.call_count, 1)

    @patch("khmer_rag.generation.stream.USES_LOCAL_LLAMA_SERVER", True)
    def test_quota_error_is_not_retried_even_locally(self):
        client = Mock()
        error = RuntimeError("quota")
        error.status_code = 429
        client.chat.completions.create.side_effect = error
        with self.assertRaises(RuntimeError):
            list(stream_answer(client, "local", "prompt", 512, Event()))
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_empty_stream_is_not_a_completed_answer(self):
        client = Mock()
        client.chat.completions.create.return_value = Stream([])
        with self.assertRaises(GenerationIncompleteError):
            list(stream_answer(client, "local", "prompt", 512, Event()))
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_disconnected_stream_without_stop_is_incomplete(self):
        client = Mock()
        response = Mock()
        response.__iter__ = Mock(return_value=iter([delta("ចម្លើយមិនទាន់ចប់")]))
        client.chat.completions.create.return_value = response
        with self.assertRaises(GenerationIncompleteError):
            list(stream_answer(client, "model", "prompt", 512, Event()))
        response.close.assert_called_once()

    @patch("khmer_rag.generation.stream.USES_LOCAL_LLAMA_SERVER", True)
    def test_explicit_hosted_evaluation_does_not_inherit_local_options(self):
        client = Mock()
        client.chat.completions.create.return_value = Stream([delta("ចម្លើយ។")])
        list(stream_answer(client, "gemini-3.6-flash", "prompt", 8192, Event(), local=False))
        self.assertNotIn("frequency_penalty", client.chat.completions.create.call_args.kwargs)

    @patch("khmer_rag.generation.client.USES_LOCAL_LLAMA_SERVER", False)
    @patch("khmer_rag.generation.client.count_tokens", return_value=None)
    def test_hosted_reasoning_has_separate_output_headroom(self, count):
        self.assertEqual(choose_max_tokens_live([]), 4096)
        self.assertEqual(choose_max_tokens_live([(1, {"text": "ក" * 10000})]), 8192)

    @patch("khmer_rag.generation.stream.env_value", return_value="low")
    def test_reasoning_option_only_applies_to_supported_gemini_models(self, env):
        self.assertEqual(provider_options("gemini-3.6-flash"), {"reasoning_effort": "low"})
        self.assertEqual(provider_options("gemini-2.5-flash"), {"reasoning_effort": "low"})
        self.assertEqual(provider_options("gemini-2.0-flash"), {})
        self.assertEqual(provider_options("other-model"), {})
        self.assertNotIn("reasoning_effort", provider_options("gemini-3.6-flash", local=True))

    @patch("khmer_rag.generation.stream.env_value", return_value="invalid")
    def test_invalid_reasoning_option_fails_before_api_call(self, env):
        with self.assertRaises(ValueError):
            provider_options("gemini-3.6-flash")

    def test_novel_numbers_are_rejected_not_corrected_by_guessing(self):
        context = [(1, {"text": "ចំនួន ៣៩ នៅឆ្នាំ២០២៥", "metadata": {}})]
        self.assertTrue(unsupported_numbers("ចំនួន 82,541 នៅឆ្នាំ២០២៦", context))
        self.assertEqual(unsupported_numbers("1. ចំនួន 39 នៅឆ្នាំ2025។", context), [])

    def test_numeric_check_preserves_decimal_and_digit_equivalence(self):
        context = [(1, {"text": "កម្រៃ ១,២៣៤.៥០ ដុល្លារ", "metadata": {}})]
        self.assertEqual(unsupported_numbers("កម្រៃ 1234.5 ដុល្លារ។", context), [])

    @patch("khmer_rag.generation.client.count_tokens", return_value=None)
    def test_hosted_output_budget_allows_khmer_paragraphs(self, count):
        budget = choose_max_tokens_live([(1, {"text": "ធានារ៉ាប់រង" * 160})])
        self.assertGreater(budget, 512)
        self.assertLessEqual(budget, 4096)

    @patch("khmer_rag.generation.client.SERVER_CTX_SIZE", 1000)
    @patch("khmer_rag.generation.client.count_tokens", return_value=None)
    def test_output_budget_never_exceeds_remaining_context(self, count):
        self.assertEqual(choose_max_tokens_live([], prompt_tokens=700), 44)
        with self.assertRaises(ValueError):
            choose_max_tokens_live([], prompt_tokens=1000)

    def test_output_truncation_is_reported_without_retry(self):
        client = Mock()
        ending = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")])
        response = Stream([delta("ចម្លើយ"), ending])
        client.chat.completions.create.return_value = response
        with self.assertRaises(GenerationTruncatedError):
            list(stream_answer(client, "test", "prompt", 512, Event()))
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertTrue(response.closed)

    def test_repetition_detected_before_display_cleanup(self):
        repeated = "ក្រុមហ៊ុនធានារ៉ាប់រងត្រូវមានអាជ្ញាប័ណ្ណដើម្បីធ្វើប្រតិបត្តិការ។ " * 10
        self.assertTrue(has_repetition_loop(repeated))

    def test_cleanup_preserves_last_item_without_final_punctuation(self):
        text = "ធានារ៉ាប់រងមានច្រើនប្រភេទដែលរួមមានប្រភេទដូចខាងក្រោម។\n1. អាយុជីវិត\n2. ទូទៅ"
        self.assertEqual(normalize_answer_text(text), text)

    def test_spelling_cleanup_does_not_reclassify_insurance_types(self):
        self.assertEqual(normalize_answer_text("ធានរបងឯកជន"), "ធានារ៉ាប់រងឯកជន")

    def test_khmer_greetings_but_not_greeting_with_question(self):
        for text in ("សួស្ដី", "ជម្រាបសួរ", "សួស្តីបាទ!", "សូមជម្រាបសួរ"):
            self.assertTrue(is_khmer_greeting(text), text)
        self.assertFalse(is_khmer_greeting("សួស្តី តើធានារ៉ាប់រងជាអ្វី?"))
        self.assertEqual(
            GREETING_RESPONSE_TEXT,
            "ជម្រាបសួរ! ខ្ញុំជាជំនួយការធានារ៉ាប់រងកម្ពុជា។ តើលោក/លោកស្រី មានចម្ងល់អ្វីខ្លះដែរទាក់ទងនឹងការធានារ៉ាប់រង?",
        )

    def test_generated_source_footer_is_removed(self):
        answer = "ចម្លើយត្រឹមត្រូវ។\nSources:\nhttps://example.com\nចម្លើយបន្ថែម។"
        self.assertEqual(normalize_answer_text(answer), "ចម្លើយត្រឹមត្រូវ។")

    def test_gemini_request_has_no_frequency_penalty(self):
        client = Mock()
        response = Stream([delta("ចម្លើយ។")])
        client.chat.completions.create.return_value = response
        with patch("khmer_rag.generation.stream.USES_LOCAL_LLAMA_SERVER", False):
            self.assertEqual(
                list(stream_answer(client, "test", "prompt", 512, Event())), ["ចម្លើយ។"]
            )
        self.assertNotIn("frequency_penalty", client.chat.completions.create.call_args.kwargs)
        self.assertTrue(response.closed)

    def test_local_generator_keeps_repetition_penalty(self):
        client = Mock()
        client.chat.completions.create.return_value = Stream([delta("ចម្លើយ។")])
        with patch("khmer_rag.generation.stream.USES_LOCAL_LLAMA_SERVER", True):
            list(stream_answer(client, "local", "prompt", 512, Event()))
        self.assertIn("frequency_penalty", client.chat.completions.create.call_args.kwargs)

    @patch("khmer_rag.generation.stream.USES_LOCAL_LLAMA_SERVER", True)
    @patch("khmer_rag.generation.stream.GEN_RETRY_BACKOFF", 0)
    def test_retry_before_first_output_closes_failed_stream(self):
        client = Mock()
        failed = Stream([RuntimeError("temporary")])
        success = Stream([delta("ចម្លើយ។")])
        client.chat.completions.create.side_effect = [failed, success]
        self.assertEqual(list(stream_answer(client, "test", "prompt", 512, Event())), ["ចម្លើយ។"])
        self.assertTrue(failed.closed and success.closed)
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_partial_output_is_never_retried(self):
        client = Mock()
        response = Stream([delta("ចម្លើយ"), RuntimeError("interrupted")])
        client.chat.completions.create.return_value = response
        iterator = stream_answer(client, "test", "prompt", 512, Event())
        self.assertEqual(next(iterator), "ចម្លើយ")
        with self.assertRaises(RuntimeError):
            next(iterator)
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertTrue(response.closed)

    def test_cancellation_closes_active_stream(self):
        client = Mock()
        response = Stream([delta("a"), delta("b")])
        client.chat.completions.create.return_value = response
        stop = Event()
        iterator = stream_answer(client, "test", "prompt", 512, stop)
        self.assertEqual(next(iterator), "a")
        stop.set()
        self.assertEqual(list(iterator), [])
        self.assertTrue(response.closed)
