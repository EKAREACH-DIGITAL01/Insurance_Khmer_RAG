import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from khmer_rag.api_budget import RequestBudget, RequestPacer, api_error_details
from khmer_rag.ingestion.dataset import write_json
from khmer_rag.ingestion.ocr import validate_batch
from khmer_rag.ingestion.repairs import reviewed_pages, sha256


class BudgetTests(unittest.TestCase):
    def test_allowlisted_quota_details_support_both_client_envelopes(self):
        error = {
            "status": "RESOURCE_EXHAUSTED",
            "message": "DO NOT LOG: api-key=secret prompt=private",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaValue": "20",
                            "quotaDimensions": {
                                "consumer": "private-project",
                                "model": "gemini-test",
                            },
                            "description": "api-key=secret",
                        }
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "42.5s"},
                {"@type": "unknown", "message": "private"},
            ],
        }
        native = SimpleNamespace(code=429, details={"error": error})
        compatible = SimpleNamespace(status_code=429, body=[{"error": error}])
        expected = {
            "http_status": 429,
            "provider_status": "RESOURCE_EXHAUSTED",
            "retry_delay_seconds": 42.5,
            "quota_violations": [
                {
                    "metric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                    "id": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                    "limit": 20,
                }
            ],
        }
        self.assertEqual(api_error_details(native), expected)
        self.assertEqual(api_error_details(compatible), expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            budget = RequestBudget(path, "key", 3)
            budget.reserve("test")
            self.assertEqual(budget.fail(native), expected)
            self.assertTrue(budget.data["quota_stopped"])
            self.assertNotIn("private", path.read_text())
            self.assertNotIn("secret", path.read_text())

    def test_error_diagnostics_ignore_malformed_and_sensitive_fields(self):
        for body in (None, "key=secret", [None], {"error": None}, {"details": "secret"}):
            self.assertEqual(api_error_details(SimpleNamespace(body=body)), {"http_status": None})
        error = SimpleNamespace(
            code="RESOURCE_EXHAUSTED",
            details={
                "details": [
                    None,
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "secret"},
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            None,
                            {
                                "quotaMetric": "https://example.com?key=secret",
                                "quotaId": "AIza-secret",
                                "quotaValue": True,
                            },
                        ],
                    },
                ]
            },
        )
        self.assertEqual(api_error_details(error), {"http_status": None})

    def test_request_pacing_waits_only_until_next_start(self):
        with (
            patch(
                "khmer_rag.api_budget.time.monotonic", side_effect=[100, 100, 105, 165, 240, 240]
            ),
            patch("khmer_rag.api_budget.time.sleep") as sleep,
        ):
            pacer = RequestPacer(65)
            pacer.wait()
            pacer.wait()
            pacer.wait()
            sleep.assert_called_once_with(60)
        for invalid in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                RequestPacer(invalid)

    def test_failures_consume_budget_and_resume_preserves_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            budget = RequestBudget(path, "test-key", 1)
            budget.reserve("test")
            budget.finish("timeout")
            with self.assertRaises(ValueError):
                RequestBudget(path, "test-key", 1).reserve("again")
            with self.assertRaises(ValueError):
                RequestBudget(path, "another-key", 1)
            with self.assertRaises(ValueError):
                RequestBudget(path, "test-key", 2)

    def test_quota_latch_survives_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            budget = RequestBudget(path, "test-key", 60)
            budget.reserve("test")
            budget.finish("quota", 429)
            with self.assertRaises(ValueError):
                RequestBudget(path, "test-key", 60).reserve("again")


class RepairTests(unittest.TestCase):
    def test_batch_rejects_wrong_missing_and_duplicate_pages(self):
        page = dict(document_id="a", page=1, raw_text="text", blank=False, unreadable=False)
        batch = [("a", 1, "empty_ocr", {})]
        self.assertEqual(validate_batch({"pages": [page]}, batch)[("a", 1)], page)
        for pages in ([], [page, page], [{**page, "page": 2}], [{**page, "document_id": "b"}]):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                validate_batch({"pages": pages}, batch)

    def test_batch_rejects_invalid_types_and_contradictory_blank_flag(self):
        page = dict(document_id="a", page=1, raw_text="text", blank=False, unreadable=False)
        batch = [("a", 1, "empty_ocr", {})]
        malformed = [
            None,
            [],
            {"pages": None},
            {"pages": [None]},
            {"pages": [{**page, "page": True}]},
            {"pages": [{**page, "blank": True}]},
            {"pages": [{**page, "unreadable": "false"}]},
            {"pages": [{k: v for k, v in page.items() if k != "blank"}]},
        ]
        for data in malformed:
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_batch(data, batch)

    def test_pending_and_modified_repairs_cannot_be_imported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.pdf"
            source.write_bytes(b"test-pdf")
            page = root / "document" / "page_0001.json"
            data = {
                "document_id": "document",
                "page": 1,
                "raw_text": "Reviewed text",
                "finish_reason": "STOP",
                "unreadable": False,
            }
            write_json(page, data)
            entry = {
                "document_id": "document",
                "page": 1,
                "decision": "include",
                "source_pdf_sha256": sha256(source),
                "repair_sha256": sha256(page),
            }
            write_json(root / "review.json", {"pages": [entry]})
            self.assertEqual(
                reviewed_pages(root, "document", source)[1]["raw_text"], "Reviewed text"
            )
            write_json(page, {**data, "raw_text": "Unreviewed modification"})
            with self.assertRaises(ValueError):
                reviewed_pages(root, "document", source)
            write_json(page, data)
            entry["decision"] = "pending"
            write_json(root / "review.json", {"pages": [entry]})
            with self.assertRaises(ValueError):
                reviewed_pages(root, "document", source)
