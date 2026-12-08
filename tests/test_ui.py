import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from khmer_rag import storage
from khmer_rag.language import GREETING_RESPONSE_TEXT
from khmer_rag.ui import application
from tests.test_retrieval import chunk

ROOT = Path(__file__).resolve().parents[1]


class UITests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        folder = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(patch.object(storage, "DB_PATH", str(Path(folder) / "history.db")))
        self.generator = stack.enter_context(
            patch.object(application, "get_loaded_model", return_value="test-model")
        )
        stack.enter_context(patch.object(application, "create_generator_client"))
        stack.enter_context(
            patch.object(application, "load_embedding_model_info", return_value={"label": "test"})
        )
        stack.enter_context(patch.object(application, "load_embedding_model", return_value=None))
        stack.enter_context(patch.object(application, "load_index", return_value=None))
        stack.enter_context(patch.object(application, "load_metadata", return_value=[]))
        stack.enter_context(patch.object(application, "load_bm25_index", return_value=None))
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10)

    def test_greeting_persists_without_sources_or_action_row(self):
        self.app.run()
        self.assertEqual(len(self.app.exception), 0)
        self.app.session_state["pending_question"] = "សួស្ដី"
        self.app.run()
        self.assertEqual(len(self.app.exception), 0)
        messages = self.app.session_state["messages"]
        self.assertEqual(messages[-1]["answer"], GREETING_RESPONSE_TEXT)
        self.assertTrue(messages[-1]["no_sources"])
        html = "\n".join(element.value for element in self.app.markdown)
        self.assertNotIn('<div class="kc-actions">', html)
        self.assertNotIn('<div class="kc-sources-title">', html)
        self.assertEqual(storage.load_message(messages[-1]["id"])["answer"], GREETING_RESPONSE_TEXT)

    def test_diagnostics_can_open_without_generator(self):
        self.app.query_params["view"] = "diagnostics"
        self.app.query_params["msg"] = "missing"
        self.app.run()
        self.assertEqual(len(self.app.exception), 0)
        self.generator.assert_not_called()
        self.assertTrue(any("No diagnostics" in element.value for element in self.app.markdown))

    def test_normal_answer_has_four_actions_and_escaped_copy_payload(self):
        self.app.run()
        message = {
            "id": "normal-message",
            "question": "សំណួរ",
            "answer": 'ចម្លើយ "quoted" <button>។',
            "best_score": 0.9,
            "used_sources": [(1, chunk("law", source_url="https://irc.gov.kh/law.pdf"))],
            "all_results": [],
        }
        self.app.session_state["messages"] = [message]
        with patch("khmer_rag.ui.sources.publish_source_pdfs", return_value={}):
            self.app.run()
        self.assertEqual(len(self.app.exception), 0)
        action_row = next(
            element.value
            for element in self.app.markdown
            if '<div class="kc-actions">' in element.value
        )
        self.assertEqual(action_row.count("data-tip="), 4)
        self.assertIn("data-copy-b64=", action_row)
        self.assertNotIn("quoted", action_row)
        self.assertTrue(
            any("https://irc.gov.kh/law.pdf" in element.value for element in self.app.markdown)
        )

    def test_sign_in_gate_precedes_database_and_generator_access(self):
        from khmer_rag.ui import auth

        with (
            patch.object(auth, "AUTH_MODE", "oidc"),
            patch.object(auth.st, "user", {}),
            patch.object(storage, "init_db") as database,
        ):
            self.app.run()
        self.assertEqual(len(self.app.exception), 0)
        database.assert_not_called()
        self.generator.assert_not_called()
        self.assertTrue(any("Sign in" in button.label for button in self.app.button))

    def test_another_identity_cannot_open_diagnostics_or_send_feedback(self):
        from khmer_rag.ui import auth

        storage.init_db()
        conv = storage.create_conversation("private", owner_id="alice")
        storage.append_message(
            conv,
            {"id": "private-message", "question": "PRIVATE QUESTION", "answer": "private"},
            owner_id="alice",
        )
        claims = {
            "is_logged_in": True,
            "iss": "https://issuer.example",
            "sub": "bob",
            "exp": 9999999999,
        }
        with patch.object(auth, "AUTH_MODE", "oidc"), patch.object(auth.st, "user", claims):
            self.app.query_params["view"] = "diagnostics"
            self.app.query_params["msg"] = "private-message"
            self.app.run()
            self.assertEqual(len(self.app.exception), 0)
            self.assertTrue(any("No diagnostics" in element.value for element in self.app.markdown))
            self.app.query_params["feedback_msg"] = "private-message"
            self.app.query_params["feedback"] = "up"
            self.app.run()
        self.assertNotIn("feedback", storage.load_message("private-message", owner_id="alice"))

    def test_changing_identity_clears_previous_working_conversation(self):
        from khmer_rag.ui import auth

        self.app.run()
        self.app.session_state["messages"] = [{"id": "private", "answer": "previous user"}]
        claims = {
            "is_logged_in": True,
            "iss": "https://issuer.example",
            "sub": "bob",
            "exp": 9999999999,
        }
        with patch.object(auth, "AUTH_MODE", "oidc"), patch.object(auth.st, "user", claims):
            self.app.run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(self.app.session_state["messages"], [])

    def test_welcome_submission_is_persisted_and_rate_limited(self):
        from khmer_rag.ui import submission

        self.app.run()
        with patch.object(submission, "REQUESTS_PER_MINUTE", 1):
            self.app.text_input[0].set_value("សួស្ដី")
            next(b for b in self.app.button if b.label == "").click()
            self.app.run()
            self.assertEqual(len(self.app.exception), 0)
            self.assertEqual(len(self.app.session_state["messages"]), 1)
            self.app.text_input[0].set_value("សួស្ដី")
            next(b for b in self.app.button if b.label == "").click()
            self.app.run()
            self.assertEqual(len(self.app.session_state["messages"]), 1)
            self.assertTrue(self.app.warning)
