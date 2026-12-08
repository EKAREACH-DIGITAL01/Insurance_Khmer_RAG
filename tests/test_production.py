import queue
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from khmer_rag import runtime, storage
from khmer_rag.access import owner_from_claims
from khmer_rag.preflight import configuration_errors


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = str(Path(folder) / "history.db")
        self.enterContext(patch.object(storage, "DB_PATH", self.path))
        storage.init_db()

    def test_every_history_operation_enforces_ownership(self):
        conv = storage.create_conversation("private", owner_id="alice")
        storage.append_message(conv, {"id": "secret", "answer": "private"}, owner_id="alice")
        self.assertEqual(storage.list_conversations(owner_id="bob"), [])
        self.assertEqual(storage.load_messages(conv, owner_id="bob"), [])
        self.assertIsNone(storage.load_message("secret", owner_id="bob"))
        self.assertFalse(storage.record_feedback("secret", "up", owner_id="bob"))
        storage.rename_conversation(conv, "stolen", owner_id="bob")
        storage.delete_conversation(conv, owner_id="bob")
        with self.assertRaises(PermissionError):
            storage.append_message(conv, {"id": "injected"}, owner_id="bob")
        self.assertEqual(storage.list_conversations(owner_id="alice")[0]["title"], "private")
        self.assertEqual(len(storage.load_messages(conv, owner_id="alice")), 1)
        self.assertTrue(storage.record_feedback("secret", "up", owner_id="alice"))
        storage.delete_conversation(conv, owner_id="alice")
        self.assertIsNone(storage.load_message("secret", owner_id="alice"))

    def test_production_never_defaults_to_local_history(self):
        with patch.object(storage, "PRODUCTION", True):
            for owner in (None, "", "local"):
                with self.assertRaises(PermissionError):
                    storage.list_conversations(owner_id=owner)

    def test_existing_database_migrates_without_giving_history_to_oidc_users(self):
        legacy = str(Path(self.path).with_name("legacy.db"))
        with sqlite3.connect(legacy) as conn:
            conn.execute(
                "CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
            )
            conn.execute("INSERT INTO conversations VALUES ('old', 'original', 1, 1)")
        with patch.object(storage, "DB_PATH", legacy):
            storage.init_db()
            storage.init_db()
            self.assertEqual(storage.list_conversations()[0]["title"], "original")
            self.assertEqual(storage.list_conversations(owner_id="oidc:new"), [])

    def reserve(self, owner="alice", now=100000, **overrides):
        limits = {"per_minute": 2, "per_day": 3, "global_per_day": 4, **overrides}
        return storage.reserve_request(owner, now=now, **limits)

    def test_rolling_limits_survive_reinitialization_and_expire(self):
        self.assertTrue(self.reserve())
        self.assertTrue(self.reserve())
        storage.init_db()
        self.assertFalse(self.reserve())
        self.assertTrue(self.reserve(now=100061))
        self.assertFalse(self.reserve(now=100122))
        self.assertTrue(self.reserve(owner="bob", now=100123))
        self.assertFalse(self.reserve(owner="carol", now=100124))
        self.assertTrue(self.reserve(now=200000))

    def test_concurrent_requests_cannot_overrun_limit(self):
        with ThreadPoolExecutor(max_workers=8) as executor:
            admitted = list(executor.map(lambda _: self.reserve(per_minute=3), range(12)))
        self.assertEqual(sum(admitted), 3)

    def test_concurrent_messages_keep_unique_positions(self):
        conv = storage.create_conversation("parallel", owner_id="alice")

        def append(i):
            storage.append_message(conv, {"id": str(i)}, owner_id="alice")

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(append, range(12)))
        with sqlite3.connect(self.path) as conn:
            positions = conn.execute("SELECT position FROM messages ORDER BY position").fetchall()
        self.assertEqual(positions, [(i,) for i in range(12)])


class IdentityTests(unittest.TestCase):
    def claims(self, **overrides):
        return {
            "is_logged_in": True,
            "iss": "https://issuer.example",
            "sub": "123",
            "exp": 2000,
            **overrides,
        }

    def test_identity_is_stable_and_issuer_scoped(self):
        owner = owner_from_claims(self.claims(email="old@example.com"), now=1000)
        self.assertEqual(owner, owner_from_claims(self.claims(email="new@example.com"), now=1000))
        self.assertNotEqual(
            owner, owner_from_claims(self.claims(iss="https://other.example"), now=1000)
        )
        self.assertNotIn("123", owner.removeprefix("oidc:"))

    def test_missing_expired_and_unverified_claims_are_denied(self):
        for change in (
            {"is_logged_in": False},
            {"sub": ""},
            {"iss": None},
            {"exp": None},
            {"exp": 1000},
        ):
            with self.subTest(change=change), self.assertRaises(PermissionError):
                owner_from_claims(self.claims(**change), now=1000)
        for change in (
            {},
            {"email_verified": "true"},
            {"email_verified": True, "email": "other@example.com"},
        ):
            with self.subTest(change=change), self.assertRaises(PermissionError):
                owner_from_claims(
                    self.claims(**{"email": "allowed@example.com", **change}),
                    {"allowed@example.com"},
                    now=1000,
                )
        self.assertTrue(
            owner_from_claims(
                self.claims(email="Allowed@example.com", email_verified=True),
                {"allowed@example.com"},
                now=1000,
            ).startswith("oidc:")
        )


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(runtime, "_slots", threading.BoundedSemaphore(1)))
        self.timer = self.enterContext(patch.object(runtime, "Timer"))
        self.output = queue.Queue()
        self.stop = threading.Event()

    def test_busy_worker_does_not_start_and_slot_is_released(self):
        runtime._slots.acquire()
        target = Mock()
        runtime.run_bounded_pipeline(target, (self.output, self.stop))
        target.assert_not_called()
        self.assertEqual(self.output.get_nowait(), ("error", runtime.BUSY_TEXT))
        runtime._slots.release()
        runtime.run_bounded_pipeline(target, (self.output, self.stop))
        target.assert_called_once()
        self.assertTrue(runtime._slots.acquire(blocking=False))
        runtime._slots.release()

    def test_timeout_signals_stop_and_retains_slot_until_worker_exits(self):
        def target(*args):
            self.timer.call_args.args[1]()
            self.assertTrue(self.stop.is_set())
            self.assertFalse(runtime._slots.acquire(blocking=False))

        runtime.run_bounded_pipeline(target, (self.output, self.stop))
        self.assertEqual(self.output.get_nowait(), ("error", runtime.TIMEOUT_TEXT))
        self.assertTrue(runtime._slots.acquire(blocking=False))
        runtime._slots.release()
        self.timer.return_value.cancel.assert_called_once()

    def test_exception_is_redacted_and_worker_capacity_recovers(self):
        with self.assertLogs("khmer_rag.runtime", "ERROR") as captured:
            runtime.run_bounded_pipeline(
                Mock(side_effect=RuntimeError("secret-token")), (self.output, self.stop)
            )
        self.assertEqual(self.output.get_nowait(), ("error", runtime.ERROR_TEXT))
        self.assertNotIn("secret-token", str(captured.output))
        self.assertTrue(runtime._slots.acquire(blocking=False))
        runtime._slots.release()


class PreflightTests(unittest.TestCase):
    def settings(self, **overrides):
        return SimpleNamespace(
            **{
                "AUTH_MODE": "oidc",
                "PRODUCTION": True,
                "LLAMA_SERVER_URL": "https://provider.example/v1",
                "USES_LOCAL_LLAMA_SERVER": False,
                "GENERATOR_MODEL": "deployed-model",
                "GENERATOR_API_KEY": "secret",
                "EMBEDDING_LOCAL_FILES_ONLY": True,
                "CHAT_DB_PATH": "/app/storage/chat_history.db",
                **overrides,
            }
        )

    def auth(self, **overrides):
        return {
            "client_id": "client",
            "client_secret": "secret",
            "cookie_secret": "x" * 32,
            "redirect_uri": "https://chat.example/oauth2callback",
            "server_metadata_url": "https://issuer.example/.well-known/openid-configuration",
            **overrides,
        }

    def test_complete_configuration_passes(self):
        self.assertEqual(configuration_errors(self.settings(), self.auth()), [])

    def test_unsafe_configuration_fails_closed(self):
        for change in (
            {"AUTH_MODE": "local"},
            {"GENERATOR_MODEL": ""},
            {"GENERATOR_API_KEY": ""},
            {"EMBEDDING_LOCAL_FILES_ONLY": False},
            {"CHAT_DB_PATH": "relative.db"},
            {"LLAMA_SERVER_URL": "http://provider.example/v1"},
            {"LLAMA_SERVER_URL": "https://key:secret@provider.example/v1"},
        ):
            with self.subTest(change=change):
                self.assertTrue(configuration_errors(self.settings(**change), self.auth()))
        for auth in (
            None,
            self.auth(cookie_secret="short"),
            self.auth(redirect_uri="http://localhost/oauth2callback"),
            self.auth(redirect_uri="https://chat.example/wrong"),
        ):
            self.assertTrue(configuration_errors(self.settings(), auth))


class BackupTests(unittest.TestCase):
    def test_backup_includes_committed_wal_and_refuses_overwrite(self):
        from khmer_rag.maintenance import backup_database

        with tempfile.TemporaryDirectory() as folder:
            source, destination = Path(folder) / "live.db", Path(folder) / "copy.db"
            with sqlite3.connect(source) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("CREATE TABLE sample (value TEXT)")
                conn.execute("INSERT INTO sample VALUES ('committed')")
                conn.commit()
                backup_database(source, destination)
            with sqlite3.connect(destination) as restored:
                self.assertEqual(
                    restored.execute("SELECT value FROM sample").fetchone()[0], "committed"
                )
                self.assertEqual(restored.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            with self.assertRaises(FileExistsError):
                backup_database(source, destination)
            self.assertEqual(destination.stat().st_mode & 0o777, 0o600)


class BundleTests(unittest.TestCase):
    def test_modified_or_wrong_index_is_rejected(self):
        import hashlib
        import json

        from khmer_rag.preflight import verify_bundle

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            index = root / "release"
            index.mkdir()
            artifact = index / "data.json"
            artifact.write_text("original")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "directory": "release",
                        "files": {"data.json": hashlib.sha256(b"original").hexdigest()},
                    }
                )
            )
            verify_bundle(index, manifest)
            artifact.write_text("changed")
            with self.assertRaises(ValueError):
                verify_bundle(index, manifest)
            with self.assertRaises(ValueError):
                verify_bundle(root, manifest)
