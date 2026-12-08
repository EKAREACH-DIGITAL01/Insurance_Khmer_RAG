"""Release/startup checks. No inference requests or automatic model downloads."""

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit


def configuration_errors(settings, auth=None):
    errors = []
    if settings.AUTH_MODE not in {"local", "oidc"}:
        errors.append("AUTH_MODE must be local or oidc")
    url = urlsplit(settings.LLAMA_SERVER_URL)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        errors.append(
            "GENERATOR_BASE_URL must be an HTTP(S) URL without credentials, query or fragment"
        )
    if settings.PRODUCTION:
        if settings.AUTH_MODE != "oidc":
            errors.append("Production requires AUTH_MODE=oidc")
        if not settings.USES_LOCAL_LLAMA_SERVER and url.scheme != "https":
            errors.append("Hosted generators require HTTPS in production")
        if not settings.GENERATOR_MODEL:
            errors.append("Production requires an explicit GENERATOR_MODEL")
        if not settings.USES_LOCAL_LLAMA_SERVER and not settings.GENERATOR_API_KEY:
            errors.append("A hosted generator API key is required")
        if not settings.EMBEDDING_LOCAL_FILES_ONLY:
            errors.append("Production requires EMBEDDING_LOCAL_FILES_ONLY=true")
        if not Path(settings.CHAT_DB_PATH).is_absolute():
            errors.append("CHAT_DB_PATH must be absolute in production")
        if not auth:
            errors.append("Configure OIDC in .streamlit/secrets.toml (see the example)")
        else:
            for key in (
                "client_id",
                "client_secret",
                "server_metadata_url",
                "redirect_uri",
                "cookie_secret",
            ):
                if not isinstance(auth.get(key), str) or not auth[key].strip():
                    errors.append(f"OIDC setting {key} is required")
            if len(auth.get("cookie_secret", "")) < 32:
                errors.append("OIDC cookie_secret must contain at least 32 characters")
            for key in ("redirect_uri", "server_metadata_url"):
                parsed = urlsplit(auth.get(key, ""))
                if (
                    parsed.scheme != "https"
                    or not parsed.hostname
                    or parsed.username
                    or parsed.password
                ):
                    errors.append(f"OIDC {key} must use HTTPS")
            if not urlsplit(auth.get("redirect_uri", "")).path.endswith("/oauth2callback"):
                errors.append("OIDC redirect_uri must end with /oauth2callback")
    return errors


def read_auth(root):
    path = Path(root) / ".streamlit" / "secrets.toml"
    return tomllib.loads(path.read_text()).get("auth", {}) if path.exists() else {}


def check_database(path):
    """Check the mounted directory without creating or changing chat history."""
    directory = Path(path).parent
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as folder:
        conn = sqlite3.connect(str(Path(folder) / "probe.db"))
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE probe (id INTEGER)")
            conn.commit()
        finally:
            conn.close()
    if Path(path).exists() and not os.access(path, os.R_OK | os.W_OK):
        raise ValueError("Chat database is not readable and writable")


def verify_bundle(directory, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    if Path(directory).name != manifest["directory"]:
        raise ValueError("Selected index does not match the release manifest")
    for name, expected in manifest["files"].items():
        path = Path(directory) / name
        if (
            path.parent != Path(directory)
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("Index artifact does not match its release hash")


def main(argv=None):
    from khmer_rag.bootstrap import configure_runtime

    configure_runtime()
    from khmer_rag import config
    from khmer_rag.ingestion.indexing import resolve_index_directory, validate_index

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", action="store_true", help="Load cached embeddings and verify a query vector"
    )
    parser.add_argument(
        "--provider",
        action="store_true",
        help="Verify the configured model via GET /models; no generation",
    )
    args = parser.parse_args(argv)
    try:
        errors = configuration_errors(config, read_auth(config.PROJECT_ROOT))
        if errors:
            for error in errors:
                print(f"FAIL: {error}")
            return 1
        directory = resolve_index_directory(
            config.VECTOR_DB_ROOT, config.ACTIVE_EMBEDDING_MODEL_DIR
        )
        if config.PRODUCTION:
            verify_bundle(directory, config.PROJECT_ROOT / "deploy" / "index-manifest.json")
        result = validate_index(directory)
        info = json.loads((directory / "embedding_model_info.json").read_text())
        if info.get("trust_remote_code"):
            raise ValueError("Production artifacts must not require remote executable model code")
        check_database(config.CHAT_DB_PATH)
        if args.models:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                info["hf_id"],
                device="cpu",
                local_files_only=True,
                revision=os.getenv("EMBEDDING_REVISION") or info.get("revision"),
            )
            vector = model.encode(["តើធានារ៉ាប់រងជាអ្វី?"], normalize_embeddings=True)
            if vector.shape != (1, result["dimension"]):
                raise ValueError("Cached embedding model does not match the index dimension")
        if args.provider:
            from khmer_rag.generation.client import create_generator_client

            with create_generator_client(
                base_url=config.LLAMA_SERVER_URL, api_key=config.GENERATOR_API_KEY
            ) as client:
                models = {item.id for item in client.models.list().data}
            if config.GENERATOR_MODEL not in models:
                raise ValueError("Configured generator model was not advertised by the provider")
        print(
            json.dumps(
                {
                    "status": "ok",
                    "index": directory.name,
                    **result,
                    "cached_model_checked": args.models,
                    "provider_checked": args.provider,
                }
            )
        )
        return 0
    except Exception as exc:
        # Provider exceptions may contain credentials or private request details.
        print(
            f"FAIL: preflight could not complete ({type(exc).__name__}). Check configuration and artifacts."
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
