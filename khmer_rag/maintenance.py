"""Create a consistent SQLite backup, including committed WAL transactions."""

import argparse
import os
import sqlite3
from pathlib import Path


def backup_database(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_file():
        raise FileNotFoundError("Source database does not exist")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a new file with private permissions; never overwrite a previous backup.
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        reader = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
        try:
            writer = sqlite3.connect(str(destination))
            try:
                reader.backup(writer)
                if writer.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise ValueError("Backup integrity check failed")
            finally:
                writer.close()
        finally:
            reader.close()
    except Exception:
        destination.unlink()
        raise
    return destination


def main():
    from khmer_rag.bootstrap import configure_runtime

    configure_runtime()
    from khmer_rag.config import CHAT_DB_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", type=Path, default=Path(CHAT_DB_PATH))
    args = parser.parse_args()
    print(backup_database(args.source, args.destination))


if __name__ == "__main__":
    main()
