#!/usr/bin/env python3
"""Prepare versioned chunks and an extraction audit without changing the active index."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from khmer_rag.ingestion.dataset import build_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT / "vector_db/BAAI-BGE-M3")
    parser.add_argument(
        "--repairs", type=Path, help="Overlay directory with a hash-bound review.json"
    )
    args = parser.parse_args()
    report = build_dataset(ROOT, args.baseline, args.output, repairs=args.repairs)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in {"documents", "issues", "excluded_pages", "raw_file_inventory"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
