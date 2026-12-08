#!/usr/bin/env python3
"""Build a resumable candidate BGE index locally; activation is a separate command."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from khmer_rag.bootstrap import configure_runtime

configure_runtime()

from khmer_rag.ingestion.indexing import activate_index, build_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--baseline", type=Path, default=ROOT / "vector_db/BAAI-BGE-M3")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    if args.activate:
        activate_index(ROOT / "vector_db", args.output)
    elif args.chunks:
        build_index(args.chunks, args.baseline, args.output, args.device, args.batch_size)
    else:
        parser.error("Supply --chunks to build, or --activate after evaluating the index")


if __name__ == "__main__":
    main()
