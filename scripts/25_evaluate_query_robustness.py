#!/usr/bin/env python3
"""Check Khmer typo retrieval against the local corpus, without a generator."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from khmer_rag.bootstrap import configure_runtime

configure_runtime()

from rank_bm25 import BM25Okapi

from khmer_rag.answers import augment_curated_context, has_curated_source_candidate
from khmer_rag.config import OUT_OF_DOMAIN_THRESHOLD
from khmer_rag.ingestion.indexing import resolve_index_directory
from khmer_rag.language import khmer_aware_tokenize
from khmer_rag.retrieval.context import select_context_chunks
from khmer_rag.retrieval.evidence import complete_service_page, rank_evidence
from khmer_rag.retrieval.query import lexical_evidence_matches, prepare_query
from khmer_rag.retrieval.search import (
    encode_query,
    merge_query_results,
    reciprocal_rank_fusion,
    search_bm25,
    search_faiss,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true", help="Use cached BGE-M3 and FAISS too")
    parser.add_argument("--index-dir", type=Path)
    args = parser.parse_args()
    folder = args.index_dir or resolve_index_directory(ROOT / "vector_db")
    chunks = json.loads((folder / "khmer_insurance_metadata.json").read_text())
    cases = json.loads((ROOT / "tests/fixtures/khmer_query_cases.json").read_text())
    bm25 = BM25Okapi([khmer_aware_tokenize(c.get("embedding_text") or c["text"]) for c in chunks])
    model = index = info = None
    if args.dense:
        import faiss
        from sentence_transformers import SentenceTransformer

        faiss.omp_set_num_threads(1)
        info = json.loads((folder / "embedding_model_info.json").read_text())
        print("Loading cached BGE-M3 (no downloads).", flush=True)
        model = SentenceTransformer(info["hf_id"], device="cpu", local_files_only=True)
        index = faiss.read_index(str(folder / "khmer_insurance.index"))
        if index.ntotal != len(chunks):
            raise ValueError("FAISS and metadata contain different chunk counts")

    def retrieve(variants):
        lexical = merge_query_results([search_bm25(q, bm25, chunks)[0] for q in variants])
        dense = []
        if model is not None:
            dense = merge_query_results(
                [search_faiss(encode_query(q, model, info)[0], index, chunks)[0] for q in variants]
            )
        question = variants[-1]
        fused = rank_evidence(question, reciprocal_rank_fusion([dense, lexical]))
        context = augment_curated_context(question, select_context_chunks(fused), fused, chunks)
        context = complete_service_page(context, chunks)
        passed_gate = (
            not args.dense
            or (dense and dense[0][0] >= OUT_OF_DOMAIN_THRESHOLD)
            or has_curated_source_candidate(question, dense + lexical, chunks)
            or any(lexical_evidence_matches(question, c) for _, c in lexical[:3])
        )
        return {c["metadata"]["document_id"] for _, c in context} if passed_gate else set()

    total = baseline_hits = repaired_hits = 0
    for case in cases:
        for question in [case["question"], *case["variants"]]:
            baseline = case["expected_doc"] in retrieve((question,))
            variants = prepare_query(question)
            improved = case["expected_doc"] in retrieve(variants)
            total += 1
            baseline_hits += baseline
            repaired_hits += improved
            print(
                f"{'PASS' if improved else 'FAIL'} {case['label']}: "
                f"original={baseline}, repaired={improved}, variants={len(variants)}",
                flush=True,
            )
    print(
        f"Expected source in selected context: original {baseline_hits}/{total}; "
        f"with query repair {repaired_hits}/{total}."
    )
    print("This measures retrieval on a small regression set, not generated-answer accuracy.")
    return int(repaired_hits != total)


if __name__ == "__main__":
    raise SystemExit(main())
