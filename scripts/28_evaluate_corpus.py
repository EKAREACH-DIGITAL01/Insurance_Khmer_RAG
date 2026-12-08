#!/usr/bin/env python3
"""Compare baseline/candidate retrieval against legacy golden questions and source checks.

Legacy expected answers are not trusted as ground truth. This reports source
recall, unchanged student-chunk recall, and literal evidence coverage separately.
It makes no generated-answer accuracy claim and never calls an LLM API.
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from khmer_rag.bootstrap import configure_runtime

configure_runtime()

import numpy as np
from rank_bm25 import BM25Okapi

from khmer_rag.answers import augment_curated_context
from khmer_rag.ingestion.dataset import read_json, write_json
from khmer_rag.language import khmer_aware_tokenize
from khmer_rag.retrieval.context import select_context_chunks
from khmer_rag.retrieval.evidence import complete_service_page, rank_evidence
from khmer_rag.retrieval.query import normalize_search_text, prepare_query
from khmer_rag.retrieval.search import (
    merge_query_results,
    reciprocal_rank_fusion,
    search_bm25,
    search_faiss,
)


def load_cases():
    cases = []
    for path in sorted((ROOT / "data/09_evaluation").glob("*/gold_questions.json")):
        for case in read_json(path):
            targets = case.get("expected_chunks", [])
            cases.append(
                {
                    "id": f"{path.parent.name}/{case['question_id']}",
                    "category": path.parent.name,
                    "suite": "legacy",
                    "question": case["question"],
                    "expected_chunks": targets,
                    "expected_docs": sorted({t.split("_chunk_")[0] for t in targets}),
                }
            )
    for case in read_json(ROOT / "tests/fixtures/khmer_query_cases.json"):
        for i, question in enumerate([case["question"], *case["variants"]]):
            cases.append(
                {
                    "id": f"typo/{case['label']}/{i}",
                    "category": "typo_regression",
                    "suite": "typo",
                    "question": question,
                    "expected_docs": [case["expected_doc"]],
                }
            )
    for case in read_json(ROOT / "tests/fixtures/source_evidence_cases.json"):
        cases.append({**case, "suite": "evidence"})
    return cases


def query_vectors(queries, cache_dir, hf_id):
    from sentence_transformers import SentenceTransformer

    cache_dir.mkdir(parents=True, exist_ok=True)
    vectors, pending = {}, []
    for q in queries:
        key = hashlib.sha256((hf_id + "\0" + q).encode()).hexdigest()
        path = cache_dir / f"{key}.npy"
        if path.exists():
            vectors[q] = np.load(path, allow_pickle=False)
        else:
            pending.append((q, path))
    if pending:
        model = SentenceTransformer(hf_id, device="cpu", local_files_only=True)
        for start in range(0, len(pending), 16):
            batch = pending[start : start + 16]
            encoded = model.encode([q for q, _ in batch], normalize_embeddings=True, batch_size=16)
            for (q, path), vector in zip(batch, encoded):
                vectors[q] = np.asarray(vector, dtype="float32").reshape(1, -1)
                np.save(path, vectors[q], allow_pickle=False)
            print(f"Query embeddings {min(start + 16, len(pending))}/{len(pending)}", flush=True)
    return vectors


def evaluate(folder, cases, vectors, lexical_only):
    chunks = read_json(folder / "khmer_insurance_metadata.json")
    bm25 = BM25Okapi([khmer_aware_tokenize(c.get("embedding_text") or c["text"]) for c in chunks])
    all_docs = {c["metadata"]["document_id"] for c in chunks}
    index = None
    if not lexical_only:
        import faiss

        faiss.omp_set_num_threads(1)
        index = faiss.read_index(str(folder / "khmer_insurance.index"))
    rows = []
    for number, case in enumerate(cases):
        variants = prepare_query(case["question"])
        lexical = merge_query_results([search_bm25(q, bm25, chunks)[0] for q in variants])
        dense = (
            merge_query_results([search_faiss(vectors[q], index, chunks)[0] for q in variants])
            if index
            else []
        )
        fused = rank_evidence(variants[-1], reciprocal_rank_fusion([dense, lexical]))
        context = augment_curated_context(
            variants[-1], select_context_chunks(fused), fused + dense + lexical, chunks
        )
        context = complete_service_page(context, chunks)
        selected_docs = {c["metadata"]["document_id"] for _, c in context}
        expected = set(case["expected_docs"])
        evidence_chunks = [
            c
            for _, c in context
            if c["metadata"]["document_id"] in expected
            and (
                not case.get("expected_pages")
                or set(case["expected_pages"]) & set(c["metadata"].get("page_numbers", []))
            )
        ]
        evidence_text = normalize_search_text("\n".join(c["text"] for c in evidence_chunks))
        row = {
            "id": case["id"],
            "category": case["category"],
            "suite": case["suite"],
            "question": case["question"],
            "target_available": bool(all_docs & expected),
            "source_hit": bool(selected_docs & expected),
            "expected_docs": sorted(expected),
            "selected_docs": sorted(selected_docs),
        }
        if case.get("expected_chunks") and not any(d.startswith("website_") for d in expected):
            row["student_chunk_hit"] = bool(
                {c["chunk_id"] for _, c in context} & set(case["expected_chunks"])
            )
        if case.get("evidence"):
            row["evidence_hit"] = all(
                normalize_search_text(text) in evidence_text for text in case["evidence"]
            )
        if case.get("expected_pages"):
            row["expected_pages"] = case["expected_pages"]
            row["evidence_pages"] = sorted(
                {p for c in evidence_chunks for p in c["metadata"].get("page_numbers", [])}
            )
        rows.append(row)
        if number % 100 == 0:
            print(f"{folder.name}: evaluated {number + 1}/{len(cases)}", flush=True)
    return rows


def summarize(rows):
    categories = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
    summary = {}
    for name, group in {"all": rows, **categories}.items():
        summary[name] = {
            "questions": len(group),
            "target_available": sum(r["target_available"] for r in group),
            "source_hits": sum(r["source_hit"] for r in group),
        }
        for metric in ("student_chunk_hit", "evidence_hit"):
            eligible = [r for r in group if metric in r]
            if eligible:
                summary[name][metric] = {
                    "passed": sum(r[metric] for r in eligible),
                    "total": len(eligible),
                }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "vector_db/BAAI-BGE-M3")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--cases", type=Path, help="Optional separate source-evidence fixtures")
    args = parser.parse_args()
    cases = read_json(args.cases) if args.cases else load_cases()
    queries = sorted({q for case in cases for q in prepare_query(case["question"])})
    vectors = (
        {}
        if args.lexical_only
        else query_vectors(
            queries,
            args.output.parent / "query_cache",
            read_json(args.baseline / "embedding_model_info.json")["hf_id"],
        )
    )
    report = {
        "mode": "lexical" if args.lexical_only else "hybrid",
        "generation_tested": False,
        "limitations": "Legacy questions include ambiguous prompts and navigation targets. Source recall is not factual answer accuracy.",
    }
    for label, folder in (("baseline", args.baseline), ("candidate", args.candidate)):
        rows = evaluate(folder, cases, vectors, args.lexical_only)
        report[label] = {"summary": summarize(rows), "cases": rows}
    write_json(args.output, report)
    print(
        json.dumps(
            {label: report[label]["summary"] for label in ("baseline", "candidate")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
