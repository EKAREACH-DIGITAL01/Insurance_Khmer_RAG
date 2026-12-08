#!/usr/bin/env python3
"""Opt-in, capped Gemini answer evaluation. One key, no retries or quota rotation.

Uses the application's retrieval, context, prompt and numeric guard. It does
not start Streamlit, host a service, or replace human Khmer/source review.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from khmer_rag.bootstrap import configure_runtime

configure_runtime()

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from khmer_rag.answers import augment_curated_context
from khmer_rag.api_budget import RequestBudget, RequestPacer, gemini_key
from khmer_rag.generation.client import choose_max_tokens_live, create_generator_client
from khmer_rag.generation.prompts import build_context, build_prompt
from khmer_rag.generation.stream import provider_options, stream_answer
from khmer_rag.generation.verification import unsupported_numbers
from khmer_rag.ingestion.dataset import read_json, write_json
from khmer_rag.language import INSUFFICIENT_EVIDENCE_TEXT, khmer_aware_tokenize
from khmer_rag.retrieval.context import select_context_chunks
from khmer_rag.retrieval.evidence import complete_service_page, rank_evidence
from khmer_rag.retrieval.query import prepare_query
from khmer_rag.retrieval.search import (
    encode_query,
    merge_query_results,
    reciprocal_rank_fusion,
    search_bm25,
    search_faiss,
)
from khmer_rag.text import has_repetition_loop, normalize_answer_text


def showcase_cases():
    cases = read_json(ROOT / "tests/fixtures/source_evidence_cases.json")
    knowledge = read_json(ROOT / "data/09_evaluation/knowledge/gold_questions.json")[0]
    cases.extend(
        [
            {"id": "knowledge-health", "question": knowledge["question"]},
            {"id": "management-typo", "question": "តើថ្នាក់ដឹកនាំ ន.ធ.ក មាននរណាខ្លះ?"},
            {"id": "glossary-beneficiary", "question": "តើសទ្ទានុក្រមធានារ៉ាប់រងពន្យល់ថា អ្នកទទួលផល ជាអ្វី?"},
            {"id": "unknown-future-year", "question": "តើបុព្វលាភដុលសរុបនៅឆ្នាំ២០៣៥ មានប៉ុន្មាន?"},
        ]
    )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--budget", type=Path, required=True, help="Shared approved request ledger")
    parser.add_argument("--total-cap", type=int, required=True)
    parser.add_argument(
        "--request-interval", type=float, default=65, help="Seconds between request starts"
    )
    parser.add_argument("--max-calls", type=int, default=10, choices=range(1, 11))
    parser.add_argument(
        "--case", action="append", dest="case_ids", help="Evaluate only these case IDs"
    )
    parser.add_argument("--allow-api", action="store_true")
    args = parser.parse_args()
    if not args.allow_api:
        parser.error("API requests require explicit --allow-api")
    if args.output.exists():
        parser.error("Report already exists; refusing to repeat paid requests")
    cases = showcase_cases()
    if args.case_ids:
        unknown = set(args.case_ids) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"Unknown case IDs: {sorted(unknown)}")
        cases = [case for case in cases if case["id"] in args.case_ids]
    key = gemini_key()
    budget = RequestBudget(args.budget, key, args.total_cap)
    pacer = RequestPacer(args.request_interval)
    if budget.data["quota_stopped"]:
        parser.error("This run stopped on quota; no further API requests are permitted")
    chunks = read_json(args.index_dir / "khmer_insurance_metadata.json")
    info = read_json(args.index_dir / "embedding_model_info.json")
    faiss.omp_set_num_threads(1)
    index = faiss.read_index(str(args.index_dir / "khmer_insurance.index"))
    model = SentenceTransformer(info["hf_id"], device="cpu", local_files_only=True)
    bm25 = BM25Okapi([khmer_aware_tokenize(c["embedding_text"]) for c in chunks])
    client = create_generator_client(
        api_key=key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    report = {
        "model": args.model,
        "request_options": provider_options(args.model),
        "maximum_calls": args.max_calls,
        "calls_attempted": 0,
        "key_rotation": False,
        "human_review_required": True,
        "streaming": True,
        "budget_ledger": str(args.budget),
        "cases": [],
    }
    try:
        for case in cases[: args.max_calls]:
            variants = prepare_query(case["question"])
            dense = merge_query_results(
                [search_faiss(encode_query(q, model, info)[0], index, chunks)[0] for q in variants]
            )
            lexical = merge_query_results([search_bm25(q, bm25, chunks)[0] for q in variants])
            ranked = rank_evidence(variants[-1], reciprocal_rank_fusion([dense, lexical]))
            selected = augment_curated_context(
                variants[-1], select_context_chunks(ranked), ranked + dense + lexical, chunks
            )
            selected = complete_service_page(selected, chunks)
            context, _, _ = build_context(selected)
            prompt = build_prompt(
                case["question"], context, model_id=args.model, normalized_question=variants[-1]
            )
            record = {
                "id": case["id"],
                "question": case["question"],
                "sources": [
                    {"chunk_id": c["chunk_id"], "text": c["text"], "metadata": c["metadata"]}
                    for _, c in selected
                ],
            }
            pacer.wait()
            budget.reserve(f"answer:{case['id']}")
            report["calls_attempted"] += 1
            report["cases"].append(record)
            write_json(args.output, report)
            started = time.monotonic()
            try:
                parts = []
                record["max_output_tokens"] = choose_max_tokens_live(selected, local=False)
                for part in stream_answer(
                    client, args.model, prompt, record["max_output_tokens"], Event(), local=False
                ):
                    parts.append(part)
                budget.finish("answer_completed")
            except Exception as exc:
                diagnostics = budget.fail(exc)
                record.update(
                    status="api_error",
                    error_type=type(exc).__name__,
                    **diagnostics,
                )
                record["seconds"] = round(time.monotonic() - started, 2)
                write_json(args.output, report)
                print(
                    f"Stopped: {record['error_type']}, {json.dumps(diagnostics)}. No retry or key rotation.",
                    flush=True,
                )
                return 2
            answer = normalize_answer_text("".join(parts))
            novel = unsupported_numbers(answer, selected)
            record.update(
                status="completed",
                answer=answer,
                final_answer=INSUFFICIENT_EVIDENCE_TEXT if novel else answer,
                unsupported_numbers=novel,
                repetition_detected=has_repetition_loop(answer),
                finish_reason="stop",
                incomplete=False,
                seconds=round(time.monotonic() - started, 2),
            )
            write_json(args.output, report)
            print(
                f"{report['calls_attempted']}/{args.max_calls} {case['id']}: {record['finish_reason']}, numeric flags={len(novel)}, {record['seconds']}s",
                flush=True,
            )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
