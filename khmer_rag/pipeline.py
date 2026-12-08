"""Background retrieval and generation; communicates through queue events."""

import logging
import time

from khmer_rag.answers import (
    augment_curated_context,
    has_curated_source_candidate,
    resolve_curated_source_answer,
)
from khmer_rag.config import (
    MAX_QUESTION_CHARS,
    MIN_QUESTION_LENGTH,
    MIN_SCORE,
    OUT_OF_DOMAIN_THRESHOLD,
)
from khmer_rag.generation.client import (
    choose_max_tokens_live,
    count_tokens,
)
from khmer_rag.generation.prompts import (
    build_context,
    build_prompt,
)
from khmer_rag.generation.stream import GenerationIncompleteError, stream_answer
from khmer_rag.generation.verification import unsupported_numbers
from khmer_rag.language import (
    GREETING_RESPONSE_TEXT,
    INSUFFICIENT_EVIDENCE_TEXT,
    contains_khmer_script,
    is_khmer_greeting,
)
from khmer_rag.policy import is_scope_violation
from khmer_rag.provisions import resolve_provision_lookup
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
from khmer_rag.runtime import ERROR_TEXT
from khmer_rag.text import (
    GENERATED_SOURCE_SECTION_PATTERN,
    clean_provision_text,
    has_repetition_loop,
    normalize_answer_text,
)

logger = logging.getLogger(__name__)
INCOMPLETE_ANSWER_TEXT = "សូមអភ័យទោស ចម្លើយមិនទាន់បានបញ្ចប់ទេ។ សូមសាកល្បងសួរម្តងទៀត ឬបំបែកសំណួរជាចំណុចតូចៗ។"


def run_pipeline_in_thread(
    question,
    model_name,
    client,
    embedding_model,
    embedding_model_info,
    index,
    bm25_index,
    chunks,
    out_q,
    stop_event,
):
    """Runs entirely in a background thread. Must never call any st.* API."""
    try:
        if stop_event.is_set():
            return
        if (
            not isinstance(question, str)
            or not question.strip()
            or len(question) > MAX_QUESTION_CHARS
        ):
            out_q.put(("error", "Question exceeds the allowed length or is empty."))
            return
        if not contains_khmer_script(question):
            out_q.put(("phase", "completed"))
            out_q.put(
                (
                    "out_of_domain",
                    {
                        "reason": "not_khmer",
                        "results": [],
                        "best_score": 0.0,
                        "min_score": 0.0,
                        "spread_score": 0.0,
                        "embed_time": 0.0,
                        "search_time": 0.0,
                        "retrieval_time": 0.0,
                    },
                )
            )
            return

        if is_khmer_greeting(question):
            out_q.put(("phase", "completed"))
            out_q.put(
                (
                    "canned_response",
                    {
                        "answer": GREETING_RESPONSE_TEXT,
                        "reason": "khmer_greeting",
                        "results": [],
                        "best_score": 0.0,
                        "min_score": 0.0,
                        "spread_score": 0.0,
                        "embed_time": 0.0,
                        "search_time": 0.0,
                        "retrieval_time": 0.0,
                    },
                )
            )
            return

        if len(question.strip()) < MIN_QUESTION_LENGTH:
            out_q.put(("phase", "completed"))
            out_q.put(
                (
                    "out_of_domain",
                    {
                        "reason": "too_short",
                        "results": [],
                        "best_score": 0.0,
                        "min_score": 0.0,
                        "spread_score": 0.0,
                        "embed_time": 0.0,
                        "search_time": 0.0,
                        "retrieval_time": 0.0,
                    },
                )
            )
            return

        query_variants = prepare_query(question)
        search_question = query_variants[-1]
        if is_scope_violation(question) or is_scope_violation(search_question):
            # Deterministic, pre-retrieval check -- see SCOPE_VIOLATION_PATTERNS
            # comment block for why this can't wait for the score gate below:
            # these questions often retrieve genuinely relevant chunks (real
            # text about licensed insurers, real fee figures), so best_score
            # stays high and OUT_OF_DOMAIN_THRESHOLD never fires.
            out_q.put(("phase", "completed"))
            out_q.put(
                (
                    "out_of_domain",
                    {
                        "reason": "scope_violation",
                        "results": [],
                        "best_score": 0.0,
                        "min_score": 0.0,
                        "spread_score": 0.0,
                        "embed_time": 0.0,
                        "search_time": 0.0,
                        "retrieval_time": 0.0,
                    },
                )
            )
            return

        out_q.put(("phase", "encoding_query"))

        embeddings = []
        embed_time = 0.0
        for query in query_variants:
            if stop_event.is_set():
                break
            embedding, elapsed = encode_query(query, embedding_model, embedding_model_info)
            embeddings.append(embedding)
            embed_time += elapsed

        out_q.put(("phase", "searching_faiss"))

        dense_rankings = []
        search_time = 0.0
        for embedding in embeddings:
            ranked, elapsed = search_faiss(embedding, index, chunks)
            dense_rankings.append(ranked)
            search_time += elapsed
        results = merge_query_results(dense_rankings)

        best_score = float(results[0][0]) if results else 0.0
        min_score = float(results[-1][0]) if results else 0.0
        spread_score = best_score - min_score
        retrieval_time = embed_time + search_time

        out_q.put(("phase", "searching_bm25"))
        lexical_rankings = []
        bm25_time = 0.0
        for query in query_variants:
            ranked, elapsed = search_bm25(query, bm25_index, chunks)
            lexical_rankings.append(ranked)
            bm25_time += elapsed
        bm25_results = merge_query_results(lexical_rankings)
        lexical_match = any(
            lexical_evidence_matches(search_question, chunk) for _, chunk in bm25_results[:3]
        )
        curated_match = has_curated_source_candidate(
            search_question, results + bm25_results, chunks
        )
        # BM25 gets a chance to rescue spelling errors before rejection. Raw
        # cosine scores retain their scale; RRF is never used as confidence.
        if best_score < OUT_OF_DOMAIN_THRESHOLD and not (lexical_match or curated_match):
            out_q.put(("phase", "completed"))
            out_q.put(
                (
                    "out_of_domain",
                    {
                        "reason": "low_score",
                        "results": results,
                        "best_score": best_score,
                        "min_score": min_score,
                        "spread_score": spread_score,
                        "embed_time": embed_time,
                        "search_time": search_time,
                        "retrieval_time": retrieval_time,
                    },
                )
            )
            return

        out_q.put(("phase", "fusing_results"))
        fusion_start = time.time()
        fused_results = rank_evidence(
            search_question, reciprocal_rank_fusion([results, bm25_results])
        )
        fusion_time = time.time() - fusion_start
        hybrid_time = bm25_time + fusion_time

        # Diagnostics-only: records each chunk's raw FAISS and/or BM25
        # score (a chunk may appear in one list, the other, or both) so
        # the diagnostics page can show provenance -- which ranker(s)
        # actually surfaced this chunk -- alongside the fused RRF score.
        # This is purely a lookup built for display; it has no effect on
        # fused_results, context_results, or anything the LLM sees.
        score_lookup = {}
        for raw_score, chunk in results:
            score_lookup.setdefault(chunk["chunk_id"], {})["faiss"] = float(raw_score)
        for raw_score, chunk in bm25_results:
            score_lookup.setdefault(chunk["chunk_id"], {})["bm25"] = float(raw_score)

        out_q.put(("phase", "building_context"))
        context_results = select_context_chunks(fused_results)
        context_results = augment_curated_context(
            search_question,
            context_results,
            fused_results + results + bm25_results,
            corpus=chunks,
        )
        context_results = complete_service_page(context_results, chunks)
        context, context_length, context_time = build_context(context_results)
        out_q.put(("phase", "constructing_prompt"))
        prompt = build_prompt(
            question,
            context,
            low_confidence=best_score < MIN_SCORE,
            model_id=model_name,
            normalized_question=search_question,
        )
        context_tokens = count_tokens(context)
        prompt_tokens = count_tokens(prompt)

        out_q.put(("phase", "preparing_response"))

        gen_start = time.time()
        first_token_time = None
        total_chars = 0
        total_tokens_out = 0
        was_stopped = False
        incomplete = False
        source_results = context_results
        answer_text = ""
        verification = {"status": "extractive", "unsupported_numbers": []}

        # Deterministic provision lookup. When the question explicitly names a
        # provision (មាត្រា N / ប្រការ N) and we retrieved its exact chunk,
        # answer with the provision verbatim and skip the local model entirely.
        # The model can't be trusted here: it summarizes the provision down to
        # its topic AND hallucinates scope not in the text. The provision's own
        # words are the most faithful, complete answer to "what does it say".
        provision_texts = resolve_provision_lookup(search_question, context_results)
        if provision_texts:
            answer_text = "\n\n".join(provision_texts)
            first_token_time = time.time() - gen_start
            out_q.put(("phase", "generating_response"))
            out_q.put(("token", answer_text))
            total_chars = len(answer_text)
            total_tokens_out = len(answer_text)
            source_results = [
                result
                for result in context_results
                if clean_provision_text(result[1].get("text") or "") in provision_texts
            ]
        elif curated_answer := resolve_curated_source_answer(
            search_question, context_results, best_score
        ):
            answer_text = curated_answer
            first_token_time = time.time() - gen_start
            out_q.put(("phase", "generating_response"))
            out_q.put(("token", answer_text))
            total_chars = len(answer_text)
            total_tokens_out = len(answer_text)
            for result in context_results:
                if (
                    resolve_curated_source_answer(search_question, [result], best_score)
                    == curated_answer
                ):
                    source_results = [result]
                    break
        else:
            # Hosted and local models have different output/context allowances.
            max_tokens = choose_max_tokens_live(context_results, prompt_tokens)

            stream = stream_answer(client, model_name, prompt, max_tokens, stop_event)
            try:
                for delta in stream:
                    answer_text += delta
                    total_chars += len(delta)
                    # Hosted API chunks are not necessarily individual tokens.
                    total_tokens_out += 1
                    if first_token_time is None:
                        first_token_time = time.time() - gen_start
                        out_q.put(("phase", "generating_response"))
                    out_q.put(("token", delta))
                    if any(
                        GENERATED_SOURCE_SECTION_PATTERN.search(line)
                        for line in answer_text.splitlines()
                    ):
                        break
                    if has_repetition_loop(answer_text):
                        incomplete = True
                        break
            except GenerationIncompleteError:
                incomplete = True
            finally:
                close = getattr(stream, "close", None)
                if close:
                    close()
            was_stopped = stop_event.is_set()
            # Reject invented amounts/years instead of leaving a plausible numeric answer
            # in chat history. This is a narrow check, not a claim of full verification.
            novel_numbers = unsupported_numbers(normalize_answer_text(answer_text), context_results)
            verification = {"status": "numeric_check_only", "unsupported_numbers": novel_numbers}
            if novel_numbers and not was_stopped:
                answer_text = INSUFFICIENT_EVIDENCE_TEXT
                source_results = []
                verification["status"] = "rejected_unsupported_numbers"
            if incomplete and not was_stopped:
                answer_text = INCOMPLETE_ANSWER_TEXT
                source_results = []
                verification["status"] = "incomplete_not_published"

        generation_time = time.time() - gen_start
        if answer_text.strip().startswith(("រកមិនឃើញ", "សូមបញ្ជាក់")):
            source_results = []

        payload = {
            "answer": normalize_answer_text(answer_text),
            "verification": verification,
            "query_variants": list(query_variants),
            "lexical_rescue": best_score < OUT_OF_DOMAIN_THRESHOLD and lexical_match,
            "results": results,
            "fused_results": fused_results,
            "context_results": context_results,
            "source_results": source_results,
            "incomplete": incomplete,
            "best_score": best_score,
            "min_score": min_score,
            "spread_score": spread_score,
            "embed_time": embed_time,
            "search_time": search_time,
            "retrieval_time": retrieval_time,
            "bm25_time": bm25_time,
            "fusion_time": fusion_time,
            "hybrid_time": hybrid_time,
            "score_lookup": score_lookup,
            "context_length": context_length,
            "context_tokens": context_tokens,
            "context_time": context_time,
            "prompt_length": len(prompt),
            "prompt_tokens": prompt_tokens,
            "first_token_time": first_token_time or 0.0,
            "generation_time": generation_time,
            "generated_chars": total_chars,
            "generated_tokens": total_tokens_out,
            "stopped": was_stopped,
        }
        out_q.put(("phase", "completed"))
        out_q.put(("done", payload))
    except Exception as e:
        logger.error("Answer pipeline failed (%s)", type(e).__name__)
        out_q.put(("error", ERROR_TEXT))
