"""Checkpointed index builds with exact-content reuse and explicit activation."""

import hashlib
import json
import os
import time
from pathlib import Path

from khmer_rag.ingestion.dataset import read_json, write_json

INDEX_FILES = (
    "khmer_insurance.index",
    "khmer_insurance_metadata.json",
    "embedding_model_info.json",
)


def content_key(text, model):
    return hashlib.sha256((model + "\0normalized\0" + text).encode()).hexdigest()


def resolve_index_directory(root, default="BAAI-BGE-M3"):
    root = Path(root).resolve()
    pointer = root / "active_index.json"
    directory = os.getenv("ACTIVE_INDEX_DIR") or (
        read_json(pointer)["directory"] if pointer.exists() else default
    )
    target = (root / directory).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError("Active index must be a versioned directory inside vector_db")
    return target


def validate_index(directory):
    import faiss
    import numpy as np

    directory = Path(directory)
    chunks = read_json(directory / INDEX_FILES[1])
    info = read_json(directory / INDEX_FILES[2])
    index = faiss.read_index(str(directory / INDEX_FILES[0]))
    if index.ntotal != len(chunks) or info["chunk_count"] != len(chunks):
        raise ValueError("Index and metadata counts differ")
    if index.d != info["embedding_dimension"]:
        raise ValueError("Embedding dimensions differ")
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Chunk IDs are not unique")
    vectors = index.reconstruct_n(0, index.ntotal)
    if not np.isfinite(vectors).all() or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=0.01
    ):
        raise ValueError("Embeddings must be finite and normalized")
    return {"chunks": len(chunks), "dimension": index.d}


def activate_index(root, directory):
    root, directory = Path(root).resolve(), Path(directory).resolve()
    if not directory.is_relative_to(root) or directory == root:
        raise ValueError("Index must be inside vector_db")
    validate_index(directory)
    pending = root / "active_index.pending.json"
    write_json(pending, {"directory": str(directory.relative_to(root))})
    os.replace(pending, root / "active_index.json")


def build_index(chunks_path, baseline, output, device="cpu", batch_size=8):
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    baseline, output = Path(baseline), Path(output)
    if baseline.resolve() == output.resolve():
        raise ValueError("Build into a new directory; never overwrite the baseline")
    if (output.parent / "active_index.json").exists() and resolve_index_directory(
        output.parent
    ) == output.resolve():
        raise ValueError("The target index is active. Build a new version before activating it.")
    started = time.monotonic()
    chunks = read_json(chunks_path)
    old_chunks = read_json(baseline / INDEX_FILES[1])
    old_info = read_json(baseline / INDEX_FILES[2])
    hf_id = old_info["hf_id"]
    faiss.omp_set_num_threads(1)
    old_index = faiss.read_index(str(baseline / INDEX_FILES[0]))
    if old_index.ntotal != len(old_chunks):
        raise ValueError("Baseline metadata is not aligned with its index")
    # Never reuse by chunk ID or category alone: changed text requires a new vector.
    old_vectors = {
        content_key(c.get("embedding_text") or c["text"], hf_id): old_index.reconstruct(i)
        for i, c in enumerate(old_chunks)
    }
    cache = output / "embedding_cache"
    cache.mkdir(parents=True, exist_ok=True)
    vectors, pending, reused = {}, [], 0
    for i, chunk in enumerate(chunks):
        key = content_key(chunk["embedding_text"], hf_id)
        if key in old_vectors:
            vectors[i] = old_vectors[key]
            reused += 1
        elif (cache / f"{key}.npy").exists():
            vectors[i] = np.load(cache / f"{key}.npy", allow_pickle=False)
            reused += 1
        else:
            pending.append((i, key, chunk["embedding_text"]))
    print(
        f"Chunks {len(chunks)}; exact-content vectors reused {reused}; to embed {len(pending)}",
        flush=True,
    )
    model = SentenceTransformer(hf_id, device=device, local_files_only=True) if pending else None
    if model:
        # Fail instead of silently letting the tokenizer cut off the end of a chunk.
        lengths = [len(model.tokenizer.encode(text, truncation=False)) for _, _, text in pending]
        oversized = [
            chunks[pending[i][0]]["chunk_id"]
            for i, n in enumerate(lengths)
            if n > model.max_seq_length
        ]
        if oversized:
            raise ValueError(f"{len(oversized)} chunks exceed tokenizer limit: {oversized[:5]}")
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            encoded = model.encode(
                [text for _, _, text in batch],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for (i, key, _), vector in zip(batch, encoded):
                vector = np.asarray(vector, dtype="float32")
                np.save(cache / f"{key}.npy", vector, allow_pickle=False)
                vectors[i] = vector
            if start % (batch_size * 10) == 0:
                print(
                    f"Embedded {min(start + batch_size, len(pending))}/{len(pending)}", flush=True
                )
    matrix = np.stack([vectors[i] for i in range(len(chunks))])
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    faiss.write_index(index, str(output / INDEX_FILES[0]))
    write_json(output / INDEX_FILES[1], chunks)
    write_json(
        output / INDEX_FILES[2],
        {
            **{
                key: old_info[key]
                for key in (
                    "label",
                    "hf_id",
                    "hf_cache_dir",
                    "trust_remote_code",
                    "task_aware",
                    "native_hf",
                )
                if key in old_info
            },
            "chunk_count": len(chunks),
            "embedding_dimension": index.d,
            "incremental_reused_vectors": reused,
            "build_encode_time_sec": round(time.monotonic() - started, 3),
            "build_version": "irc-source-aware-v2",
            "max_embedding_chars": None,
            "source_chunks_sha256": hashlib.sha256(Path(chunks_path).read_bytes()).hexdigest(),
        },
    )
    print(json.dumps(validate_index(output)), flush=True)
