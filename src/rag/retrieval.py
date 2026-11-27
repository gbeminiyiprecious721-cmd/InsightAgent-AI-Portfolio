"""Build, verify and search a local index against the active reviewed corpus."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol

import numpy as np

from src.rag.corpus import Release
from src.rag.embeddings import (
    BATCH_SIZE,
    DIMENSIONS,
    EmbeddingBatch,
    EmbeddingClient,
    EmbeddingError,
    EmbeddingSettings,
    ModelIdentity,
    Purpose,
    VectorArray,
    normalized,
    validate_text,
)
from src.rag.sources import KnowledgeError
from src.rag.store import CORPUS_DIR, current_release, writer_lock
from src.rag.vector_index import (
    INDEX_PATH,
    MAX_CHUNKS,
    IndexErrorState,
    encode_index,
    load_index,
    publish_index,
    require_model,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOP_K = 5
MAX_TOP_K = 10  # candidates handed on to answering
# Search depth before fusion (Stage 5.6); the corpus has 30 chunks.
MAX_SEARCH_DEPTH = 30
MAX_QUERY_CHARS = 1_000


class Encoder(Protocol):
    def identity(self) -> ModelIdentity: ...

    def embed(self, texts: tuple[str, ...], purpose: Purpose) -> EmbeddingBatch: ...


@dataclass(frozen=True)
class Evidence:
    document_id: str
    source_path: str
    title: str
    headings: tuple[str, ...]
    chunk_id: str
    text_sha256: str
    source_sha256: str
    text: str = field(repr=False)
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    similarity: float


@dataclass(frozen=True)
class SearchResult:
    corpus_id: str
    index_id: str
    passages: tuple[Evidence, ...]
    query_embedding_ns: int
    similarity_search_ns: int
    elapsed_ns: int


def _active(corpus_dir: Path) -> Release:
    try:
        corpus = current_release(corpus_dir)
    except KnowledgeError:
        raise IndexErrorState(
            "invalid_corpus", "The active corpus failed validation."
        ) from None
    if corpus is None:
        raise IndexErrorState(
            "missing_corpus", "No validated active corpus is available."
        )
    if not 1 <= len(corpus.chunks) <= MAX_CHUNKS:
        raise IndexErrorState(
            "invalid_corpus", f"The index accepts 1–{MAX_CHUNKS} validated chunks."
        )
    return corpus


def _require_current(corpus_dir: Path, corpus: Release) -> None:
    if _active(corpus_dir).corpus_id != corpus.corpus_id:
        raise IndexErrorState(
            "stale_index",
            "The active corpus changed during retrieval work. Rebuild the index.",
        )


def _require_same_model(client: Encoder, expected: ModelIdentity) -> None:
    if client.identity() != expected:
        raise IndexErrorState(
            "stale_index",
            "The embedding model digest changed during retrieval work. Rebuild the index.",
        )


def build_index(
    corpus_dir: Path,
    path: Path,
    client: Encoder,
    *,
    force: bool = False,
) -> dict:
    started = perf_counter_ns()
    with writer_lock(path.parent):
        corpus = _active(corpus_dir)
        identity = client.identity()
        if not force:
            try:
                existing = load_index(path, corpus)
                require_model(existing, identity)
            except IndexErrorState:
                pass  # This explicit build can replace a missing, stale or corrupt index.
            else:
                _require_current(corpus_dir, corpus)
                return {
                    "status": "unchanged",
                    "manifest": existing.manifest,
                    "elapsed_ns": perf_counter_ns() - started,
                }

        texts = tuple(
            " > ".join(chunk.headings) + "\n" + chunk.text for chunk in corpus.chunks
        )
        batches = []
        load_ns, inference_ns = [], []
        embedding_started = perf_counter_ns()
        for start in range(0, len(texts), BATCH_SIZE):
            batch_text = texts[start : start + BATCH_SIZE]
            response = client.embed(batch_text, "document")
            if response.vectors.shape != (len(batch_text), DIMENSIONS):
                raise EmbeddingError(
                    "invalid_vectors", "The embedding batch does not match its inputs."
                )
            batches.append(response.vectors)
            if response.load_ns is not None:
                load_ns.append(response.load_ns)
            if response.total_ns is not None:
                inference_ns.append(response.total_ns)

        embedding_ns = perf_counter_ns() - embedding_started
        data = encode_index(corpus, identity, normalized(np.concatenate(batches)))
        _require_same_model(client, identity)
        # Stage 5.2 shares this lock, so it cannot switch CURRENT during publication.
        with writer_lock(corpus_dir):
            _require_current(corpus_dir, corpus)
            indexed = publish_index(path, data, corpus)
        return {
            "status": "published",
            "manifest": indexed.manifest,
            "index_bytes": len(data),
            "embedding_ns": embedding_ns,
            "model_load_ns": load_ns,
            "ollama_total_ns": inference_ns,
            "elapsed_ns": perf_counter_ns() - started,
        }


def check_index(corpus_dir: Path, path: Path, client: Encoder) -> dict:
    started = perf_counter_ns()
    corpus = _active(corpus_dir)
    index = load_index(path, corpus)
    require_model(index, client.identity())
    _require_current(corpus_dir, corpus)
    return {
        "status": "verified",
        "manifest": index.manifest,
        "elapsed_ns": perf_counter_ns() - started,
    }


def cosine_ranking(
    unit_vectors: VectorArray,
    vector: VectorArray,
    chunk_ids: tuple[str, ...],
    top_k: int,
) -> tuple[tuple[int, float], ...]:
    """Exact matrix dot product against unit vectors. Chunk IDs break score ties."""
    scores = np.clip(unit_vectors @ normalized(vector.reshape(1, -1))[0], -1.0, 1.0)
    order = sorted(range(len(scores)), key=lambda row: (-scores[row], chunk_ids[row]))
    return tuple((row, float(scores[row])) for row in order[:top_k])


def search(
    query: str,
    corpus_dir: Path,
    path: Path,
    client: Encoder,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> SearchResult:
    started = perf_counter_ns()
    query = validate_text(query, MAX_QUERY_CHARS).strip()
    if type(top_k) is not int or not 1 <= top_k <= MAX_SEARCH_DEPTH:
        raise EmbeddingError(
            "invalid_input", f"top-k must be between 1 and {MAX_SEARCH_DEPTH}."
        )

    corpus = _active(corpus_dir)
    index = load_index(path, corpus)
    require_model(index, client.identity())
    embedding_started = perf_counter_ns()
    vectors = client.embed((query,), "query").vectors
    embedding_ns = perf_counter_ns() - embedding_started
    if vectors.shape != (1, DIMENSIONS):
        raise EmbeddingError(
            "invalid_vectors", "The query did not return one compatible vector."
        )

    search_started = perf_counter_ns()
    ranking = cosine_ranking(
        index.vectors,
        vectors[0],
        tuple(chunk.chunk_id for chunk in corpus.chunks),
        top_k,
    )
    similarity_ns = perf_counter_ns() - search_started
    titles = {doc.document_id: doc.title for doc in corpus.documents}
    passages = []
    for row, score in ranking:
        chunk = corpus.chunks[row]
        passages.append(
            Evidence(
                chunk.document_id,
                chunk.source_path,
                titles[chunk.document_id],
                chunk.headings,
                chunk.chunk_id,
                chunk.text_sha256,
                chunk.source_sha256,
                chunk.text,
                chunk.start_line,
                chunk.end_line,
                chunk.start_char,
                chunk.end_char,
                score,
            )
        )
    _require_same_model(client, index.model)
    _require_current(corpus_dir, corpus)
    return SearchResult(
        corpus.corpus_id,
        index.index_id,
        tuple(passages),
        embedding_ns,
        similarity_ns,
        perf_counter_ns() - started,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    build = subcommands.add_parser("build")
    build.add_argument(
        "--force", action="store_true", help="Re-embed a compatible index."
    )
    subcommands.add_parser("check")
    query = subcommands.add_parser("query")
    query.add_argument("question")
    query.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()
    corpus_dir, path = ROOT / CORPUS_DIR, ROOT / INDEX_PATH
    try:
        client = EmbeddingClient(EmbeddingSettings.from_environment())
        if args.command == "build":
            report = build_index(corpus_dir, path, client, force=args.force)
        elif args.command == "check":
            report = check_index(corpus_dir, path, client)
        else:
            report = {
                "status": "ok",
                **asdict(
                    search(args.question, corpus_dir, path, client, top_k=args.top_k)
                ),
            }
    except (EmbeddingError, IndexErrorState) as error:
        print(
            json.dumps({"status": error.status, "reason": str(error)}), file=sys.stderr
        )
        return 1
    except (KnowledgeError, OSError):
        print(
            json.dumps(
                {
                    "status": "storage_error",
                    "reason": "The local storage operation failed.",
                }
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
