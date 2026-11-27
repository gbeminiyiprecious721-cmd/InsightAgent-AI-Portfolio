"""Bounded retrieval strategies with corpus and index reconciliation."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Literal

from src.rag.corpus import Chunk, Release
from src.rag.lexical import LexicalBaseline
from src.rag.retrieval import (
    MAX_SEARCH_DEPTH,
    MAX_TOP_K,
    Encoder,
    SearchResult,
    check_index,
    search,
)
from src.rag.sources import KnowledgeError
from src.rag.store import current_release
from src.rag.vector_index import IndexErrorState, load_index

Strategy = Literal["lexical", "semantic", "hybrid"]
RRF_K = 60
STRATEGIES = ("lexical", "semantic", "hybrid")


@dataclass(frozen=True)
class RetrievalConfig:
    strategy: Strategy = "hybrid"
    limit: int = 10
    # Stage 5.6 options, off by default. pool: search depth of each list before
    # fusion (0 keeps fusing only the first ``limit`` of each). per_document: drop
    # chunks overlapping a higher-ranked chunk of the same document, then keep at
    # most this many candidates per document (0 disables both). pool=20 with
    # per_document=4 raised recall@8 on 33 labelled questions (0.939 to 1.000) but
    # did not improve answers end to end (original set 12/24 against 15/24), so it
    # was not adopted.
    pool: int = 0
    per_document: int = 0

    def __post_init__(self) -> None:
        if (
            self.strategy not in STRATEGIES
            or type(self.limit) is not int
            or not 1 <= self.limit <= MAX_TOP_K
        ):
            raise ValueError("Choose a known retrieval strategy and 1–10 candidates.")
        if type(self.pool) is not int or not (
            self.pool == 0 or self.limit <= self.pool <= MAX_SEARCH_DEPTH
        ):
            raise ValueError("The search pool must be 0 or between limit and 30.")
        if type(self.per_document) is not int or self.per_document < 0:
            raise ValueError("per_document must be 0 or a positive integer.")


def diversify(ranked: tuple[str, ...], by_id: dict, per_document: int) -> tuple:
    """Drop overlapping chunks of one document, then cap candidates per document."""
    kept: list[str] = []
    counts: dict[str, int] = defaultdict(int)
    for cid in ranked:
        chunk = by_id[cid]
        overlapping = any(
            chunk.document_id == by_id[other].document_id
            and chunk.start_char < by_id[other].end_char
            and by_id[other].start_char < chunk.end_char
            for other in kept
        )
        if overlapping or counts[chunk.document_id] >= per_document:
            continue
        kept.append(cid)
        counts[chunk.document_id] += 1
    return tuple(kept)


@dataclass(frozen=True)
class Candidates:
    corpus: Release
    index_id: str
    embedding_digest: str
    chunks: tuple[Chunk, ...]
    query_embedding_ns: int
    scoring_ns: int
    elapsed_ns: int


def fuse_rankings(*rankings: tuple[str, ...]) -> tuple[str, ...]:
    """Reciprocal rank fusion combines ranks on different score scales."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, cid in enumerate(dict.fromkeys(ranking), 1):
            scores[cid] += 1 / (RRF_K + rank)
    return tuple(sorted(scores, key=lambda cid: (-scores[cid], cid)))


def _corpus(path: Path) -> Release:
    try:
        corpus = current_release(path)
    except KnowledgeError:
        raise IndexErrorState(
            "invalid_corpus", "The active corpus failed validation."
        ) from None
    if corpus is None:
        raise IndexErrorState("missing_corpus", "The active corpus is unavailable.")
    return corpus


def semantic_ids(
    result: SearchResult, corpus: Release, index_id: str
) -> tuple[str, ...]:
    if result.corpus_id != corpus.corpus_id or result.index_id != index_id:
        raise IndexErrorState(
            "stale_index", "The semantic results belong to another release."
        )
    known = {chunk.chunk_id: chunk for chunk in corpus.chunks}
    titles = {doc.document_id: doc.title for doc in corpus.documents}
    ids = []
    for passage in result.passages:
        chunk = known.get(passage.chunk_id)
        if (
            chunk is None
            or any(
                getattr(passage, field) != getattr(chunk, field)
                for field in (
                    "document_id",
                    "source_path",
                    "headings",
                    "source_sha256",
                    "text_sha256",
                    "text",
                    "start_line",
                    "end_line",
                    "start_char",
                    "end_char",
                )
            )
            or passage.title != titles.get(passage.document_id)
        ):
            raise IndexErrorState(
                "invalid_evidence",
                "A retrieved passage did not match the approved corpus.",
            )
        ids.append(passage.chunk_id)
    return tuple(dict.fromkeys(ids))


def fetch_candidates(
    question: str,
    corpus_dir: Path,
    index_path: Path,
    encoder: Encoder,
    config: RetrievalConfig,
) -> Candidates:
    started = perf_counter_ns()
    depth = config.pool or config.limit
    corpus = _corpus(corpus_dir)
    index = load_index(index_path, corpus)
    semantic = lexical = ()
    embedding_ns = scoring_ns = 0
    if config.strategy in ("semantic", "hybrid"):
        result = search(question, corpus_dir, index_path, encoder, top_k=depth)
        semantic = semantic_ids(result, corpus, index.index_id)
        embedding_ns = result.query_embedding_ns
        scoring_ns = result.similarity_search_ns
    if config.strategy in ("lexical", "hybrid"):
        rank_start = perf_counter_ns()
        lexical = tuple(
            cid
            for cid, score in LexicalBaseline(corpus).rank(question, limit=depth)
            if score > 0
        )
        scoring_ns += perf_counter_ns() - rank_start
    if config.strategy == "hybrid":
        ranked = fuse_rankings(semantic, lexical[:depth])
    else:
        ranked = lexical if config.strategy == "lexical" else semantic
    by_id = {chunk.chunk_id: chunk for chunk in corpus.chunks}
    if config.per_document:
        ranked = diversify(ranked, by_id, config.per_document)
    candidates = Candidates(
        corpus,
        index.index_id,
        index.model.digest,
        tuple(by_id[cid] for cid in ranked[: config.limit]),
        embedding_ns,
        scoring_ns,
        perf_counter_ns() - started,
    )
    verify_snapshot(corpus_dir, index_path, encoder, candidates)
    return candidates


def verify_snapshot(
    corpus_dir: Path, index_path: Path, encoder: Encoder, candidates: Candidates
) -> None:
    manifest = check_index(corpus_dir, index_path, encoder)["manifest"]
    if (
        manifest["corpus_id"] != candidates.corpus.corpus_id
        or manifest["index_id"] != candidates.index_id
    ):
        raise IndexErrorState("stale_index", "The approved corpus or index changed.")
