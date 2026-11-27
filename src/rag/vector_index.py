"""Checksummed, corpus-bound vector storage with atomic local publication."""

import base64
import binascii
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.rag.corpus import Release, canonical, sha
from src.rag.embeddings import (
    CONTEXT_TOKENS,
    DIMENSIONS,
    MODEL,
    MODEL_DIGEST,
    ModelIdentity,
    VectorArray,
    vector_norms,
)

INDEX_PATH = Path("data/processed/retrieval/index.json")
INDEX_VERSION = 1
EMBEDDING_POLICY_VERSION = 1
MAX_CHUNKS = 500
MAX_INDEX_BYTES = 6_000_000
DTYPE = np.dtype("<f8")


class IndexErrorState(ValueError):
    """An index error suitable for CLI output without private path details."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class VectorIndex:
    manifest: dict
    model: ModelIdentity
    vectors: VectorArray

    @property
    def index_id(self) -> str:
        return self.manifest["index_id"]


def _policy() -> dict:
    return {
        "version": EMBEDDING_POLICY_VERSION,
        "context_tokens": CONTEXT_TOKENS,
        "truncate": False,
        "document_input": "search_document: heading path + newline + chunk text",
        "query_input": "search_query: stripped query",
        "similarity": "cosine",
    }


def _rows(corpus: Release) -> list[dict]:
    if not 1 <= len(corpus.chunks) <= MAX_CHUNKS:
        raise IndexErrorState(
            "invalid_corpus", f"The index accepts 1–{MAX_CHUNKS} validated chunks."
        )
    if len({chunk.chunk_id for chunk in corpus.chunks}) != len(corpus.chunks):
        raise IndexErrorState(
            "invalid_corpus", "The corpus has duplicate chunk identities."
        )
    return [
        {"chunk_id": chunk.chunk_id, "text_sha256": chunk.text_sha256}
        for chunk in corpus.chunks
    ]


def _manifest(corpus: Release, model: ModelIdentity, data: bytes) -> dict:
    rows = _rows(corpus)
    manifest = {
        "index_version": INDEX_VERSION,
        "embedding_policy": _policy(),
        "corpus_id": corpus.corpus_id,
        "model": {"name": model.name, "digest": model.digest},
        "dimension": DIMENSIONS,
        "dtype": DTYPE.str,
        "chunk_count": len(rows),
        "chunks": rows,
        "vectors_sha256": sha(data),
    }
    manifest["index_id"] = sha(canonical(manifest))
    return manifest


def encode_index(corpus: Release, model: ModelIdentity, vectors: VectorArray) -> bytes:
    """Encode row-aligned unit vectors as little-endian float64 in a JSON envelope."""
    if vectors.shape != (len(corpus.chunks), DIMENSIONS):
        raise IndexErrorState(
            "invalid_index", "Index vectors do not match the corpus shape."
        )
    data = vectors.astype(DTYPE, copy=False).tobytes()
    return (
        canonical(
            {
                "manifest": _manifest(corpus, model, data),
                "vectors_base64": base64.b64encode(data).decode("ascii"),
            }
        )
        + b"\n"
    )


def parse_index(data: bytes, corpus: Release) -> VectorIndex:
    try:
        stored = json.loads(data)
        manifest = stored["manifest"]
        if manifest["index_version"] != INDEX_VERSION or canonical(
            manifest["embedding_policy"]
        ) != canonical(_policy()):
            raise IndexErrorState(
                "stale_index", "The index policy changed. Rebuild the index."
            )
        if manifest["corpus_id"] != corpus.corpus_id or manifest["chunks"] != _rows(
            corpus
        ):
            raise IndexErrorState(
                "stale_index",
                "The index does not match the active corpus. Rebuild the index.",
            )
        model = ModelIdentity(**manifest["model"])
        if model.name != MODEL or not MODEL_DIGEST.fullmatch(model.digest):
            raise IndexErrorState(
                "stale_index",
                "The index uses an incompatible embedding model. Rebuild the index.",
            )
        raw = base64.b64decode(stored["vectors_base64"], validate=True)
        if len(raw) != len(corpus.chunks) * DIMENSIONS * DTYPE.itemsize:
            raise ValueError("shape")
        vectors = np.frombuffer(raw, dtype=DTYPE).reshape(-1, DIMENSIONS)
        if not np.allclose(vector_norms(vectors), 1, rtol=0, atol=1e-12):
            raise ValueError("normalisation")
        expected = _manifest(corpus, model, raw)
        if (
            canonical(expected) != canonical(manifest)
            or encode_index(corpus, model, vectors) != data
        ):
            raise ValueError("checksum")
    except IndexErrorState:
        raise
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        RecursionError,
        binascii.Error,
    ):
        raise IndexErrorState(
            "invalid_index", "The index failed integrity validation. Rebuild the index."
        ) from None
    return VectorIndex(expected, model, vectors)


def load_index(path: Path, corpus: Release) -> VectorIndex:
    """Read one immutable snapshot of the index file, with a strict size cap."""
    if path.parent.is_symlink():
        raise IndexErrorState(
            "invalid_index", "The index directory cannot be a symbolic link."
        )
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise IndexErrorState(
                    "invalid_index", "The index must be a regular file."
                )
            data = handle.read(MAX_INDEX_BYTES + 1)
    except FileNotFoundError:
        raise IndexErrorState(
            "missing_index", "No local index is available. Build the index first."
        ) from None
    except OSError:
        raise IndexErrorState(
            "invalid_index", "The local index could not be read."
        ) from None
    if len(data) > MAX_INDEX_BYTES:
        raise IndexErrorState("invalid_index", "The index exceeds its size limit.")
    return parse_index(data, corpus)


def publish_index(path: Path, data: bytes, corpus: Release) -> VectorIndex:
    """Validate the staged file before replacing the previous index in one operation."""
    with TemporaryDirectory(dir=path.parent, prefix=".stage-") as staging:
        staged = Path(staging) / "index.json"
        with staged.open("xb") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        candidate = load_index(staged, corpus)
        os.replace(staged, path)
    return candidate


def require_model(index: VectorIndex, identity: ModelIdentity) -> None:
    if index.model != identity:
        raise IndexErrorState(
            "stale_index", "The embedding model digest changed. Rebuild the index."
        )
