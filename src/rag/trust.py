"""The single evidence gate between the approved corpus and answer generation.

Stage 5.7a. Only ``EvidenceGate.admit`` creates ``TrustedPassage`` values, and
only trusted passages can be cited. The gate is built from a ``Release`` that
``store.current_release`` has already verified (every chunk's text hash, its
content-derived chunk ID and the manifest-hashed corpus ID), so admitting a
chunk is an exact comparison with that immutable record. Text is not hashed
again on every request.

What the gate guarantees:
- a trusted passage is byte-for-byte a chunk of the release the gate was built
  from: same chunk ID, text, text hash, document, source path, source version
  (source_sha256), headings and line span;
- a modified, forged, unknown or stale chunk (not in that release) is refused;
- a synthetic release (evaluation fixtures) is refused unless the caller opts in
  explicitly with ``allow_synthetic=True``; production code never does.

Limit of the seal: it is a Python-level convention (a module-private object), not
a security boundary against code running in this process. Code that deliberately
imports ``_SEAL`` or ``evidence._compose`` can bypass it; a unit test enforces that
no ``src/rag`` module imports the evaluation fixture facility.

What it cannot guarantee: that the approved text is true. Provenance shows where
text came from. A genuinely approved document can still be wrong, and other
controls (review before ingestion, fact checks) must cover that.
"""

from dataclasses import dataclass, field

from src.rag.corpus import Chunk, Release

# Present only in releases built by the evaluation fixture facility.
SYNTHETIC_MARKER = "synthetic_fixture"

_SEAL = object()  # module-private: TrustedPassage values come only from the gate


class EvidenceIntegrityError(ValueError):
    """Evidence failed identity or integrity checks. Safe, content-free message."""

    reason = "invalid_evidence"


@dataclass(frozen=True)
class TrustedPassage:
    """A chunk admitted by an EvidenceGate. Do not construct directly."""

    chunk: Chunk = field(repr=False)
    title: str
    corpus_id: str
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _SEAL:
            raise EvidenceIntegrityError(
                "Trusted passages are created only by the evidence gate."
            )


def is_trusted(passage: object, corpus_id: str) -> bool:
    """True for a sealed passage admitted from the release ``corpus_id``."""
    return (
        isinstance(passage, TrustedPassage)
        and passage._seal is _SEAL
        and bool(corpus_id)
        and passage.corpus_id == corpus_id
    )


def is_synthetic(release: Release) -> bool:
    return bool(release.manifest.get(SYNTHETIC_MARKER))


class EvidenceGate:
    """Admit chunks only if they are exactly chunks of one verified release."""

    def __init__(self, release: Release, *, allow_synthetic: bool = False):
        if not isinstance(release, Release):
            raise EvidenceIntegrityError("The evidence gate needs a corpus release.")
        if is_synthetic(release) and not allow_synthetic:
            raise EvidenceIntegrityError("Synthetic releases are for evaluation only.")
        corpus_id = release.manifest.get("corpus_id")
        if not isinstance(corpus_id, str) or not corpus_id:
            raise EvidenceIntegrityError("The release has no corpus identity.")
        self.corpus_id = corpus_id
        self._chunks = {chunk.chunk_id: chunk for chunk in release.chunks}
        self._documents = {doc.document_id: doc for doc in release.documents}

    def admit(self, chunk: object) -> TrustedPassage:
        """Return a trusted passage, or raise EvidenceIntegrityError (fail closed)."""
        if not isinstance(chunk, Chunk):
            raise EvidenceIntegrityError("Evidence is not a corpus chunk.")
        record = self._chunks.get(chunk.chunk_id)
        document = self._documents.get(chunk.document_id)
        if (
            record is None  # forged, unknown or from another release
            or record != chunk  # modified text, hash, span, headings or source
            or document is None  # unknown source
            or document.source_path != chunk.source_path
            or document.source_sha256 != chunk.source_sha256  # other source version
        ):
            raise EvidenceIntegrityError("Evidence did not match the approved corpus.")
        return TrustedPassage(record, document.title, self.corpus_id, _SEAL)

    def admit_all(self, chunks) -> tuple[TrustedPassage, ...]:
        return tuple(self.admit(chunk) for chunk in chunks)

    def holds(self, passage: object) -> bool:
        """True when ``passage`` was admitted from this gate's release."""
        return (
            is_trusted(passage, self.corpus_id)
            and self._chunks.get(passage.chunk.chunk_id) == passage.chunk
        )
