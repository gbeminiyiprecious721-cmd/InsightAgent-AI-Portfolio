"""Typed corpus records, stable identity and deterministic integrity checks."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import PurePosixPath
from statistics import median
from typing import Any

from src.rag.chunking import CHUNKING_VERSION, ChunkPolicy, Span
from src.rag.extract import EXTRACTION_VERSION, Extracted
from src.rag.sources import (
    FORMATS,
    ApprovedSource,
    KnowledgeError,
    reject_sensitive_content,
    source_path,
)

DIGEST = re.compile("[0-9a-f]{64}")
DATA_FILES = ("documents.jsonl", "chunks.jsonl")
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Document:
    document_id: str
    source_path: str
    title: str
    format: str
    approval_reason: str
    approved_headings: tuple[tuple[str, ...], ...] | None
    source_sha256: str
    source_bytes: int
    source_characters: int
    selected_characters: int
    selected_sections: int
    excluded_sections: int
    chunk_count: int
    extraction_status: str = "processed"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    source_path: str
    source_sha256: str
    headings: tuple[str, ...]
    sequence: int
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    text: str
    text_sha256: str
    policy_version: str


@dataclass(frozen=True)
class Release:
    manifest: dict[str, Any]
    documents: tuple[Document, ...]
    chunks: tuple[Chunk, ...]
    files: dict[str, bytes]

    @property
    def corpus_id(self) -> str:
        return self.manifest["corpus_id"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: Any) -> bytes:
    """Canonical UTF-8 for this corpus format, independent of locale and timestamps."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def document_identity(path: str) -> str:
    return sha(path.encode("utf-8"))


def chunk_identity(chunk: Chunk) -> str:
    return sha(
        canonical(
            [
                chunk.document_id,
                chunk.source_sha256,
                chunk.policy_version,
                chunk.headings,
                chunk.start_char,
                chunk.end_char,
                chunk.text_sha256,
            ]
        )
    )


def records(
    source: ApprovedSource, raw: bytes, extracted: Extracted, spans: tuple[Span, ...]
) -> tuple[Document, tuple[Chunk, ...]]:
    """Check source coverage and put source and chunk fingerprints into the records."""
    _verify_coverage(extracted, spans)
    reject_sensitive_content(source.reason)
    for section in extracted.sections:
        # Check entire selected sections so a chunk boundary cannot hide a match.
        reject_sensitive_content(
            *section.headings, extracted.text[section.start : section.end]
        )
    path = source.path
    document = Document(
        document_identity(path),
        path,
        extracted.title,
        FORMATS[PurePosixPath(path).suffix],
        source.reason,
        source.sections,
        sha(raw),
        len(raw),
        len(extracted.text),
        sum(section.end - section.start for section in extracted.sections),
        len(extracted.sections),
        extracted.excluded_sections,
        len(spans),
    )
    chunks = []
    for sequence, span in enumerate(spans, 1):
        text = extracted.text[span.start : span.end]
        fields = {
            "document_id": document.document_id,
            "source_path": path,
            "source_sha256": document.source_sha256,
            "headings": span.headings,
            "sequence": sequence,
            "start_char": span.start,
            "end_char": span.end,
            "start_line": span.start_line,
            "end_line": span.end_line,
            "text": text,
            "text_sha256": sha(text.encode("utf-8")),
            "policy_version": CHUNKING_VERSION,
        }
        chunks.append(Chunk(chunk_identity(Chunk("", **fields)), **fields))
    return document, tuple(chunks)


def _verify_coverage(extracted: Extracted, spans: tuple[Span, ...]) -> None:
    """Check source spans independently of the splitter, including line references."""
    index = 0
    for section in extracted.sections:
        covered = section.start
        while index < len(spans) and spans[index].start < section.end:
            span = spans[index]
            if not (
                section.start <= span.start < span.end <= section.end
                and span.headings == section.headings
                and span.end > covered
                and span.start_line == extracted.text.count("\n", 0, span.start) + 1
                and span.end_line == extracted.text.count("\n", 0, span.end - 1) + 1
            ):
                raise KnowledgeError("Chunk has an invalid source span.")
            if extracted.text[covered : span.start].strip():
                raise KnowledgeError("Chunking left meaningful source text uncovered.")
            covered = span.end
            index += 1
        if extracted.text[covered : section.end].strip():
            raise KnowledgeError("Chunking left meaningful source text uncovered.")
    if index != len(spans):
        raise KnowledgeError("Chunk points outside the selected source sections.")


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _digest(value: object) -> bool:
    return isinstance(value, str) and bool(DIGEST.fullmatch(value))


def _counts(*values: object) -> bool:
    return all(type(value) is int and value >= 0 for value in values)


def _headings(value: object) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and all(map(_text, value))


def _validate_document(document: Document) -> None:
    path = source_path(document.source_path)
    if not (
        document.document_id == document_identity(document.source_path)
        and document.extraction_status == "processed"
        and document.format == FORMATS[path.suffix]
        and _text(document.title)
        and _text(document.approval_reason)
        and _digest(document.source_sha256)
        and _counts(
            document.source_bytes,
            document.source_characters,
            document.selected_characters,
            document.selected_sections,
            document.excluded_sections,
            document.chunk_count,
        )
        and document.source_bytes
        >= document.source_characters
        >= document.selected_characters
        > 0
        and document.chunk_count >= document.selected_sections > 0
        and (
            document.approved_headings is None
            or (
                isinstance(document.approved_headings, (list, tuple))
                and document.approved_headings
                and all(map(_headings, document.approved_headings))
            )
        )
    ):
        raise KnowledgeError("Invalid or missing document metadata.")
    reject_sensitive_content(document.title, document.approval_reason)


def _validate_chunk(
    chunk: Chunk, document: Document, policy: ChunkPolicy, version: str
) -> None:
    if not (
        chunk.source_path == document.source_path
        and chunk.source_sha256 == document.source_sha256
        and _headings(chunk.headings)
        and chunk.headings[0] == document.title
        and (
            document.approved_headings is None
            or any(
                tuple(chunk.headings[1 : len(parts) + 1]) == tuple(parts)
                for parts in document.approved_headings
            )
        )
        and _counts(
            chunk.sequence,
            chunk.start_char,
            chunk.end_char,
            chunk.start_line,
            chunk.end_line,
        )
        and 0 < chunk.sequence <= document.chunk_count
        and 0 <= chunk.start_char < chunk.end_char <= document.source_characters
        and 1 <= chunk.start_line <= chunk.end_line <= document.source_characters
        and chunk.policy_version == version
        and _text(chunk.text)
        and len(chunk.text) == chunk.end_char - chunk.start_char <= policy.max_chars
        and chunk.end_line - chunk.start_line
        == chunk.text.removesuffix("\n").count("\n")
        and chunk.text_sha256 == sha(chunk.text.encode("utf-8"))
        and chunk.chunk_id == chunk_identity(chunk)
    ):
        raise KnowledgeError("Invalid or missing chunk metadata, size or checksum.")
    reject_sensitive_content(*chunk.headings, chunk.text)


def _quality(documents: tuple[Document, ...], chunks: tuple[Chunk, ...]) -> dict:
    sizes = sorted(len(chunk.text) for chunk in chunks)
    return {
        "approved_documents_discovered": len(documents),
        "processed_documents": len(documents),
        "failed_documents": 0,
        "total_chunks": len(chunks),
        "empty_chunks": 0,
        "duplicate_chunk_ids": 0,
        "duplicate_source_identities": 0,
        "oversized_chunks": 0,
        "missing_source_references": 0,
        "missing_heading_context": 0,
        "source_checksum_mismatches": 0,
        "uncovered_meaningful_characters": 0,
        "unintended_sensitive_paths": 0,
        "source_bytes": sum(doc.source_bytes for doc in documents),
        "normalized_characters": sum(doc.source_characters for doc in documents),
        "selected_characters": sum(doc.selected_characters for doc in documents),
        "selected_sections": sum(doc.selected_sections for doc in documents),
        "excluded_sections": sum(doc.excluded_sections for doc in documents),
        "chunk_characters": {
            "min": sizes[0],
            "median": median(sizes),
            "p95": sizes[(95 * len(sizes) + 99) // 100 - 1],
            "max": sizes[-1],
            "under_200": sum(size < 200 for size in sizes),
        },
    }


def make_release(
    documents: tuple[Document, ...],
    chunks: tuple[Chunk, ...],
    policy: ChunkPolicy,
    *,
    extraction_version: str = EXTRACTION_VERSION,
    chunking_version: str = CHUNKING_VERSION,
) -> Release:
    """Validate the records and derive the release identity from canonical bytes."""
    by_id = {}
    paths = set()
    for doc in documents:
        _validate_document(doc)
        if doc.document_id in by_id or doc.source_path.casefold() in paths:
            raise KnowledgeError("Duplicate source identity.")
        by_id[doc.document_id] = doc
        paths.add(doc.source_path.casefold())
    if not documents or [doc.source_path for doc in documents] != sorted(
        doc.source_path for doc in documents
    ):
        raise KnowledgeError("Documents must be nonempty and in source path order.")
    previous = ("", 0)
    previous_start = -1
    counts: Counter[str] = Counter()
    chunk_ids = set()
    for chunk in chunks:
        doc = by_id.get(chunk.document_id)
        if doc is None:
            raise KnowledgeError("Chunk is missing a matching source reference.")
        _validate_chunk(chunk, doc, policy, chunking_version)
        counts[doc.document_id] += 1
        key = (chunk.source_path, chunk.sequence)
        if (
            key <= previous
            or counts[doc.document_id] != chunk.sequence
            or (key[0] == previous[0] and chunk.start_char <= previous_start)
        ):
            raise KnowledgeError("Chunks are out of order.")
        if chunk.chunk_id in chunk_ids:
            raise KnowledgeError("Duplicate chunk identity.")
        chunk_ids.add(chunk.chunk_id)
        previous, previous_start = key, chunk.start_char
    if any(counts[doc.document_id] != doc.chunk_count for doc in documents):
        raise KnowledgeError("Chunk counts do not match their source documents.")

    files = {
        name: b"".join(canonical(asdict(item)) + b"\n" for item in items)
        for name, items in zip(DATA_FILES, (documents, chunks), strict=True)
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "extraction_policy_version": extraction_version,
        "chunking_policy": {"version": chunking_version, **asdict(policy)},
        "files": {name: sha(data) for name, data in files.items()},
        "sources": [
            {
                "path": doc.source_path,
                "sha256": doc.source_sha256,
                "chunk_count": doc.chunk_count,
            }
            for doc in documents
        ],
        "quality": _quality(documents, chunks),
    }
    manifest["corpus_id"] = sha(canonical(manifest))
    files["manifest.json"] = canonical(manifest) + b"\n"
    return Release(manifest, documents, chunks, files)


def _document_from_line(line: bytes) -> Document:
    document = Document(**json.loads(line))
    if document.approved_headings is None:
        return document
    return replace(
        document, approved_headings=tuple(map(tuple, document.approved_headings))
    )


def _chunk_from_line(line: bytes) -> Chunk:
    chunk = Chunk(**json.loads(line))
    return replace(chunk, headings=tuple(chunk.headings))


def parse_release(files: dict[str, bytes]) -> Release:
    """Read an existing release and verify schema, record IDs and exact file bytes."""
    try:
        manifest = json.loads(files["manifest.json"])
        extraction = manifest["extraction_policy_version"]
        version = manifest["chunking_policy"]["version"]
        if not _text(extraction) or not _text(version):
            raise KnowledgeError("Invalid corpus policy version.")
        policy = ChunkPolicy(
            manifest["chunking_policy"]["max_chars"],
            manifest["chunking_policy"]["overlap_chars"],
        )
        docs = tuple(map(_document_from_line, files[DATA_FILES[0]].splitlines()))
        chunks = tuple(map(_chunk_from_line, files[DATA_FILES[1]].splitlines()))
        release = make_release(
            docs,
            chunks,
            policy,
            extraction_version=extraction,
            chunking_version=version,
        )
    except (
        KeyError,
        TypeError,
        UnicodeError,
        AttributeError,
        json.JSONDecodeError,
        RecursionError,
    ):
        raise KnowledgeError("Invalid corpus record schema.") from None
    if release.files != files:
        raise KnowledgeError("Corpus manifest or file checksum mismatch.")
    return release
