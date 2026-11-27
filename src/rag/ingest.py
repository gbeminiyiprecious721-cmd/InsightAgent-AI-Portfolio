"""Build or check the approved local corpus with no model or database connection."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

from src.rag.chunking import ChunkPolicy, chunk_spans
from src.rag.corpus import Chunk, Document, Release, make_release, records
from src.rag.corpus_audit import CANDIDATE, REFERENCE_CORPUS, reference_snapshot
from src.rag.extract import extract
from src.rag.release_review import ReleaseReview
from src.rag.sources import SOURCE_MANIFEST, KnowledgeError, load_allowlist, read_source
from src.rag.store import (
    CORPUS_DIR,
    compare_releases,
    current_release,
    publish_release,
    read_release,
    writer_lock,
)

REPOSITORY = Path(__file__).resolve().parents[2]


def _prepare(
    root: Path, manifest: Path, policy: ChunkPolicy
) -> tuple[tuple[Document, ...], tuple[Chunk, ...], dict[str, Any]]:
    approved = load_allowlist(manifest)
    documents: list[Document] = []
    chunks: list[Chunk] = []
    failures = []
    discovered = 0
    extraction_s = chunking_s = 0.0
    for source in approved:
        start = perf_counter()
        try:
            raw = read_source(root, source)
        except KnowledgeError as error:
            failures.append(
                {"path": source.path, "status": "rejected", "reason": str(error)}
            )
            continue
        discovered += 1
        try:
            extracted = extract(source, raw)
        except KnowledgeError as error:
            failures.append(
                {"path": source.path, "status": "failed", "reason": str(error)}
            )
            continue
        finally:
            extraction_s += perf_counter() - start

        start = perf_counter()
        try:
            document, found = records(
                source, raw, extracted, chunk_spans(extracted, policy)
            )
        except KnowledgeError as error:
            failures.append(
                {"path": source.path, "status": "failed", "reason": str(error)}
            )
            continue
        finally:
            chunking_s += perf_counter() - start
        documents.append(document)
        chunks.extend(found)

    return (
        tuple(documents),
        tuple(chunks),
        {
            "approved_documents": len(approved),
            "approved_documents_discovered": discovered,
            "processed_documents": len(documents),
            "rejected_or_failed_documents": len(failures),
            "failures": failures,
            "extraction_seconds": round(extraction_s, 6),
            "chunking_seconds": round(chunking_s, 6),
        },
    )


def prepare_release(root: Path, manifest: Path, policy: ChunkPolicy) -> Release:
    """Produce the proposed bundle in memory, without touching CURRENT."""
    documents, chunks, report = _prepare(root, manifest, policy)
    if report["failures"]:
        raise KnowledgeError("Cannot audit a proposal with failed source extraction.")
    return make_release(documents, chunks, policy)


def _build(
    root: Path,
    manifest: Path,
    output: Path,
    policy: ChunkPolicy,
    *,
    check: bool,
    review: ReleaseReview | None = None,
) -> dict[str, Any]:
    started = perf_counter()
    previous = current_release(output)
    documents, chunks, report = _prepare(root, manifest, policy)
    if report["failures"]:
        return {
            **report,
            "status": "failed",
            "active_corpus_id": previous.corpus_id if previous else None,
            "total_seconds": round(perf_counter() - started, 6),
        }

    release = make_release(documents, chunks, policy)
    changes = compare_releases(previous, release)
    same = previous is not None and release.corpus_id == previous.corpus_id
    if check:
        status = "verified" if same else "outdated"
    elif same:
        status = "unchanged"
    else:
        publish_release(output, release, review=review)
        status = "published"
    return {
        **report,
        "status": status,
        "corpus_id": release.corpus_id,
        "changes": changes,
        "quality": release.manifest["quality"],
        "corpus_bytes": sum(map(len, release.files.values())),
        "total_seconds": round(perf_counter() - started, 6),
    }


# A frozen dataclass, so one shared default instance is safe.
DEFAULT_POLICY = ChunkPolicy()


def rebuild(
    root: Path,
    manifest: Path,
    output: Path,
    policy: ChunkPolicy = DEFAULT_POLICY,
    *,
    check: bool = False,
    review: ReleaseReview | None = None,
) -> dict[str, Any]:
    """Build the whole reviewed corpus or check the current release without writing."""
    if check:
        return _build(root, manifest, output, policy, check=True)
    with writer_lock(output):
        return _build(root, manifest, output, policy, check=False, review=review)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without writing.")
    defaults = ChunkPolicy()
    parser.add_argument("--max-chars", type=int, default=defaults.max_chars)
    parser.add_argument("--overlap-chars", type=int, default=defaults.overlap_chars)
    parser.add_argument("--review-register", type=Path)
    parser.add_argument("--review-approval", type=Path)
    parser.add_argument("--review-revision")
    parser.add_argument("--review-approval-sha256")
    args = parser.parse_args()
    review_inputs = (
        args.review_register,
        args.review_approval,
        args.review_revision,
        args.review_approval_sha256,
    )
    if any(review_inputs) and not all(review_inputs):
        parser.error(
            "Register, separate approval, its trusted digest and source revision must be supplied together."
        )
    try:
        review = None
        if all(review_inputs):
            reference = read_release(REPOSITORY / CORPUS_DIR, REFERENCE_CORPUS)
            snapshot = reference_snapshot(REPOSITORY / CANDIDATE, reference)
            review = ReleaseReview(
                *review_inputs[:2],
                reference,
                snapshot,
                args.review_revision,
                args.review_approval_sha256,
            )
        result = rebuild(
            REPOSITORY,
            REPOSITORY / SOURCE_MANIFEST,
            REPOSITORY / CORPUS_DIR,
            ChunkPolicy(args.max_chars, args.overlap_chars),
            check=args.check,
            review=review,
        )
    except (KnowledgeError, OSError) as error:
        # Filesystem exceptions may expose an absolute path.
        reason = (
            str(error)
            if isinstance(error, KnowledgeError)
            else "Corpus storage operation failed."
        )
        print(json.dumps({"status": "failed", "reason": reason}), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result["status"] in {"failed", "outdated"})


if __name__ == "__main__":
    raise SystemExit(main())
