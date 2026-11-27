"""Publish complete immutable corpus directories behind an atomic local pointer."""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from src.rag.corpus import DATA_FILES, DIGEST, Release, parse_release
from src.rag.release_review import ReleaseReview, require_release_review
from src.rag.sources import KnowledgeError

CORPUS_DIR = Path("data/processed/knowledge")
RELEASE_FILES = (*DATA_FILES, "manifest.json")


@contextmanager
def writer_lock(output: Path) -> Iterator[None]:
    """Keep two rebuilds from replacing the pointer based on the same old state."""
    if output.is_symlink() or (output / "releases").is_symlink():
        raise KnowledgeError("Corpus output and releases must be local directories.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".publish.lock").open("ab") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _read_directory(directory: Path, expected_id: str) -> Release:
    try:
        if directory.is_symlink() or any(
            (directory / name).is_symlink() for name in RELEASE_FILES
        ):
            raise KnowledgeError("Corpus releases cannot contain symbolic links.")
        release = parse_release(
            {name: (directory / name).read_bytes() for name in RELEASE_FILES}
        )
    except OSError:
        raise KnowledgeError("Corpus release is missing or unreadable.") from None
    if release.corpus_id != expected_id:
        raise KnowledgeError(
            "Corpus release identity differs from its directory or pointer."
        )
    return release


def current_release(output: Path) -> Release | None:
    """Resolve the active immutable release once, then read and verify its records."""
    if (
        output.is_symlink()
        or (output / "releases").is_symlink()
        or (output / "CURRENT").is_symlink()
    ):
        raise KnowledgeError("Corpus paths and pointer cannot be symbolic links.")
    try:
        with (output / "CURRENT").open("rb") as pointer:
            encoded = pointer.read(66)
    except FileNotFoundError:
        return None
    except OSError:
        raise KnowledgeError("Corpus pointer is unreadable.") from None
    try:
        identifier = encoded.decode("ascii").removesuffix("\n")
    except UnicodeError:
        raise KnowledgeError("Corpus pointer is invalid.") from None
    if (
        not DIGEST.fullmatch(identifier)
        or encoded != identifier.encode("ascii") + b"\n"
    ):
        raise KnowledgeError("Corpus pointer is invalid.")
    return _read_directory(output / "releases" / identifier, identifier)


def read_release(output: Path, identifier: str) -> Release:
    """Read a retained verified release without resolving or changing CURRENT."""
    if (
        not DIGEST.fullmatch(identifier)
        or output.is_symlink()
        or (output / "releases").is_symlink()
    ):
        raise KnowledgeError("Invalid corpus release location.")
    return _read_directory(output / "releases" / identifier, identifier)


def publish_release(
    output: Path, release: Release, *, review: ReleaseReview | None = None
) -> None:
    """Publish only after review. Call under the corpus writer lock."""
    # Validate the very bundle that would be published before evaluating it.
    if parse_release(release.files) != release:
        raise KnowledgeError("Corpus release differs from its verified bundle.")
    require_release_review(release, review)
    _publish_release(output, release)


def _publish_release(output: Path, release: Release) -> None:
    """Stage and verify the files, then switch readers to the complete release."""
    releases = output / "releases"
    releases.mkdir(exist_ok=True)
    destination = releases / release.corpus_id
    with TemporaryDirectory(prefix=".stage-", dir=output) as staging:
        workspace = Path(staging)
        if destination.exists() or destination.is_symlink():
            # An earlier failure can leave a complete yet inactive release.
            existing = _read_directory(destination, release.corpus_id)
            if existing.files != release.files:
                raise KnowledgeError(
                    "A different release already has this corpus identity."
                )
        else:
            bundle = workspace / "release"
            bundle.mkdir()
            for name, data in release.files.items():
                (bundle / name).write_bytes(data)
            _read_directory(bundle, release.corpus_id)
            bundle.rename(destination)

        pointer = workspace / "CURRENT"
        pointer.write_text(release.corpus_id + "\n", encoding="ascii")
        os.replace(pointer, output / "CURRENT")


def compare_releases(previous: Release | None, release: Release) -> dict:
    """Compare source policy and content separately from the chosen chunking policy."""
    before = {doc.source_path: doc for doc in previous.documents} if previous else {}
    after = {doc.source_path: doc for doc in release.documents}
    common = sorted(before.keys() & after.keys())
    modified = [
        path
        for path in common
        if (
            before[path].source_sha256,
            before[path].approved_headings,
            before[path].approval_reason,
        )
        != (
            after[path].source_sha256,
            after[path].approved_headings,
            after[path].approval_reason,
        )
    ]
    return {
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "modified": modified,
        "unchanged": [path for path in common if path not in modified],
        "chunking_policy_changed": bool(
            previous
            and previous.manifest["chunking_policy"]
            != release.manifest["chunking_policy"]
        ),
        "extraction_policy_changed": bool(
            previous
            and previous.manifest["extraction_policy_version"]
            != release.manifest["extraction_policy_version"]
        ),
    }
