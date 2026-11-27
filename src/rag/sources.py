"""Read explicitly approved, bounded local documents without following links."""

import json
import os
import re
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MAX_SOURCE_BYTES = 256 * 1024
MAX_SOURCES = 50
SOURCE_MANIFEST = Path("configs/knowledge_sources.json")
FORMATS = {".md": "markdown", ".txt": "text"}
SAFE_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SENSITIVE_PATH = re.compile(
    r"(?:^|[._/-])(?:env|agent[s]?|claude|credentials?|secrets?|passfile|pgpass|"
    r"pg[_-](?:hba|ident)|passwords?|security|private|chats?|history|backups?|"
    r"dumps?|logs?|eval)(?:[._/-]|$)",
    re.IGNORECASE,
)
SENSITIVE_CONTENT = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|\b[a-z][a-z0-9+.-]*://[^\s/@:<>]+:[^\s/@<>]+@"
    r"|\b(?:pgpassword|pgpassfile|password|api[_-]?key|api[_-]?token|client[_-]?secret)"
    r"\b[\"']?[ \t]*[:=][ \t]*[\"']?[^\s\"'`<>{},;]+"
    r"|\b(?:gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|sk-(?:proj-)?[a-z0-9_-]{20,})\b"
    r"|(?:\bfile://|(?<![\w/]))(?:/(?:Users|home|private/var/folders)/|[a-z]:[\\/]Users[\\/])",
    re.IGNORECASE,
)
# The published cleaning log defines how metrics are computed and has been reviewed.
POLICY_LOG = "docs/cleaning-log.md"
INTERNAL_FILES = {
    "docs/decisions.md",
    "docs/demo_guide.md",
    "docs/engineering_standards.md",
    "docs/llm.md",
    "docs/knowledge_ingestion.md",
    "docs/postgresql_design.md",
    "docs/project_context.md",
    "docs/project_status.md",
    "docs/workflow.md",
}


class KnowledgeError(ValueError):
    """Safe failure message suitable for the ingestion report."""


def reject_sensitive_content(*texts: str) -> None:
    """Screen for common credential and private path forms without echoing them."""
    if any(SENSITIVE_CONTENT.search(text) for text in texts):
        raise KnowledgeError(
            "Potentially sensitive content in the approved knowledge text."
        )


@dataclass(frozen=True)
class ApprovedSource:
    path: str
    reason: str
    # Full heading paths relative to the document title. None approves all sections.
    sections: tuple[tuple[str, ...], ...] | None = None


def source_path(value: object) -> PurePosixPath:
    """Validate an approved-path candidate without inspecting the filesystem."""
    if not isinstance(value, str) or len(value) > 240:
        raise KnowledgeError("Source path must be a short repository-relative path.")
    parts = value.split("/")
    if (
        len(parts) < 2
        or parts[0] != "docs"
        or not all(SAFE_PART.fullmatch(part) for part in parts)
    ):
        raise KnowledgeError(
            "Source path must stay inside docs/ and use visible paths."
        )
    path = PurePosixPath(*parts)
    if value.casefold() in INTERNAL_FILES or (
        value != POLICY_LOG and SENSITIVE_PATH.search(value)
    ):
        raise KnowledgeError(
            "The source path is reserved for internal or sensitive files."
        )
    if path.suffix not in FORMATS:
        raise KnowledgeError("Only .md and .txt source files are supported.")
    return path


def load_allowlist(path: Path) -> tuple[ApprovedSource, ...]:
    """Read the reviewed application configuration. Entries are sorted by source path."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_SOURCE_BYTES + 1)
        if len(raw) > MAX_SOURCE_BYTES:
            raise KnowledgeError("The source manifest exceeds the size limit.")
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        raise KnowledgeError("Could not read the UTF-8 JSON source manifest.") from None
    if (
        not isinstance(data, dict)
        or set(data) != {"schema_version", "sources"}
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or not isinstance(data["sources"], list)
        or not 1 <= len(data["sources"]) <= MAX_SOURCES
    ):
        raise KnowledgeError("Invalid source manifest schema or source count.")
    result = []
    seen = set()
    for index, entry in enumerate(data["sources"], 1):
        try:
            if (
                not isinstance(entry, dict)
                or not {"path", "reason"}
                <= set(entry)
                <= {"path", "reason", "sections"}
                or not isinstance(entry["reason"], str)
                or not entry["reason"].strip()
                or len(entry["reason"]) > 300
                or not entry["reason"].isprintable()
            ):
                raise KnowledgeError("Expected a path and a short approval reason.")
            path = source_path(entry["path"])
            if str(path).casefold() in seen:
                raise KnowledgeError("Duplicate source identity.")
            selectors = (
                _section_paths(entry["sections"]) if "sections" in entry else None
            )
            if selectors and path.suffix != ".md":
                raise KnowledgeError(
                    "Section selection is only available for Markdown."
                )
        except KnowledgeError as error:
            raise KnowledgeError(f"Manifest entry {index}: {error}") from None
        seen.add(str(path).casefold())
        result.append(ApprovedSource(str(path), entry["reason"], selectors))
    return tuple(sorted(result, key=lambda source: source.path))


def _section_paths(value: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, list) or not value:
        raise KnowledgeError("Section selection needs at least one heading path.")
    result = []
    for parts in value:
        if (
            not isinstance(parts, list)
            or not parts
            or not all(
                isinstance(part, str) and part.strip() and part.isprintable()
                for part in parts
            )
        ):
            raise KnowledgeError("A heading path must contain nonempty heading names.")
        result.append(tuple(parts))
    if len(set(result)) != len(result):
        raise KnowledgeError("Duplicate heading selection.")
    return tuple(sorted(result))


def read_source(root: Path, source: ApprovedSource) -> bytes:
    """Open each path component relative to a directory descriptor, without symlinks."""
    path = source_path(source.path)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        with ExitStack() as stack:
            directory = os.open(root, directory_flags)
            stack.callback(os.close, directory)
            for part in path.parts[:-1]:
                directory = os.open(part, directory_flags, dir_fd=directory)
                stack.callback(os.close, directory)
            descriptor = os.open(
                path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
            )
            with os.fdopen(descriptor, "rb") as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise KnowledgeError(
                        "Source must be a regular file without hard links."
                    )
                if info.st_size > MAX_SOURCE_BYTES:
                    raise KnowledgeError("Source exceeds the size limit.")
                data = handle.read(MAX_SOURCE_BYTES + 1)
                if len(data) > MAX_SOURCE_BYTES:
                    raise KnowledgeError("Source exceeds the size limit.")
                return data
    except OSError:
        raise KnowledgeError(
            "Source is missing, unreadable, or a symbolic link."
        ) from None
