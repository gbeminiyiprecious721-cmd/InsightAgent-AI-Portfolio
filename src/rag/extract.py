"""Extract source sections without rendering or rewriting Markdown."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

from src.rag.sources import ApprovedSource, KnowledgeError

EXTRACTION_VERSION = "1"
ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
INVALID_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class Section:
    headings: tuple[str, ...]
    start: int
    end: int


@dataclass(frozen=True)
class Extracted:
    title: str
    text: str
    sections: tuple[Section, ...]
    excluded_sections: int
    fences: tuple[tuple[int, int], ...]


def lines(text: str) -> Iterator[tuple[int, int, str]]:
    """Yield offsets and content using LF only, retaining other Unicode separators."""
    start = 0
    for line in text.split("\n"):
        end = min(start + len(line) + 1, len(text))
        if start < end:
            yield start, end, line
        start = end


def _markdown_sections(
    text: str, fallback_title: str
) -> tuple[str, tuple[Section, ...], tuple[tuple[int, int], ...]]:
    headings = []
    fences = []
    opened = None
    for start, end, line in lines(text):
        fence = FENCE.match(line)
        if opened:
            marker, fence_start = opened
            if (
                fence
                and fence[1][0] == marker[0]
                and len(fence[1]) >= len(marker)
                and not fence[2].strip()
            ):
                fences.append((fence_start, end))
                opened = None
            continue
        if fence:
            opened = (fence[1], start)
            continue
        match = ATX.match(line)
        if match:
            name = re.sub(r"[ \t]+#+$", "", match[2]).strip()
            if name:
                headings.append((len(match[1]), name, start))
    if opened:
        raise KnowledgeError("Markdown contains an unclosed fenced code block.")

    first_is_title = headings and headings[0][0] == 1
    title = headings[0][1] if first_is_title else fallback_title
    stack: list[tuple[int, str]] = []
    sections = []
    section_start = 0
    for level, name, start in headings[1 if first_is_title else 0 :]:
        if text[section_start:start].strip():
            sections.append(
                Section((title, *(entry[1] for entry in stack)), section_start, start)
            )
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, name))
        section_start = start
    sections.append(
        Section((title, *(entry[1] for entry in stack)), section_start, len(text))
    )
    return title, tuple(sections), tuple(fences)


def extract(source: ApprovedSource, raw: bytes) -> Extracted:
    """Decode strictly and select whole heading subtrees from the reviewed manifest."""
    try:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeError:
        raise KnowledgeError("Source is not valid UTF-8.") from None
    if not text.strip() or INVALID_CONTROL.search(text):
        raise KnowledgeError(
            "Source is empty or contains unsupported control characters."
        )
    fallback = PurePosixPath(source.path).stem
    if source.path.endswith(".txt"):
        return Extracted(fallback, text, (Section((fallback,), 0, len(text)),), 0, ())

    title, sections, fences = _markdown_sections(text, fallback)
    if source.sections is None:
        return Extracted(
            title, text, _join_heading_only_parents(text, sections), 0, fences
        )

    for selector in source.sections:
        matches = sum(section.headings[1:] == selector for section in sections)
        if matches != 1:
            raise KnowledgeError("An approved heading path is missing or ambiguous.")
    selected = tuple(
        section
        for section in sections
        if any(
            section.headings[1 : len(selector) + 1] == selector
            for selector in source.sections
        )
    )
    return Extracted(
        title,
        text,
        _join_heading_only_parents(text, selected),
        len(sections) - len(selected),
        fences,
    )


def _join_heading_only_parents(
    text: str, sections: tuple[Section, ...]
) -> tuple[Section, ...]:
    """Carry a standalone parent heading into its first selected child."""
    result: list[Section] = []
    for section in sections:
        start = section.start
        if result:
            parent = result[-1]
            parent_text = text[parent.start : parent.end].strip()
            if (
                parent.end == start
                and section.headings[:-1] == parent.headings
                and "\n" not in parent_text
                and ATX.fullmatch(parent_text)
            ):
                start = result.pop().start
        result.append(Section(section.headings, start, section.end))
    return tuple(result)
