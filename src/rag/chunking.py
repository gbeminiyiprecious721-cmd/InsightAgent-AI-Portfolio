"""Split selected sections into bounded, source-addressable spans."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from src.rag.extract import Extracted, Section, lines
from src.rag.sources import KnowledgeError

CHUNKING_VERSION = "1"


@dataclass(frozen=True)
class ChunkPolicy:
    max_chars: int = 1_600
    overlap_chars: int = 260

    def __post_init__(self) -> None:
        if (
            type(self.max_chars) is not int
            or type(self.overlap_chars) is not int
            or not 100 <= self.max_chars <= 8_000
            or not 0 <= self.overlap_chars <= self.max_chars // 3
        ):
            raise KnowledgeError(
                "Chunk size must be 100–8,000 characters; overlap must be 0–one third."
            )


@dataclass(frozen=True)
class Span:
    headings: tuple[str, ...]
    start: int
    end: int
    start_line: int
    end_line: int


def _block_ends(extracted: Extracted, section: Section) -> list[int]:
    """Keep paragraphs, list items and table rows together until a blank line."""
    ends = []
    fence_positions = dict(extracted.fences)
    fence_end = section.start
    text = extracted.text[section.start : section.end]
    for local_start, local_end, line in lines(text):
        start = section.start + local_start
        if start < fence_end:
            continue
        if start in fence_positions:
            if start > section.start:
                ends.append(start)
            fence_end = fence_positions[start]
            # Leave trailing line breaks with the fence if a blank line follows.
            end = (
                fence_end + 1
                if extracted.text[fence_end : fence_end + 1] == "\n"
                else fence_end
            )
            ends.append(min(end, section.end))
        elif not line.strip():
            ends.append(section.start + local_end)
    return sorted(
        {end for end in ends if section.start < end < section.end} | {section.end}
    )


def _split_block(text: str, start: int, end: int, limit: int) -> list[int]:
    """For a long block prefer complete lines, then words, then an exact cut."""
    cuts = []
    while end - start > limit:
        stop = start + limit
        middle = start + limit // 2
        last_break = text.rfind("\n", middle, stop)
        if last_break == -1:
            last_break = text.rfind(" ", middle, stop)
        start = last_break + 1 if last_break != -1 else stop
        cuts.append(start)
    return [*cuts, end]


def chunk_spans(extracted: Extracted, policy: ChunkPolicy) -> tuple[Span, ...]:
    """Split within sections and add whole-block overlap where it fits."""
    starts = [
        0,
        *(index + 1 for index, char in enumerate(extracted.text) if char == "\n"),
    ]
    spans = []
    for section in extracted.sections:
        points = [section.start]
        for end in _block_ends(extracted, section):
            points.extend(
                _split_block(extracted.text, points[-1], end, policy.max_chars)
            )

        start_index = 0
        while start_index < len(points) - 1:
            start = points[start_index]
            end_index = bisect_right(points, start + policy.max_chars) - 1
            end = points[end_index]
            if extracted.text[start:end].strip():
                spans.append(
                    Span(
                        section.headings,
                        start,
                        end,
                        bisect_right(starts, start),
                        bisect_right(starts, end - 1),
                    )
                )
            if end == section.end:
                break
            # An overlap must leave room for the far side of the boundary.
            earliest = max(
                end - policy.overlap_chars, points[end_index + 1] - policy.max_chars
            )
            start_index = bisect_left(points, earliest, start_index + 1, end_index)
    return tuple(spans)
