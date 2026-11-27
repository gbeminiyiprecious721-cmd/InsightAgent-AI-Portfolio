"""Deterministic TF-IDF ranking shared by retrieval and evaluation."""

import re
from collections import Counter
from math import log, sqrt

from src.rag.corpus import Release

WORDS = re.compile(r"[a-z0-9]+")
TOP_K = 10


def _tf(text: str) -> Counter:
    return Counter(WORDS.findall(text.lower()))


class LexicalBaseline:
    """Cosine similarity over simple TF-IDF vectors using the same input text."""

    def __init__(self, corpus: Release):
        counts = {
            chunk.chunk_id: _tf(" ".join(chunk.headings) + " " + chunk.text)
            for chunk in corpus.chunks
        }
        document_frequency = Counter(term for row in counts.values() for term in row)
        self.idf = {
            term: log((1 + len(counts)) / (1 + freq)) + 1
            for term, freq in document_frequency.items()
        }
        self.rows = {cid: self._weights(row) for cid, row in counts.items()}

    def _weights(self, counts: Counter) -> dict[str, float]:
        weights = {
            term: count * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }
        norm = sqrt(sum(value**2 for value in weights.values()))
        return {term: value / norm for term, value in weights.items()}

    def rank(self, query: str, limit: int = TOP_K) -> list[tuple[str, float]]:
        """Top ``limit`` chunks by score (production uses the default of 10)."""
        weights = self._weights(_tf(query))
        scores = (
            (cid, sum(value * row.get(term, 0) for term, value in weights.items()))
            for cid, row in self.rows.items()
        )
        return sorted(scores, key=lambda result: (-result[1], result[0]))[:limit]
