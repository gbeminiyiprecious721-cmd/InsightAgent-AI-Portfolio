"""Stable result contract for a future Ask AI page (Stage 5.5).

``ask`` wraps ``answer_question`` and returns an ``AskResult`` with one of six
outcomes. The page should branch on ``outcome`` only, show ``message`` as the
user-facing explanation and show ``answer`` and ``citations`` only when the
outcome is ``answered``.

Stage 5.6 adds reason codes without new outcomes: ``execution_request`` (a request
to run SQL, code, commands or network calls) maps to INVALID_REQUEST; claims that
conflict with other supplied evidence (``verification_failed:conflicting_claims``)
or present an operation as executed (``verification_failed:execution_claim``) map
to INSUFFICIENT_EVIDENCE.

The result never contains prompts, raw model output, model reasoning, exception
messages, absolute paths or credentials. Reason codes and diagnostics come from
fixed vocabularies defined in this repository.
"""

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from time import perf_counter_ns

from src.llm.client import OllamaClient
from src.rag.answering import RagAnswer, RagConfig, answer_question
from src.rag.retrieval import ROOT, Encoder
from src.rag.store import CORPUS_DIR
from src.rag.vector_index import INDEX_PATH

logger = logging.getLogger(__name__)


class Outcome(StrEnum):
    ANSWERED = "answered"  # verified claims, possibly partial (see AskResult.partial)
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # no verified answer to show
    INVALID_REQUEST = "invalid_request"  # the question itself was rejected
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"  # a local service failed
    STALE_INDEX = "stale_index"  # the knowledge index needs an operator rebuild
    INTERNAL_ERROR = "internal_error"  # an unexpected fault; details only in logs


# Reasons that reject the request itself rather than the evidence.
INVALID_REASONS = frozenset(
    {"invalid_question", "sensitive_input", "unsafe_request", "execution_request"}
)
# Declines from the scope gate: the approved documents cannot cover the question.
OUT_OF_SCOPE_REASONS = frozenset(
    {
        "unsupported_dataset",
        "unsupported_period",
        "forecast_request",
        "calculation_request",
    }
)
DEPENDENCY_REASONS = frozenset(
    {"embedding_unavailable", "model_unavailable", "model_timeout"}
)
# Index states that an operator fixes by rebuilding the corpus or index.
STALE_STATES = frozenset(
    {
        "stale_index",
        "missing_index",
        "invalid_index",
        "missing_corpus",
        "invalid_corpus",
    }
)
RETRYABLE_REASONS = frozenset({"model_timeout", "model_unavailable"})
INTERNAL_MESSAGE = "Something went wrong. The question was not answered."


@dataclass(frozen=True)
class DisplayCitation:
    """A verified citation, safe to display."""

    number: int
    document: str  # repository-relative path of the approved document
    title: str
    section: str  # heading path, joined with " > "
    lines: str  # source line range, for example "12-18"
    quote: str  # exact text that supports the claim
    chunk_id: str


@dataclass(frozen=True)
class AskResult:
    outcome: Outcome
    message: str  # safe, fixed explanation; empty when answered in full
    reason: str | None = None  # fixed reason code for diagnostics
    answer: str = ""  # rendered verified claims; empty unless answered
    partial: bool = False  # True when some of the question remains unknown
    unknowns: tuple[str, ...] = ()
    citations: tuple[DisplayCitation, ...] = ()
    corpus_id: str | None = None
    index_id: str | None = None
    model: str | None = None
    embedding_digest: str | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)
    retryable: bool = False
    # Optional, safe-to-display diagnostics: fixed codes and counts only.
    diagnostics: dict[str, str | int] = field(default_factory=dict)


def outcome_for(result: RagAnswer) -> Outcome:
    """Map a RagAnswer to one contract outcome."""
    if result.status in ("answered", "partial"):
        return Outcome.ANSWERED
    reason = (result.reason or "").split(":", 1)[0]
    if reason in INVALID_REASONS:
        return Outcome.INVALID_REQUEST
    if reason in DEPENDENCY_REASONS:
        return Outcome.DEPENDENCY_UNAVAILABLE
    if reason == "index_unavailable":
        if result.detail in STALE_STATES:
            return Outcome.STALE_INDEX
        return Outcome.DEPENDENCY_UNAVAILABLE
    # Out-of-scope declines, missing evidence and answers that failed verification
    # all mean the same to a reader: there is no verified answer to show.
    return Outcome.INSUFFICIENT_EVIDENCE


def to_result(result: RagAnswer) -> AskResult:
    outcome = outcome_for(result)
    reason = (result.reason or "").split(":", 1)[0] or None
    answered = outcome is Outcome.ANSWERED
    diagnostics: dict[str, str | int] = {}
    if result.reason:
        diagnostics["reason"] = result.reason  # fixed codes, e.g. "x:weak_support"
    if result.detail:
        diagnostics["detail"] = result.detail
    diagnostics["evidence_passages"] = len(result.provenance.evidence_chunk_ids)
    diagnostics["candidate_passages"] = len(result.provenance.candidate_chunk_ids)
    return AskResult(
        outcome=outcome,
        message=result.message,
        reason=reason,
        answer=result.answer if answered else "",
        partial=answered and result.status == "partial",
        unknowns=result.unknowns if answered else (),
        citations=(
            tuple(
                DisplayCitation(
                    c.number,
                    c.source_path,
                    c.title,
                    " > ".join(c.headings),
                    f"{c.start_line}-{c.end_line}",
                    c.quote,
                    c.chunk_id,
                )
                for c in result.citations
            )
            if answered
            else ()
        ),
        corpus_id=result.provenance.corpus_id,
        index_id=result.provenance.index_id,
        model=result.provenance.model,
        embedding_digest=result.provenance.embedding_digest,
        latency_ms=dict(result.timings_ms),
        retryable=reason in RETRYABLE_REASONS,
        diagnostics=diagnostics,
    )


def ask(
    question: str,
    *,
    encoder: Encoder,
    llm: OllamaClient,
    config: RagConfig | None = None,
    corpus_dir: Path = ROOT / CORPUS_DIR,
    index_path: Path = ROOT / INDEX_PATH,
) -> AskResult:
    """Answer a question and never raise: unexpected faults become INTERNAL_ERROR.

    Request timeouts are enforced by the clients' own timeouts and surface as
    DEPENDENCY_UNAVAILABLE with reason ``model_timeout`` (retryable).
    """
    started = perf_counter_ns()
    try:
        result = answer_question(
            question,
            encoder=encoder,
            llm=llm,
            config=config,
            corpus_dir=corpus_dir,
            index_path=index_path,
        )
    except Exception as error:  # noqa: BLE001 - the contract must not raise
        # Log the exception type only: messages can carry paths or question text.
        logger.error("rag internal error type=%s", type(error).__name__)
        elapsed = round((perf_counter_ns() - started) / 1e6, 1)
        return AskResult(
            Outcome.INTERNAL_ERROR,
            INTERNAL_MESSAGE,
            reason="internal_error",
            latency_ms={"end_to_end": elapsed},
        )
    contract = to_result(result)
    # Early declines (input checks, scope gate) do not record end-to-end time.
    contract.latency_ms.setdefault(
        "end_to_end", round((perf_counter_ns() - started) / 1e6, 1)
    )
    return contract
