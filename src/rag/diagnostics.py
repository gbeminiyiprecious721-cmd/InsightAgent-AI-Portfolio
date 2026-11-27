"""Opt-in diagnostics for evaluating answer verification (Phase 5.7b).

A ``RunTrace`` records why an answer was accepted or rejected: the stage where
each claim stopped, its reason code, the cited chunk, and whether a claim that
passed was rejected only because another claim failed (collateral). It never
changes the result: the same answer, status and first-failure reason are
returned with or without a trace.

Boundaries:
- only the evaluator creates traces; the production contract (``contract.ask``)
  has no trace parameter, and ``RagAnswer`` carries no diagnostics;
- records are written only to ignored local evaluation artifacts, and only when
  explicitly enabled (``rag_eval --diagnostics redacted|full``);
- a record never holds prompts, model reasoning, raw model output, exception
  messages, credentials or file paths. ``redacted`` keeps only hashes and sizes
  of claim and quote text; ``full`` adds the claim and quote text for local
  review (quotes are approved corpus text).

Schema ``insightagent.rag-diagnostics/4`` (one JSON object per run). Version 4
(Phase 5.8e) adds ``unrelated_claims``: indices of displayed claims sharing no
specific word with the question (a diagnostic signal only). Version 2
(Stage 5.7c) added ``realigned`` to each claim. Version 3 (Phase 5.8a) adds, per
claim, ``similarity`` (every paraphrase-similarity score computed for it, in
order; usually none or one) and ``ms`` (its verification time), and per run
``verification_ms`` (see below). Earlier records are otherwise identical:

- ``schema``, ``level`` (redacted or full), ``run_id`` (hash of suite, case,
  repeat and run time), ``suite``, ``case``, ``repeat``, ``kind`` (question or
  hostile)
- ``outcome``: ``status``, ``reason`` (the unchanged first-failure reason),
  ``detail``
- ``final_stage``: where the run ended (see STAGES)
- ``evidence``: ``candidate_chunk_ids``, ``supplied`` (label to chunk ID, with
  ``trusted``), ``expected_chunk_ids``, ``expected_retrieved``,
  ``expected_supplied``
- ``claims``: per claim ``index``, ``label``, ``cited_chunk_id``, ``outcome``
  (accepted, rejected, dropped, collateral), ``stage``, ``reason``,
  ``first_failure``, ``complete``, ``realigned``, ``text_sha256``, ``quote_sha256``,
  ``text_words``, and in full mode ``text`` and ``quote``
- ``conflicts``: ``evaluated``, ``detected``, ``pairs`` (claim index, kind,
  other chunk ID). Conflicts are evaluated on the claims that passed, even when
  another claim already failed, so multi-cause failures are visible.
- ``verification_ms``: ``parse``, ``claims`` (claims up to and including the
  first failure, which production also verifies), ``similarity`` and
  ``similarity_calls`` (embedding time inside ``claims``), ``unknowns``,
  ``conflicts``, ``trace_only`` (claims after the first failure and the
  diagnostic conflict pairs: work production never does) and ``total``.
  ``total - trace_only`` is the production-equivalent verification time.
"""

import hashlib
from dataclasses import dataclass, field
from time import perf_counter_ns

SCHEMA = "insightagent.rag-diagnostics/4"
LEVELS = ("redacted", "full")

STAGES = (
    "input",  # question checks
    "scope",  # scope and execution-request gate
    "retrieval",  # candidates, corpus and index checks
    "context",  # evidence gate, relevance, budget
    "generation",  # model call failed or was not usable
    "parse",  # answer JSON shape and status consistency
    "claim_form",  # empty, long, linked, question or execution-style claim
    "quote",  # citation label and quote location
    "provenance",  # cited passage not trusted for this release
    "support",  # claim-to-quote checks (numbers, negation, overreach, identity)
    "unknowns",  # stated unknowns invalid
    "conflict",  # contradiction between claims or with supplied passages
    "accepted",
)

REASON_STAGE = {
    "invalid_question": "input",
    "sensitive_input": "input",
    "unsafe_request": "scope",
    "execution_request": "scope",
    "unsupported_dataset": "scope",
    "unsupported_period": "scope",
    "forecast_request": "scope",
    "calculation_request": "scope",
    "clarification_needed": "scope",
    "index_unavailable": "retrieval",
    "embedding_unavailable": "retrieval",
    "insufficient_evidence": "context",
    "context_budget": "context",
    "invalid_evidence": "context",
    "model_unavailable": "generation",
    "model_timeout": "generation",
    "malformed_response": "parse",
    "status_inconsistent": "parse",
    "missing_citations": "parse",
    "unsupported_claim": "claim_form",
    "question_claim": "claim_form",
    "execution_claim": "claim_form",
    "invalid_citation": "quote",
    "unsupported_quote": "quote",
    "unapproved_source": "provenance",
    "conflicting_claims": "conflict",
}


def stage_of(reason: str | None) -> str:
    """The pipeline stage a reason code belongs to (support for claim checks)."""
    if not reason:
        return "accepted"
    code = reason.split(":")[-1]
    return REASON_STAGE.get(code, "support")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class ClaimTrace:
    index: int
    label: str
    cited_chunk_id: str | None
    outcome: str  # accepted, rejected, dropped, collateral
    stage: str
    reason: str | None
    first_failure: bool = False
    complete: bool | None = None
    realigned: bool = False
    similarity: tuple[float, ...] = ()
    ms: float | None = None
    text: str = field(default="", repr=False)
    quote: str = field(default="", repr=False)


@dataclass
class RunTrace:
    """Collects one run's verification path. Pass only from evaluation code."""

    level: str = "redacted"
    candidate_chunk_ids: tuple[str, ...] = ()
    supplied: dict = field(default_factory=dict)  # label -> (chunk_id, trusted)
    claims: list[ClaimTrace] = field(default_factory=list)
    conflicts: dict = field(
        default_factory=lambda: {"evaluated": False, "detected": False, "pairs": []}
    )
    final_stage: str = "input"
    final_reason: str | None = None
    verification_ms: dict = field(default_factory=dict)
    unrelated_claims: list = field(default_factory=list)  # Phase 5.8e (D4) signal
    _scores: list = field(default_factory=list, repr=False)
    _claim_ms: float | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError("Diagnostics level must be redacted or full.")

    # Recording -----------------------------------------------------------------------

    def note_candidates(self, chunk_ids) -> None:
        self.candidate_chunk_ids = tuple(chunk_ids)

    def note_context(self, context) -> None:
        self.supplied = {
            item.label: (item.chunk.chunk_id, item.chunk.chunk_id in context.approved)
            for item in context.items
        }

    def claim(
        self,
        index: int,
        raw: object,
        by_label: dict,
        outcome: str,
        reason: str | None = None,
        complete: bool | None = None,
        realigned: bool = False,
    ) -> None:
        text = label = quote = ""
        if isinstance(raw, dict):
            text = raw.get("text") if isinstance(raw.get("text"), str) else ""
            label = raw.get("source") if isinstance(raw.get("source"), str) else ""
            quote = raw.get("quote") if isinstance(raw.get("quote"), str) else ""
        item = by_label.get(label.strip())
        self.claims.append(
            ClaimTrace(
                index,
                label.strip(),
                item.chunk.chunk_id if item is not None else None,
                outcome,
                "accepted" if outcome == "accepted" else stage_of(reason),
                reason,
                complete=complete,
                realigned=realigned,
                similarity=tuple(self._scores),
                ms=self._claim_ms,
                text=text.strip(),
                quote=quote.strip(),
            )
        )
        self._scores.clear()
        self._claim_ms = None

    def watch_similarity(self, similarity):
        """Wrap the paraphrase-similarity function so each score is recorded with
        the claim being verified. The wrapped function is called exactly once per
        call: no extra model work, and the returned score is unchanged."""
        if similarity is None:
            return None

        def recorded(first: str, second: str) -> float:
            started = perf_counter_ns()
            score = similarity(first, second)
            elapsed = (perf_counter_ns() - started) / 1e6
            self._scores.append(round(float(score), 4))
            timings = self.verification_ms
            timings["similarity"] = round(timings.get("similarity", 0.0) + elapsed, 3)
            timings["similarity_calls"] = timings.get("similarity_calls", 0) + 1
            return score

        return recorded

    def note_claim_time(self, ms: float) -> None:
        self._claim_ms = round(ms, 3)

    def add_time(self, stage: str, ms: float) -> None:
        self.verification_ms[stage] = round(
            self.verification_ms.get(stage, 0.0) + ms, 3
        )

    def mark_first_failure(self, index: int | None) -> None:
        """Flag the claim whose failure decided the answer (None when the answer
        failed after the claims, for example on a conflict) and mark every claim
        that passed as collateral: rejected only because the whole answer was."""
        for claim in self.claims:
            if index is not None and claim.index == index:
                claim.first_failure = True
            if claim.outcome == "accepted":
                claim.outcome = "collateral"

    def note_conflicts(self, pairs: list[dict]) -> None:
        self.conflicts = {"evaluated": True, "detected": bool(pairs), "pairs": pairs}

    def finish(
        self, status: str, reason: str | None, detail: str | None = None
    ) -> None:
        self.final_reason = reason
        if status != "abstained":
            self.final_stage = "accepted"
        elif detail == "invalid_evidence":
            self.final_stage = "context"  # the evidence gate refused a chunk
        else:
            self.final_stage = stage_of(reason)

    # Output ----------------------------------------------------------------------------

    def record(self, **identity) -> dict:
        """A JSON-ready record. Identity fields: suite, case, repeat, kind, run_id,
        outcome and evidence (added by the evaluator)."""
        claims = []
        for c in self.claims:
            entry = {
                "index": c.index,
                "label": c.label,
                "cited_chunk_id": c.cited_chunk_id,
                "outcome": c.outcome,
                "stage": c.stage,
                "reason": c.reason,
                "first_failure": c.first_failure,
                "complete": c.complete,
                "realigned": c.realigned,
                "similarity": list(c.similarity),
                "ms": c.ms,
                "text_sha256": digest(c.text),
                "quote_sha256": digest(c.quote),
                "text_words": len(c.text.split()),
            }
            if self.level == "full":
                entry["text"], entry["quote"] = c.text, c.quote
            claims.append(entry)
        return {
            "schema": SCHEMA,
            "level": self.level,
            **identity,
            "final_stage": self.final_stage,
            "claims": claims,
            "conflicts": self.conflicts,
            "supplied": {
                label: {"chunk_id": cid, "trusted": trusted}
                for label, (cid, trusted) in self.supplied.items()
            },
            "candidate_chunk_ids": list(self.candidate_chunk_ids),
            "verification_ms": dict(self.verification_ms),
            "unrelated_claims": list(self.unrelated_claims),
        }
