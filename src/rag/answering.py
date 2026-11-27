"""Grounded question answering over the approved corpus (Stage 5.4, backend only).

Pipeline: scope gate -> sensitive-input check -> hybrid retrieval verified against
the active corpus and index -> deterministic relevance pre-check -> whole-chunk
context assembly -> local qwen3:8b structured answer -> independent claim, quote,
number and citation verification -> rendered answer or a reasoned abstention.

The model has no tools, database access, network access or code execution, and
its output is never executed. Its reasoning is never returned. Errors carry a
reason code and a fixed message only.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter_ns

from src.llm.client import OllamaClient
from src.llm.errors import (
    LLMError,
    LLMRequestError,
    LLMTimeout,
    LLMUnavailable,
    ModelNotAvailable,
    OutputLimitReached,
)
from src.llm.messages import ChatMessage, GenerationSettings
from src.rag.answer_policy import question_scope, unrelated_claims
from src.rag.candidates import RetrievalConfig, fetch_candidates
from src.rag.claim_judge import judge, pairs_for
from src.rag.corpus import Release
from src.rag.diagnostics import RunTrace
from src.rag.embeddings import EmbeddingError, normalized
from src.rag.evidence import (
    CLAIM_POLICIES,
    EVIDENCE_CHARS,
    MAX_EVIDENCE_CHUNKS,
    MODES,
    Citation,
    Context,
    EvidenceError,
    assemble_context,
    verify_answer,
)
from src.rag.facts import FactRegistry, RegistryError, load_active
from src.rag.retrieval import ROOT, Encoder
from src.rag.sources import KnowledgeError, reject_sensitive_content
from src.rag.store import CORPUS_DIR
from src.rag.vector_index import INDEX_PATH, IndexErrorState

logger = logging.getLogger(__name__)
MAX_QUESTION_CHARS = 1_000
DROPPED_NOTE = (
    "Some statements could not be verified against the sources and were left out."
)
INCOMPLETE_NOTE = (
    "Some statements leave out a condition or limit stated in the cited source; "
    "read the quoted text."
)

MESSAGES = {
    "invalid_question": "Ask a short, plain-text question.",
    "sensitive_input": "The question appears to contain credentials or private paths.",
    "index_unavailable": "The approved document index is unavailable or out of date.",
    "embedding_unavailable": "The local embedding model is unavailable.",
    # Phase 5.8e (D3): say what was actually checked, never the whole corpus.
    "insufficient_evidence": (
        "No passage retrieved from the approved documents addresses this question."
    ),
    "supplied_evidence_insufficient": (
        "The evidence supplied does not answer this question."
    ),
    "context_budget": "The relevant evidence does not fit the answer budget.",
    "model_unavailable": "The local language model is unavailable.",
    "model_timeout": "The local language model did not answer in time.",
    "malformed_response": "The model's answer could not be verified.",
    "verification_failed": "The model's answer failed source verification.",
}


@dataclass(frozen=True)
class RagConfig:
    retrieval: RetrievalConfig = field(
        default_factory=lambda: RetrievalConfig("hybrid", 8)
    )
    generation: GenerationSettings = field(
        default_factory=lambda: GenerationSettings(
            temperature=0.0, seed=7, max_output_tokens=900, think=False
        )
    )
    # Whole passages only. The defaults fit the original 8,000-character prompt
    # budget; a wider variant was measured in the Stage 5.4 refinement.
    evidence_chars: int = EVIDENCE_CHARS
    max_evidence_chunks: int = MAX_EVIDENCE_CHUNKS
    # evidence_labels (default): the model lists the relevant labels, then answers.
    # evidence_first: it copies verbatim evidence first (slower, measured worse).
    # direct: it answers immediately. Measured in RAG_ANSWERING.md.
    answer_mode: str = "evidence_labels"
    # all_or_nothing (Stage 5.4) or drop_unverifiable (Stage 5.5, see evidence.py).
    claim_policy: str = "all_or_nothing"
    # Optional qwen3:8b semantic check of verified claims (veto only; claim_judge.py).
    claim_judge: bool = False
    # Stage 5.6: accept weakly worded paraphrases when the local embedding model
    # finds them similar to their quote (evidence.PARAPHRASE_SIMILARITY). Applies
    # only after every number, negation, overreach and field check has passed.
    paraphrase_similarity: bool = True
    # Trusted caller configuration. When supplied, independent approval is required.
    required_registry_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.answer_mode not in MODES:
            raise ValueError("Unknown answer mode.")
        if self.claim_policy not in CLAIM_POLICIES:
            raise ValueError("Unknown claim policy.")


@dataclass(frozen=True)
class Provenance:
    corpus_id: str | None = None
    index_id: str | None = None
    embedding_digest: str | None = None
    model: str | None = None
    strategy: str | None = None
    evidence_chunk_ids: tuple[str, ...] = ()
    candidate_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RagAnswer:
    status: str  # answered, partial or abstained
    reason: str | None  # why the answer abstained, or None
    message: str  # safe, fixed explanation for an abstention
    answer: str = field(repr=False)  # rendered from verified claims only
    citations: tuple[Citation, ...]
    unknowns: tuple[str, ...]
    provenance: Provenance
    usage: dict
    timings_ms: dict
    # A fixed code refining the reason (for example the index state). Never free text.
    detail: str | None = None

    @property
    def abstained(self) -> bool:
        return self.status == "abstained"


def _abstain(
    reason: str, message: str, provenance: Provenance, timings: dict, usage=None
) -> RagAnswer:
    logger.info("rag abstained reason=%s timings_ms=%s", reason, timings)
    return RagAnswer(
        "abstained", reason, message, "", (), (), provenance, usage or {}, timings
    )


def unique_claims(claims) -> tuple:
    """Drop repeated claim text (keeping the first) and renumber citations 1..n."""
    seen: set[str] = set()
    kept = []
    for claim in claims:
        key = " ".join(claim.text.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        kept.append(
            replace(claim, citation=replace(claim.citation, number=len(kept) + 1))
        )
    return tuple(kept)


def render(claims, unknowns: tuple[str, ...]) -> str:
    """Compose the displayed answer from verified claims; nothing else is shown."""
    parts = [f"{claim.text} [{claim.citation.number}]" for claim in claims]
    notes = (DROPPED_NOTE, INCOMPLETE_NOTE)
    gaps = [u for u in unknowns if u not in notes]
    if gaps:
        # Phase 5.8e (D3): only the supplied passages were read, not the corpus.
        parts.append("Not covered by the evidence supplied: " + "; ".join(gaps))
    parts.extend(note for note in notes if note in unknowns)
    return " ".join(parts)


def embedding_similarity(encoder: Encoder) -> Callable[[str, str], float]:
    """Cosine similarity of two texts from the local embedding model.

    An embedding failure returns 0.0, so the paraphrase is simply not accepted and
    the stricter word-coverage result stands.
    """

    def similarity(first: str, second: str) -> float:
        try:
            vectors = normalized(encoder.embed((first, second), "document").vectors)
        except EmbeddingError:
            return 0.0
        return float(vectors[0] @ vectors[1])

    return similarity


def _ms(start: int) -> float:
    return round((perf_counter_ns() - start) / 1e6, 1)


def generate(
    question: str,
    context: Context,
    llm: OllamaClient,
    generation: GenerationSettings,
    provenance: Provenance,
    timings: dict,
    answer_mode: str = "evidence_labels",
    claim_policy: str = "all_or_nothing",
    use_judge: bool = False,
    similarity: Callable[[str, str], float] | None = None,
    trace: RunTrace | None = None,
    *,
    registry: FactRegistry | None = None,
) -> RagAnswer:
    """Ask the model for a structured answer and verify it. Usable with any context.

    ``trace`` (evaluation only) records the verification path; it never changes the
    returned answer.
    """
    if trace is not None:
        trace.note_context(context)
    result = _generate(
        question,
        context,
        llm,
        generation,
        provenance,
        timings,
        answer_mode,
        claim_policy,
        use_judge,
        similarity,
        trace,
        registry,
    )
    if trace is not None:
        trace.finish(result.status, result.reason, result.detail)
    return result


def _generate(
    question,
    context,
    llm,
    generation,
    provenance,
    timings,
    answer_mode,
    claim_policy,
    use_judge,
    similarity,
    trace,
    registry,
) -> RagAnswer:
    started = perf_counter_ns()
    try:
        system, schema = MODES[answer_mode]
        messages = (ChatMessage("system", system), *context.messages[1:])
        response = llm.chat(messages, generation, response_format=schema)
    except LLMTimeout:
        timings["generation"] = _ms(started)
        return _abstain("model_timeout", MESSAGES["model_timeout"], provenance, timings)
    except (LLMUnavailable, ModelNotAvailable):
        timings["generation"] = _ms(started)
        return _abstain(
            "model_unavailable", MESSAGES["model_unavailable"], provenance, timings
        )
    except (OutputLimitReached, LLMRequestError, LLMError):
        timings["generation"] = _ms(started)
        return _abstain(
            "malformed_response", MESSAGES["malformed_response"], provenance, timings
        )
    timings["generation"] = _ms(started)
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.output_tokens,
        "load_s": response.usage.load_s,
        "generation_s": response.usage.generation_s,
        "estimated_prompt_tokens": context.estimated_prompt_tokens,
        "evidence_chars": context.evidence_chars,
    }
    provenance = Provenance(**{**provenance.__dict__, "model": response.model})
    started = perf_counter_ns()
    try:
        verified = verify_answer(
            response.text, context, claim_policy, similarity, trace, registry=registry
        )
    except EvidenceError as error:
        timings["verification"] = _ms(started)
        reason = (
            "malformed_response"
            if error.reason == "malformed_response"
            else "verification_failed"
        )
        result = _abstain(reason, MESSAGES[reason], provenance, timings, usage)
        # Keep the specific verification code for evaluation, never the model text.
        return RagAnswer(**{**result.__dict__, "reason": f"{reason}:{error.reason}"})
    timings["verification"] = _ms(started)
    if verified.status == "insufficient":
        # The model judged the supplied passages insufficient. Only they were read.
        result = _abstain(
            "insufficient_evidence",
            MESSAGES["supplied_evidence_insufficient"],
            provenance,
            timings,
            usage,
        )
        return replace(result, detail="supplied_evidence_insufficient")
    claims = unique_claims(verified.claims)
    if trace is not None:
        # Phase 5.8e (D4): recorded for review only; the answer is unchanged.
        trace.unrelated_claims = unrelated_claims(question, claims)
    judge_note = None
    if use_judge and claims:
        # Veto only: the judge can reject verified claims, never accept rejected ones.
        verdict = judge(pairs_for(claims, context), llm)
        timings["judge"] = verdict.wall_ms
        if verdict.vetoed:
            result = _abstain(
                "verification_failed",
                MESSAGES["verification_failed"],
                provenance,
                timings,
                usage,
            )
            return RagAnswer(
                **{**result.__dict__, "reason": "verification_failed:judge_veto"}
            )
        judge_note = f"judge_failed:{verdict.failure}" if verdict.failure else None
    status, unknowns = verified.status, verified.unknowns
    if verified.incomplete:
        # A claim kept its quote's meaning but dropped a limiter or condition, so
        # the answer is at most partial and points to the quoted source text.
        status = "partial"
        unknowns = (*unknowns, INCOMPLETE_NOTE)
    if verified.dropped:
        # Some statements were left out, so the answer is at most partial and says so.
        status = "partial"
        unknowns = (*unknowns, DROPPED_NOTE)
    logger.info(
        "rag %s claims=%d unknowns=%d dropped=%d timings_ms=%s",
        status,
        len(claims),
        len(unknowns),
        len(verified.dropped),
        timings,
    )
    return RagAnswer(
        status,
        None,
        "",
        render(claims, unknowns),
        tuple(claim.citation for claim in claims),
        unknowns,
        provenance,
        usage,
        timings,
        # Fixed codes only: claims left out, or a judge that could not run.
        ";".join(
            part
            for part in (
                "dropped:" + ",".join(verified.dropped) if verified.dropped else "",
                judge_note or "",
            )
            if part
        )
        or None,
    )


def answer_question(
    question: str,
    *,
    encoder: Encoder,
    llm: OllamaClient,
    config: RagConfig | None = None,
    corpus_dir: Path = ROOT / CORPUS_DIR,
    index_path: Path = ROOT / INDEX_PATH,
    trace: RunTrace | None = None,
) -> RagAnswer:
    """Answer from the approved corpus. ``trace`` is for evaluation only: the
    production contract (contract.ask) never passes one, and it never changes the
    result."""
    result = _answer(question, encoder, llm, config, corpus_dir, index_path, trace)
    if trace is not None:
        trace.finish(result.status, result.reason, result.detail)
    return result


def _answer(question, encoder, llm, config, corpus_dir, index_path, trace) -> RagAnswer:
    config = config or RagConfig()
    timings: dict[str, float] = {}
    started = perf_counter_ns()
    provenance = Provenance(strategy=config.retrieval.strategy)
    if (
        type(question) is not str
        or not question.strip()
        or len(question) > MAX_QUESTION_CHARS
        or not question.isprintable()
    ):
        return _abstain(
            "invalid_question", MESSAGES["invalid_question"], provenance, timings
        )
    scope = question_scope(question)
    if not scope.in_scope:
        timings["scope"] = _ms(started)
        return _abstain(scope.status, scope.explanation, provenance, timings)
    try:
        reject_sensitive_content(question)
    except KnowledgeError:
        return _abstain(
            "sensitive_input", MESSAGES["sensitive_input"], provenance, timings
        )

    step = perf_counter_ns()
    try:
        candidates = fetch_candidates(
            question, corpus_dir, index_path, encoder, config.retrieval
        )
    except IndexErrorState as error:
        timings["retrieval"] = _ms(step)
        result = _abstain(
            "index_unavailable", MESSAGES["index_unavailable"], provenance, timings
        )
        # error.status is a fixed code such as stale_index; its message may hold paths.
        return replace(result, detail=error.status)
    except EmbeddingError:
        timings["retrieval"] = _ms(step)
        return _abstain(
            "embedding_unavailable",
            MESSAGES["embedding_unavailable"],
            provenance,
            timings,
        )
    timings["retrieval"] = _ms(step)
    if trace is not None:
        trace.note_candidates(chunk.chunk_id for chunk in candidates.chunks)
    timings["query_embedding"] = round(candidates.query_embedding_ns / 1e6, 1)
    corpus: Release = candidates.corpus
    provenance = Provenance(
        corpus.corpus_id,
        candidates.index_id,
        candidates.embedding_digest,
        None,
        config.retrieval.strategy,
        (),
        tuple(chunk.chunk_id for chunk in candidates.chunks),
    )

    step = perf_counter_ns()
    try:
        context = assemble_context(
            question,
            candidates.chunks,
            corpus,
            evidence_chars=config.evidence_chars,
            max_chunks=config.max_evidence_chunks,
        )
    except EvidenceError as error:
        timings["context"] = _ms(step)
        if error.reason == "invalid_evidence":
            # Stage 5.7a: evidence failed the gate (forged, modified, stale or
            # unknown). Fail closed as an integrity problem, not "no evidence".
            result = _abstain(
                "index_unavailable", MESSAGES["index_unavailable"], provenance, timings
            )
            return replace(result, detail="invalid_evidence")
        reason = error.reason if error.reason in MESSAGES else "insufficient_evidence"
        result = _abstain(reason, MESSAGES[reason], provenance, timings)
        if reason == "insufficient_evidence":
            # No retrieved passage passed the relevance pre-check.
            return replace(result, detail="no_relevant_passage")
        return result
    timings["context"] = _ms(step)
    provenance = Provenance(
        **{
            **provenance.__dict__,
            "evidence_chunk_ids": tuple(item.chunk.chunk_id for item in context.items),
        }
    )
    registry = None
    if config.required_registry_dir is not None:
        try:
            registry = load_active(
                config.required_registry_dir, corpus, source_root=ROOT
            )
            if registry is None:
                raise RegistryError()
        except RegistryError:
            result = _abstain(
                "index_unavailable", MESSAGES["index_unavailable"], provenance, timings
            )
            return replace(result, detail="registry_unavailable")
    result = generate(
        question,
        context,
        llm,
        config.generation,
        provenance,
        timings,
        config.answer_mode,
        config.claim_policy,
        config.claim_judge,
        embedding_similarity(encoder) if config.paraphrase_similarity else None,
        trace,
        registry=registry,
    )
    timings["end_to_end"] = _ms(started)
    return result
