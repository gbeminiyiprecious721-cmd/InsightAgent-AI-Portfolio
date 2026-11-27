"""Authoritative fact registry (Stage 5.7d, D2 and D3).

A reviewed, versioned snapshot of approved analytical results and rules. It is
never computed during answering: values come from the verified approved
documents and were cross-checked, when the snapshot was built, against the
existing named SQL through the restricted reader (``src/rag/fact_build.py``).

Schema ``insightagent.fact-registry/1``. A snapshot holds ``schema``,
``version``, ``created_at_utc``, ``corpus_id``, ``source_revision``,
``review``, ``records`` and ``snapshot_sha256``, which is the SHA-256 of the
canonical JSON of every other field. Each record holds:

- ``fact_id``: a stable identifier;
- ``kind``: ``kpi``, ``definition`` or ``rule``;
- ``subject``, ``field``, ``metric`` and ``aliases``: its identity. Aliases are
  reviewed phrases; a claim is compared only when it names one;
- ``value``, ``unit`` and ``related_values``: for KPIs, as decimal strings;
- ``period``: ``source_month``, ``start``, ``end``;
- ``population``: the eligibility definition;
- ``statement`` and ``source``: the verbatim approved text, with its
  ``document``, ``document_sha256``, ``chunk_id``, ``start`` and ``end``
  within the chunk;
- ``database``: for KPIs, the query name, query-file hash, column and observed
  value at build time;
- ``review_status``: ``candidate`` or ``approved``;
- ``effective_scope``;
- ``record_sha256``: the hash of the record's other fields.

**Activation.** A separately managed activation record
(``ACTIVE.json`` beside the candidate) must pin the complete snapshot hash
and its reviewed source identities. Candidate flags grant no authority. Without an activation
record, verification is text-only, as before Stage 5.7d. An activation that
cannot be honoured (missing or corrupt file, hash mismatch, unapproved record,
or a snapshot stale against the active release) raises ``RegistryError``, and
answering fails closed. The error carries a fixed code and never its cause.
"""

import json
import os
import re
import stat
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.rag.claim_checks import (
    DATE_DAYS,
    NUMBER,
    SCALES,
    UNITS,
    _rounds_to,
    contradicts,
    fold,
    months_in,
)
from src.rag.conflicts import opposition
from src.rag.corpus import Release, canonical, sha
from src.rag.sources import SOURCE_MANIFEST, KnowledgeError, load_allowlist, read_source

SCHEMA = "insightagent.fact-registry/1"
ACTIVATION_SCHEMA = "insightagent.fact-registry-activation/2"
ACTIVATION_FILE = "ACTIVE.json"
KINDS = ("kpi", "definition", "rule")
STATUSES = ("candidate", "approved")
UNIT_KINDS = {"usd": "$", "mile": "mile", "minute": "minute", "count": None}
RECORD_FIELDS = frozenset(
    {
        "fact_id",
        "kind",
        "subject",
        "field",
        "metric",
        "aliases",
        "value",
        "unit",
        "related_values",
        "period",
        "population",
        "statement",
        "source",
        "database",
        "review_status",
        "effective_scope",
        "record_sha256",
    }
)
MAX_SNAPSHOT_BYTES = 1_000_000
# Sealed from a separate read-only fact_build run against the approved release
# and the restricted reporting reader. Candidate bytes cannot set this value.
FACTUAL_BASELINE_SHA256 = (
    "0484d4c87164fe6042848535510935bdd9d623c5c628447b080008f1b42f64e1"
)
# A claim about part of January, or part of the population, is never compared
# with a whole-January, all-records fact.
SUB_SCOPE = re.compile(
    r"\b(weeks?|weekly|days?|daily|dates?|hours?|hourly|weekdays?|zones?|borough\w*|"
    r"pairs?|groups?|payment|vendors?|selected|selection|filter\w*|pickup ids?|"
    r"location ids?|cash|credit cards?|card-only|quarter\w*|yearly|annual\w*)\b"
)


class RegistryError(RuntimeError):
    """A fixed, content-free code: the registry could not be used safely."""

    code = "registry_unavailable"

    def __init__(self) -> None:
        super().__init__(self.code)


def record_hash(record: dict) -> str:
    return sha(canonical({k: v for k, v in record.items() if k != "record_sha256"}))


def snapshot_hash(snapshot: dict) -> str:
    return sha(canonical({k: v for k, v in snapshot.items() if k != "snapshot_sha256"}))


@dataclass(frozen=True)
class Fact:
    fact_id: str
    kind: str
    subject: str
    aliases: tuple[str, ...]
    value: Decimal | None
    unit: str | None
    related: tuple[Decimal, ...]
    statement: str
    chunk_id: str
    review_status: str


@dataclass(frozen=True)
class FactRegistry:
    version: str
    snapshot_sha256: str
    corpus_id: str
    facts: tuple[Fact, ...]
    # True only for an unapproved candidate opened by evaluation code
    # (src/evaluation/candidate_registry.py); the runtime never builds one.
    evaluation_only: bool = False


# --- Validation ---------------------------------------------------------------------


def _decimal(text: object) -> Decimal:
    if not isinstance(text, str):
        raise RegistryError()
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise RegistryError() from None
    if not value.is_finite():
        raise RegistryError()
    return value


def factual_digest(snapshot: dict) -> str:
    """Seal identities, source spans, substantive text and reconciled observations."""
    records = []
    for record in snapshot["records"]:
        item = {
            k: v
            for k, v in record.items()
            if k not in {"review_status", "record_sha256"}
        }
        if item["kind"] == "kpi":
            database = dict(item["database"])
            observed = _decimal(database["observed"])
            value = _decimal(item["value"])
            places = database["compared_at_places"]
            if (
                type(places) is not int
                or not 0 <= places <= 8
                or not _rounds_to(observed, value, places)
            ):
                raise RegistryError()
            # Parallel aggregates vary in the final bits. Seal the observation
            # at the independently verified source's declared precision.
            database["observed"] = str(value)
            item["database"] = database
        records.append(item)
    payload = {
        key: snapshot[key]
        for key in ("schema", "version", "corpus_id", "source_revision")
    }
    return sha(canonical({**payload, "records": records}))


def _validate_record(record: object, release: Release) -> Fact:
    if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
        raise RegistryError()
    if record_hash(record) != record.get("record_sha256"):
        raise RegistryError()
    if record["kind"] not in KINDS or record["review_status"] not in STATUSES:
        raise RegistryError()
    aliases = record["aliases"]
    if (
        not isinstance(aliases, list)
        or not aliases
        or not all(isinstance(a, str) and a.strip() for a in aliases)
    ):
        raise RegistryError()
    source = record["source"]
    if not isinstance(source, dict):
        raise RegistryError()
    chunks = {c.chunk_id: c for c in release.chunks}
    documents = {d.source_path: d for d in release.documents}
    chunk = chunks.get(source.get("chunk_id"))
    document = documents.get(source.get("document"))
    if (
        chunk is None
        or document is None
        or chunk.source_path != document.source_path
        or document.source_sha256 != source.get("document_sha256")
    ):
        raise RegistryError()  # stale: not part of the active release
    start, end = source.get("start"), source.get("end")
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(chunk.text)
        or chunk.text[start:end] != record["statement"]
    ):
        raise RegistryError()  # the statement is not verbatim release text
    value, unit, related = None, None, ()
    if record["kind"] == "kpi":
        value = _decimal(record["value"])
        unit = record["unit"]
        if unit not in UNIT_KINDS:
            raise RegistryError()
        related = tuple(_decimal(r.get("value")) for r in record["related_values"])
        database = record["database"]
        if not isinstance(database, dict) or database.get("agrees") is not True:
            raise RegistryError()
    return Fact(
        record["fact_id"],
        record["kind"],
        record["subject"],
        tuple(a.strip() for a in aliases),
        value,
        unit,
        related,
        record["statement"],
        chunk.chunk_id,
        record["review_status"],
    )


def validate_snapshot(
    snapshot: object,
    release: Release,
    *,
    require_approved: bool,
    approval: object = None,
) -> FactRegistry:
    """Check factual integrity independently of optional external approval."""
    try:
        return _validate_snapshot(snapshot, release, require_approved, approval)
    except (
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        AttributeError,
        RecursionError,
    ):
        raise RegistryError() from None


def _validate_snapshot(
    snapshot: object, release: Release, require_approved: bool, approval: object
) -> FactRegistry:
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("schema") != SCHEMA
        or snapshot_hash(snapshot) != snapshot.get("snapshot_sha256")
        or snapshot.get("corpus_id") != release.corpus_id
        or not isinstance(snapshot.get("records"), list)
    ):
        raise RegistryError()
    facts = tuple(_validate_record(r, release) for r in snapshot["records"])
    if len({f.fact_id for f in facts}) != len(facts):
        raise RegistryError()
    if snapshot.get("review") != {
        "status": "candidate",
        "reviewed_by": None,
        "reviewed_at": None,
    } or any(f.review_status != "candidate" for f in facts):
        raise RegistryError()
    if factual_digest(snapshot) != FACTUAL_BASELINE_SHA256:
        raise RegistryError()
    if require_approved:
        binding = {
            "snapshot_sha256": snapshot["snapshot_sha256"],
            "corpus_id": release.corpus_id,
            "source_revision": snapshot["source_revision"],
            "source_sha256": {
                doc.source_path: doc.source_sha256 for doc in release.documents
            },
        }
        if (
            not isinstance(approval, dict)
            or approval.get("schema") != ACTIVATION_SCHEMA
            or any(
                canonical(approval.get(key)) != canonical(value)
                for key, value in binding.items()
            )
            or any(
                not isinstance(approval.get(key), str) or not approval[key].strip()
                for key in ("approved_by", "approved_at")
            )
        ):
            raise RegistryError()
    return FactRegistry(
        snapshot["version"],
        snapshot["snapshot_sha256"],
        release.corpus_id,
        facts,
        evaluation_only=not require_approved,
    )


def read_snapshot(path: Path) -> object:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise RegistryError()
            data = handle.read(MAX_SNAPSHOT_BYTES + 1)
        if len(data) > MAX_SNAPSHOT_BYTES:
            raise RegistryError()
        return json.loads(data.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        raise RegistryError() from None


def load_active(
    directory: Path, release: Release, *, source_root: Path | None = None
) -> FactRegistry | None:
    """The activated registry, None when none is activated, or RegistryError."""
    activation_path = directory / ACTIVATION_FILE
    if not activation_path.exists() and not activation_path.is_symlink():
        return None
    activation = read_snapshot(activation_path)
    if (
        not isinstance(activation, dict)
        or activation.get("schema") != ACTIVATION_SCHEMA
        or not isinstance(activation.get("snapshot"), str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json", activation["snapshot"])
        or not activation.get("approved_by")
        or not activation.get("approved_at")
    ):
        raise RegistryError()
    snapshot = read_snapshot(directory / activation["snapshot"])
    if not isinstance(snapshot, dict) or snapshot.get(
        "snapshot_sha256"
    ) != activation.get("snapshot_sha256"):
        raise RegistryError()
    registry = validate_snapshot(
        snapshot, release, require_approved=True, approval=activation
    )
    if source_root is not None:
        try:
            approved = load_allowlist(source_root / SOURCE_MANIFEST)
            if {
                item.path: (
                    sha(read_source(source_root, item)),
                    item.reason,
                    item.sections,
                )
                for item in approved
            } != {
                doc.source_path: (
                    doc.source_sha256,
                    doc.approval_reason,
                    doc.approved_headings,
                )
                for doc in release.documents
            }:
                raise RegistryError()
        except KnowledgeError:
            raise RegistryError() from None
    return registry


# --- Verification (D3) --------------------------------------------------------------


def _names(claim: str, fact: Fact) -> bool:
    folded = fold(claim)
    return any(
        re.search(r"(?<![\w-])" + re.escape(fold(a)) + r"(?![\w-])", folded)
        for a in fact.aliases
    )


REPORT_YEAR = re.compile(
    r"\b(?:in|during|for|january)\s+((?:19|20)\d{2})\b(?!-\d|\.\d)",
    re.IGNORECASE,
)
REPORT_MONTH = re.compile(r"\b((?:19|20)\d{2}-\d{2})(-\d{2})?\b")


def _comparable_scope(claim: str) -> bool:
    """Detect explicit dates or populations outside the registry's full batch."""
    population = re.sub(
        r"\b(?:across|for|in) (?:all )?(?:payment groups|pickup zones)\b"
        r"|\ball (?:payment groups|pickup zones)\b",
        "",
        fold(claim),
    )
    return not (
        months_in(claim) - {"january"}
        or DATE_DAYS.search(claim)
        or any(m != "2025-01" or day for m, day in REPORT_MONTH.findall(claim))
        or set(REPORT_YEAR.findall(claim)) - {"2025"}
        or SUB_SCOPE.search(population)
    )


CLAUSE_SEPARATOR = re.compile(
    r";|(?<!\d),|,(?!\d)|\b(?:and|but|while|whereas)\b",
    re.IGNORECASE,
)


def _claim_figures(claim: str) -> list[tuple[Decimal, int, str | None]]:
    """Extract typed figures; date components are not metric values."""
    date_spans = [
        match.span()
        for pattern in (DATE_DAYS, REPORT_MONTH, REPORT_YEAR)
        for match in pattern.finditer(claim)
    ]
    figures = []
    for match in NUMBER.finditer(claim):
        start = match.start()
        if any(a <= start < b for a, b in date_spans):
            continue
        raw = match.group("value").rstrip(",").replace(",", "")
        value = Decimal(raw)
        if (
            start
            and claim[start - 1] in "-−"
            and (start == 1 or not claim[start - 2].isalnum())
        ):
            value = -value
        places = len(raw.partition(".")[2])
        scale = (match.group("scale") or "").lower()
        if scale in SCALES:
            value, places = value.scaleb(SCALES[scale]), places - SCALES[scale]
        token = (match.group("unit") or "").lower()
        unit = "$" if match.group("dollar") else UNITS.get(token)
        if token in {"usd", "dollar", "dollars"}:
            unit = "$"
        figures.append((value, places, unit))
    return figures


def kpi_conflict(claim: str, fact: Fact) -> bool:
    """Compare every figure bound to the named metric, never a global number bag."""
    if fact.kind != "kpi" or fact.value is None or not _names(claim, fact):
        return False
    # Within a metric clause, a separately labelled sample size is not a KPI.
    metric = re.split(
        r"\b(?:across|from|based on|over|out of)\s+(?=\d)",
        claim,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    # The approved KPI table has a separate eligible-row-count column.
    cells = [cell.strip() for cell in metric.strip().strip("|").split("|")]
    if len(cells) == 3 and _names(cells[0], fact):
        related = _claim_figures(cells[2])
        if (
            len(related) == 1
            and related[0][2] is None
            and related[0][0] in fact.related
        ):
            metric = " ".join(cells[:2])
    unit = UNIT_KINDS[fact.unit]
    return any(
        written != unit or not _rounds_to(fact.value, value, places)
        for value, places, written in _claim_figures(metric)
    )


def _assertions(
    text: str, facts: tuple[Fact, ...]
) -> list[tuple[str, tuple[Fact, ...]]]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1:
        return [
            assertion
            for sentence in sentences
            for assertion in _assertions(sentence, facts)
        ]
    clauses = [clause.strip() for clause in CLAUSE_SEPARATOR.split(text)]
    # Explicit ordered lists name their metrics before the verb.
    paired = re.fullmatch(
        r"(.+?)\s+(?:were|are|was|is)\s+(.+?),?\s+respectively[.!]?",
        text.strip(),
        re.IGNORECASE,
    )
    if paired:
        labels, values = [CLAUSE_SEPARATOR.split(group) for group in paired.groups()]
        values = [value.strip() for value in values if value.strip()]
        if len(labels) == len(values) >= 2 and all(
            sum(fact.kind == "kpi" and _names(label, fact) for fact in facts) <= 1
            for label in labels
        ):
            clauses = [
                f"{label.strip()} was {value}"
                for label, value in zip(labels, values, strict=True)
            ]
    assertions = []
    # A leading date/filter phrase qualifies the coordinated assertions.
    leading = clauses[0] if clauses else ""
    leading_scope = (
        leading
        if not any(fact.kind == "kpi" and _names(leading, fact) for fact in facts)
        else ""
    )
    previous = ()
    for clause in clauses:
        if not clause or not _comparable_scope(f"{leading_scope} {clause}"):
            previous = ()
            continue
        matches = tuple(
            fact for fact in facts if fact.kind == "kpi" and _names(clause, fact)
        )
        # A comparison without separate metric clauses is ambiguous. The
        # ordinary evidence verifier remains responsible for those claims.
        if len(matches) == 1:
            assertions.append((clause, matches))
        elif not matches and previous and re.match(r"^[+−$0-9-]", clause):
            # A bare coordinated figure continues the preceding assertion.
            assertions.append((previous[0] + " " + clause, previous[1]))
        previous = (clause, matches) if len(matches) == 1 else ()
    return assertions


def statement_conflict(claim: str, fact: Fact) -> bool:
    """True when the claim contradicts a registered rule or definition."""
    if fact.kind == "kpi" or not _names(claim, fact):
        return False
    return opposition(
        claim, fact.statement, "", fact.subject
    ) is not None or contradicts(claim, fact.subject + ": " + fact.statement)


def registry_conflicts(texts: list[str], registry: FactRegistry) -> list[dict]:
    """(claim index, fact ID) for every claim that contradicts a registered fact.
    A conflict is never resolved in the registry's favour: the answer is
    rejected, and both sources stay visible for review."""
    found = []
    for index, text in enumerate(texts):
        conflicts = {
            fact.fact_id
            for clause, matched in _assertions(text, registry.facts)
            for fact in matched
            if kpi_conflict(clause, fact)
        }
        conflicts.update(
            fact.fact_id for fact in registry.facts if statement_conflict(text, fact)
        )
        found.extend(
            {"claim_index": index, "fact_id": fact_id} for fact_id in sorted(conflicts)
        )
    return found
