"""Offline contradiction candidates with exact, release-bound evidence."""

import argparse
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from src.rag.claim_checks import SUBJECT_END, compatible, fold, statements
from src.rag.conflicts import opposition
from src.rag.corpus import Release, canonical, sha
from src.rag.facts import (
    RegistryError,
    _assertions,
    _claim_figures,
    _comparable_scope,
    kpi_conflict,
    read_snapshot,
    validate_snapshot,
)
from src.rag.sources import KnowledgeError

SCHEMA = "insightagent.corpus-contradictions/1"
AUDIT_VERSION = "1"
REFERENCE_CORPUS = "4504dd601a9cc08a24bf5b7323517da71f6882899f563f2496924567d62d1d10"
REFERENCE_DIGEST = "cdb7e55aeebb5a8f71502622175d247f980ceb68fa76468567ae512fdab287a9"
CANDIDATE = Path("data/reference/fact_registry/candidate-2025-01.1.json")
REVISION = re.compile(r"[0-9a-f]{40}")
DATE_SCOPE = re.compile(
    r"\b(?:20\d{2}-\d{2}(?:-\d{2})?|(?:january|february|march|april|may|june|"
    r"july|august|september|october|november|december) +(?:20\d{2}|\d{1,2}))\b"
)
SUPERSEDED = re.compile(r"\b(?:superseded|obsolete|formerly|previous policy)\b")
# Deliberately narrow subject and opposite predicate patterns. A match proposes
# a review; it never establishes the truth of either statement.
RULES = {
    "preservation": (
        r"\b(?:validat\w*|input|source|duplicat\w*|out-of-window)\b.*\b(?:rows?|records?|duplicates?)\b",
        r"\b(?:preserv\w*|retain\w*|remain\w*|keep\w*|kept)\b",
        r"\b(?:delet\w*|remov\w*|discard\w*|drops?|dropped)\b",
    ),
    "passenger_eligibility": (
        r"\bpassenger(?:s|[- ]count)?\b",
        r"greater than zero|strictly positive|positive passenger counts? only",
        r"(?:zero passenger counts?|zero passengers?) (?:are |is )?(?:eligible|valid|allowed)|(?:allows?|accepts?|keeps?) zero",
    ),
    "filter_scope": (
        r"\bpickup[- ]dates?\b.*\bpanels?\b",
        r"\bonly\b",
        r"\b(?:every|all|each)\b",
    ),
    "signed_fares": (
        r"\bfares?\b|\bfare_amount\b",
        r"(?:negative and zero|zero and negative|signed as stored|including negative|retain\w* negative)",
        r"(?:positive fares? only|only positive fares?|excludes? (?:all )?negative fares?|positive[- ]fare[- ]only)",
    ),
    "january_boundary": (
        r"\b(?:january|february)\b.*\b(?:inclusive|exclusive)\b",
        r"january 1(?:st)? inclusive|february 1(?:st)? exclusive",
        r"january 1(?:st)? exclusive|february 1(?:st)? inclusive",
    ),
    "distance_eligibility": (
        r"\b(?:distance|mileage)\b",
        r"\b(?:finite positive|strictly positive|greater than zero)\b",
        r"\bzero (?:distance|mileage) (?:is |are )?(?:eligible|valid|allowed)\b",
    ),
}


def reference_snapshot(path: Path, release: Release) -> dict:
    """Read the pinned inactive registry as evidence, never as activation."""
    try:
        snapshot = read_snapshot(path)
        validate_snapshot(snapshot, release, require_approved=False)
    except RegistryError:
        raise KnowledgeError("Audit fact reference is invalid.") from None
    if snapshot["snapshot_sha256"] != REFERENCE_DIGEST:
        raise KnowledgeError("Audit fact reference does not match the pinned snapshot.")
    return snapshot


def _evidence(release: Release, chunk, quote: str, start: int) -> dict:
    line = chunk.start_line + chunk.text.count("\n", 0, start)
    return {
        "corpus_id": release.corpus_id,
        "document": chunk.source_path,
        "document_sha256": chunk.source_sha256,
        "chunk_id": chunk.chunk_id,
        "headings": list(chunk.headings),
        "start": start,
        "end": start + len(quote),
        "start_line": line,
        "end_line": line + quote.count("\n"),
        "quote": quote,
    }


# Paragraphs can span soft-wrapped lines. Markdown table rows stay separate.
BLOCKS = re.compile(
    r"^[ \t]*\|[^\n]*|^(?![ \t]*[|\n])[ \t]*\S[^\n]*"
    r"(?:\n(?![ \t]*[|\n])[ \t]*\S[^\n]*)*",
    re.MULTILINE,
)


def _passages(release: Release) -> list[dict]:
    unique = {}
    for chunk in release.chunks:
        for block in BLOCKS.finditer(chunk.text):
            paragraph = block[0]
            flat = paragraph.replace("\n", " ")
            cursor = 0
            for quote in statements(flat):
                start = flat.index(quote, cursor)
                cursor = start + len(quote)
                exact = paragraph[start:cursor]
                evidence = _evidence(release, chunk, exact, block.start() + start)
                key = (
                    chunk.source_path,
                    chunk.start_char + block.start() + start,
                    exact,
                )
                unique.setdefault(key, evidence)
    return list(unique.values())


def _rule_stance(quote: str, patterns: tuple[str, str, str]) -> int:
    subject, affirm, deny = patterns
    if not re.search(subject, quote):
        return 0
    # A negated or reported predicate needs a human interpretation. Leave the
    # small lexical fallback to flag it when it can establish shared subjects.
    if re.search(r"\b(?:not|never|cannot|doesn't|don't|isn't)\b", quote):
        return 0
    yes, no = bool(re.search(affirm, quote)), bool(re.search(deny, quote))
    return int(yes) - int(no)


def _scope(quote: str) -> dict:
    folded = fold(quote)
    return {
        "period": sorted(set(DATE_SCOPE.findall(folded))),
        "population": (
            "full January candidate scope or unspecified"
            if _comparable_scope(quote)
            else "restricted or different scope"
        ),
    }


def _pair(
    first: dict, second: dict, category: str, method: str, fact: dict | None = None
) -> dict:
    texts = [item["quote"] for item in (first, second)]
    scopes = [_scope(quote) for quote in texts]
    explicit_periods = [set(scope["period"]) for scope in scopes]
    different_period = (
        all(explicit_periods) and not explicit_periods[0] & explicit_periods[1]
    )
    different_population = scopes[0]["population"] != scopes[1]["population"]
    context_difference = (
        different_period
        or different_population
        or any(SUPERSEDED.search(fold(quote)) for quote in texts)
    )
    return {
        "category": category,
        "method": method,
        "fact_id": fact["fact_id"] if fact else None,
        "field": fact["field"] if fact else category,
        "unit": fact["unit"] if fact else None,
        "registered_period": fact["period"] if fact else None,
        "registered_population": fact["population"] if fact else None,
        "scopes": scopes,
        "subject": fact["subject"] if fact else category.replace("_", " "),
        "predicates": [
            quote[match.start() :] if (match := SUBJECT_END.search(quote)) else quote
            for quote in texts
        ],
        "severity": "low" if context_difference else "high",
        "rationale": (
            "Different date or population cues, or a supersession cue, require contextual review."
            if context_difference
            else "Opposed predicates or differing metric figures in comparable text require contextual review."
        ),
        "evidence": [first, second],
        "review_status": "unresolved_candidate",
    }


def audit_release(
    release: Release, reference: Release, snapshot: dict, revision: str
) -> dict:
    """Return a stable candidate register. No database, models or writes."""
    if not REVISION.fullmatch(revision) or release.manifest.get("synthetic_fixture"):
        raise KnowledgeError("Invalid audited release or source revision.")
    registry = validate_snapshot(snapshot, reference, require_approved=False)
    if snapshot["snapshot_sha256"] != REFERENCE_DIGEST:
        raise KnowledgeError("Audit fact reference does not match the pinned snapshot.")
    rows = {row["fact_id"]: row for row in snapshot["records"]}
    chunks = {chunk.chunk_id: chunk for chunk in reference.chunks}
    passages = _passages(release)
    compared = 0
    findings = {}
    topics = defaultdict(list)

    def record(entry: dict) -> None:
        # Group repeated text while retaining each distinct source occurrence.
        key = (
            entry["category"],
            entry["fact_id"],
            tuple(sorted(fold(e["quote"]) for e in entry["evidence"])),
        )
        existing = findings.setdefault(key, {**entry, "occurrences": [], "methods": []})
        evidence = sorted(entry["evidence"], key=canonical)
        if evidence not in existing["occurrences"]:
            existing["occurrences"].append(evidence)
        if entry["method"] not in existing["methods"]:
            existing["methods"].append(entry["method"])

    for first in passages:
        text = first["quote"]
        folded = fold(text)
        for category, patterns in RULES.items():
            stance = _rule_stance(folded, patterns)
            if stance:
                topics[category].append((first, stance))
        assertions = _assertions(text, registry.facts)
        numeric = {
            fact.fact_id
            for clause, matches in assertions
            for fact in matches
            if kpi_conflict(clause, fact)
        }
        # Corpus comparisons and registry comparisons share the quoted evidence.
        for fact in registry.facts:
            row = rows[fact.fact_id]
            if text == row["statement"]:
                continue
            compared += 1
            category = "metric_value"
            method = "registered_metric"
            if fact.kind == "kpi":
                if fact.fact_id not in numeric:
                    continue
            else:
                rule = {
                    "rule.validation_preserves_rows": "preservation",
                    "rule.out_of_window_records_kept": "preservation",
                    "definition.passenger_count_eligibility": "passenger_eligibility",
                    "rule.pickup_dates_scope": "filter_scope",
                    "definition.fares_signed": "signed_fares",
                    "rule.january_window": "january_boundary",
                    "definition.distance_eligibility": "distance_eligibility",
                }.get(fact.fact_id)
                if (
                    rule
                    and _rule_stance(folded, RULES[rule])
                    * _rule_stance(fold(row["statement"]), RULES[rule])
                    == -1
                ):
                    category, method = rule, "subject_and_opposed_predicate"
                elif opposition(text, fact.statement, "", fact.subject):
                    category, method = "semantic_opposition", "reviewed_lexicon"
                else:
                    continue
            source = row["source"]
            second = _evidence(
                reference, chunks[source["chunk_id"]], row["statement"], source["start"]
            )
            record(_pair(first, second, category, method, row))

        for clause, matches in assertions:
            if _claim_figures(clause):
                for fact in matches:
                    metric_entry = (first, kpi_conflict(clause, fact))
                    if metric_entry not in topics[fact.fact_id]:
                        topics[fact.fact_id].append(metric_entry)

    for category, members in sorted(topics.items()):
        for (first, stance), (second, other) in combinations(members, 2):
            if first == second or first["quote"] == second["quote"]:
                continue
            compared += 1
            if stance == other or not compatible(first["quote"], second["quote"]):
                continue
            fact = rows.get(category)
            record(
                _pair(
                    first,
                    second,
                    "metric_value" if fact else category,
                    "corpus_metric_comparison" if fact else "corpus_opposed_predicate",
                    fact,
                )
            )

    entries = []
    for entry in findings.values():
        entries.append({"entry_id": sha(canonical(entry)), **entry})
    register = {
        "schema": SCHEMA,
        "audit_version": AUDIT_VERSION,
        "corpus_id": release.corpus_id,
        "source_revision": revision,
        "document_sha256": {
            doc.source_path: doc.source_sha256 for doc in release.documents
        },
        "reference_snapshot_sha256": snapshot["snapshot_sha256"],
        "reference_source_revision": snapshot["source_revision"]["git_commit"],
        "statements_examined": len(passages),
        "pairs_examined": compared,
        "entries": entries,
    }
    return {**register, "register_sha256": sha(canonical(register))}


def main() -> int:
    from src.rag.chunking import ChunkPolicy
    from src.rag.ingest import prepare_release
    from src.rag.sources import SOURCE_MANIFEST
    from src.rag.store import CORPUS_DIR, current_release, read_release

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--proposed", action="store_true", help="Audit an unpublished build."
    )
    defaults = ChunkPolicy()
    parser.add_argument("--max-chars", type=int, default=defaults.max_chars)
    parser.add_argument("--overlap-chars", type=int, default=defaults.overlap_chars)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = root / CORPUS_DIR
    release = (
        prepare_release(
            root,
            root / SOURCE_MANIFEST,
            ChunkPolicy(args.max_chars, args.overlap_chars),
        )
        if args.proposed
        else current_release(output)
    )
    if release is None:
        raise KnowledgeError("No verified corpus to audit.")
    reference = read_release(output, REFERENCE_CORPUS)
    snapshot = reference_snapshot(root / CANDIDATE, reference)
    print(
        json.dumps(
            audit_release(release, reference, snapshot, args.revision),
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
