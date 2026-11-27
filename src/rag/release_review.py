"""Fail-closed release review against locally recomputed audit evidence."""

from dataclasses import dataclass
from pathlib import Path

from src.rag.corpus import DIGEST, Release, canonical, sha
from src.rag.corpus_audit import audit_release
from src.rag.facts import RegistryError, read_snapshot
from src.rag.sources import KnowledgeError

APPROVAL_SCHEMA = "insightagent.corpus-review/1"
DECISIONS = {
    "confirmed_material",
    "confirmed_non_material",
    "false_positive",
    "unresolved_candidate",
}


@dataclass(frozen=True)
class ReleaseReview:
    """Trusted publisher inputs. The operator controls the approval path."""

    register: Path
    approval: Path
    reference: Release
    snapshot: dict
    revision: str
    approval_sha256: str


def require_release_review(release: Release, review: ReleaseReview | None) -> None:
    """Require exact recomputation and a separate operator decision before publication."""
    error = "Corpus release requires a valid independent contradiction review."
    if review is None:
        raise KnowledgeError(error)
    try:
        expected = audit_release(
            release, review.reference, review.snapshot, review.revision
        )
        register = read_snapshot(review.register)
        approval = read_snapshot(review.approval)
        if (
            canonical(register) != canonical(expected)
            or not isinstance(approval, dict)
            or not DIGEST.fullmatch(review.approval_sha256)
            or sha(canonical(approval)) != review.approval_sha256
        ):
            raise KnowledgeError(error)
        _check_decisions(expected, approval)
    except (RegistryError, TypeError, ArithmeticError, ValueError, RecursionError):
        raise KnowledgeError(error) from None


def _check_decisions(register: dict, approval: dict) -> None:
    binding = {
        key: register[key]
        for key in (
            "register_sha256",
            "corpus_id",
            "source_revision",
            "document_sha256",
        )
    }
    if (
        approval.get("schema") != APPROVAL_SCHEMA
        or any(approval.get(key) != value for key, value in binding.items())
        or not isinstance(approval.get("reviewer"), str)
        or not approval["reviewer"].strip()
        or not isinstance(approval.get("decisions"), dict)
    ):
        raise ValueError()
    decisions = approval["decisions"]
    if set(decisions) != {entry["entry_id"] for entry in register["entries"]}:
        raise ValueError()
    for entry in register["entries"]:
        decision = decisions[entry["entry_id"]]
        if (
            not isinstance(decision, dict)
            or decision.get("status") not in DECISIONS
            or not isinstance(decision.get("rationale"), str)
            or not decision["rationale"].strip()
            or decision["status"] in {"confirmed_material", "unresolved_candidate"}
        ):
            raise ValueError()
