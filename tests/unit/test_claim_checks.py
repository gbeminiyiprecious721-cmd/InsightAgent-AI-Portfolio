"""Behaviour tests for the deterministic claim checks in ``src/rag/claim_checks.py``.

Each test passes a short claim and the source text it cites, then asserts the
problem code (or ``None`` when the claim is supported). Every example uses
synthetic text, so no corpus, database or model is needed.

The checks are transparent rules, not semantic understanding. The tests pin down
what the rules do on clear cases, and one test documents a known gap.
"""

import pytest

from src.rag.claim_checks import (
    contradicts,
    field_problem,
    figure_conflict,
    is_complete,
    number_problem,
    overreach_problem,
    polarity_problem,
)

MEAN_LINE = "The mean trip distance is 1.30885 miles across valid trips."
MONEY_LINE = "Fares and tips totalled $59,362,716.98 in the month."
LIMIT_LINE = "Trips under 30 minutes are included."


# --- Numbers and units --------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "source"),
    [
        ("The mean distance is 1.30885 miles.", MEAN_LINE),  # exact figure
        ("The mean distance is about 1.31 miles.", MEAN_LINE),  # correct rounding
        ("Fares and tips were about $59.4 million.", MONEY_LINE),  # correct scaling
        ("Trips under 30 minutes are included.", LIMIT_LINE),  # unit kept
    ],
)
def test_number_supported(claim, source):
    assert number_problem(claim, source) is None


@pytest.mark.parametrize(
    ("claim", "source", "expected"),
    [
        ("The mean distance is about 1.4 miles.", MEAN_LINE, "unsupported_number"),
        ("The mean distance is 2.5 miles.", MEAN_LINE, "unsupported_number"),
        ("Fares and tips were about $59.6 million.", MONEY_LINE, "unsupported_number"),
        ("Trips under 30 hours are included.", LIMIT_LINE, "unit_mismatch"),
    ],
)
def test_number_unsupported_or_wrong_unit(claim, source, expected):
    assert number_problem(claim, source) == expected


def test_year_in_claim_is_allowed_without_source_support():
    assert number_problem("In 2025 trips were included.", "Trips are included.") is None


# --- Negation scope -----------------------------------------------------------------

TOTALS_LINE = "Totals, not averages per day, are reported."


def test_polarity_negation_carried_with_different_wording_is_accepted():
    claim = "Totals rather than daily averages are reported."
    assert polarity_problem(claim, TOTALS_LINE) is None


@pytest.mark.parametrize(
    "claim",
    [
        "Totals and averages per day are reported.",  # negation dropped
        "Averages rather than totals are reported.",  # negation inverted
    ],
)
def test_polarity_dropped_or_inverted_negation_is_rejected(claim):
    assert polarity_problem(claim, TOTALS_LINE) == "polarity_mismatch"


def test_polarity_added_negation_is_rejected():
    source = "Record order is preserved."
    assert polarity_problem("Record order is not preserved.", source) == (
        "polarity_mismatch"
    )
    assert polarity_problem("Record order is preserved.", source) is None


# --- Overreach ----------------------------------------------------------------------

RULE_LINE = "Distance metrics require finite, strictly positive recorded mileage."


def test_overreach_faithful_claim_passes():
    claim = "Distance metrics require strictly positive mileage."
    assert overreach_problem(claim, RULE_LINE) is None


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        (
            "Every distance metric requires strictly positive mileage.",
            "unsupported_generalisation",
        ),
        ("Distance is excluded because it is noisy.", "unsupported_causal"),
        ("Distance values are larger than fare values.", "unsupported_comparison"),
        (
            "In March distance metrics require positive mileage.",
            "time_scope_mismatch",
        ),
    ],
)
def test_overreach_unsupported_additions_are_rejected(claim, expected):
    assert overreach_problem(claim, RULE_LINE) == expected


def test_overreach_restriction_is_rejected_when_source_states_no_limit():
    source = "Distance metrics use recorded mileage."
    claim = "Only distance metrics use recorded mileage."
    assert overreach_problem(claim, source) == "unsupported_restriction"


# --- Field and category identity ----------------------------------------------------


def test_field_claim_matches_its_own_row():
    row = "| Passenger count | Valid when at least 1 passenger is recorded |"
    claim = "Passenger count is valid with at least 1 passenger."
    assert field_problem(claim, "at least 1 passenger", row) is None


def test_field_claim_cannot_borrow_another_fields_rule():
    row = "| Distance | Valid when strictly positive |"
    claim = "Passenger count is valid when strictly positive."
    assert field_problem(claim, "strictly positive", row) == "subject_mismatch"


def test_category_claim_cannot_borrow_another_categorys_row():
    row = "| Suspicious | Fare above the review limit |"
    claim = "Incomplete records have a fare above the review limit."
    assert field_problem(claim, "fare above the review limit", row) == (
        "subject_mismatch"
    )


# --- Completeness -------------------------------------------------------------------

CONDITIONAL_QUOTE = "Trips are eligible only when distance is positive."


def test_claim_dropping_a_limiter_is_marked_incomplete():
    assert is_complete("Trips are eligible.", CONDITIONAL_QUOTE) is False


def test_claim_keeping_the_limiter_is_complete():
    assert is_complete(CONDITIONAL_QUOTE, CONDITIONAL_QUOTE) is True


# --- Conflicts ----------------------------------------------------------------------


def test_negation_conflicts_with_affirmation_about_the_same_subject():
    assert contradicts(
        "The distance metric is not valid for zero mileage trips.",
        "The distance metric is valid for zero mileage trips.",
    )


def test_statements_about_different_fields_never_conflict():
    assert not contradicts(
        "The passenger count is not valid for zero passengers.",
        "The distance metric is valid for zero mileage trips.",
    )


def test_different_figures_for_the_same_metric_conflict():
    assert figure_conflict("| Recorded trips | 3,475,204 |", "| Recorded trips | 3,400,000 |")
    assert not figure_conflict(
        "| Recorded trips | 3,475,204 |", "| Recorded trips | 3,475,204 |"
    )


# --- Known limitation ---------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "'require' counts as a source limiter, so a claim that adds 'Only' to a "
        "requirement sentence is not flagged. Remove this marker once fixed."
    ),
)
def test_known_gap_only_added_to_a_requirement_is_not_flagged():
    claim = "Only distance metrics require strictly positive mileage."
    assert overreach_problem(claim, RULE_LINE) == "unsupported_restriction"
