"""Parse, reconcile and describe persisted batch quality results without Streamlit.

The flag, category and eligibility names come from the Stage 2.5 validator. This module
only reads the counts that validator produced and checks that they agree with each
other; it never re-evaluates or redefines a validation rule.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from src.pipelines.validate_data import (
    INCOMPLETE_FLAGS,
    KPI_FLAGS,
    SUSPICIOUS_FLAGS,
)

WINDOW_FLAG = "flag_pickup_outside_window"
REPORT_FLAGS = (WINDOW_FLAG, *INCOMPLETE_FLAGS, *SUSPICIOUS_FLAGS)
CATEGORY_KEYS = ("valid", "incomplete", "suspicious", "incomplete_and_suspicious")
DATASET = "yellow_taxi"
MAX_BATCHES = 240  # twenty years of monthly files; the query is bounded by this limit


@dataclass(frozen=True)
class FlagInfo:
    label: str
    theme: str
    description: str


# Plain-English wording of the documented Stage 2.5 conditions (docs/cleaning-log.md).
FLAG_INFO = {
    "flag_missing_pickup": FlagInfo(
        "Missing pickup time", "Timestamps", "The pickup timestamp is empty."
    ),
    "flag_missing_dropoff": FlagInfo(
        "Missing drop-off time", "Timestamps", "The drop-off timestamp is empty."
    ),
    "flag_missing_passenger_count": FlagInfo(
        "Missing passenger count",
        "Passenger count",
        "No passenger count was recorded.",
    ),
    "flag_missing_trip_distance": FlagInfo(
        "Missing trip distance", "Fare and distance", "No trip distance was recorded."
    ),
    "flag_missing_fare_amount": FlagInfo(
        "Missing fare amount", "Fare and distance", "No fare amount was recorded."
    ),
    "flag_missing_pickup_location": FlagInfo(
        "Missing pickup zone ID", "Location", "The pickup location ID is empty."
    ),
    "flag_missing_dropoff_location": FlagInfo(
        "Missing drop-off zone ID", "Location", "The drop-off location ID is empty."
    ),
    "flag_nonfinite_pickup": FlagInfo(
        "Non-finite pickup time",
        "Timestamps",
        "The pickup timestamp is an infinite sentinel value.",
    ),
    "flag_nonfinite_dropoff": FlagInfo(
        "Non-finite drop-off time",
        "Timestamps",
        "The drop-off timestamp is an infinite sentinel value.",
    ),
    "flag_dropoff_before_pickup": FlagInfo(
        "Drop-off before pickup",
        "Timestamps",
        "Both times are finite and the drop-off is earlier than the pickup.",
    ),
    "flag_zero_duration": FlagInfo(
        "Zero duration",
        "Timestamps",
        "Both times are finite and identical.",
    ),
    "flag_nonpositive_passenger_count": FlagInfo(
        "Passenger count zero or below",
        "Passenger count",
        "A passenger count was recorded but is zero or negative.",
    ),
    "flag_nonfinite_trip_distance": FlagInfo(
        "Non-finite distance",
        "Fare and distance",
        "The trip distance is NaN or infinite.",
    ),
    "flag_nonpositive_trip_distance": FlagInfo(
        "Distance zero or below",
        "Fare and distance",
        "The trip distance is finite but zero or negative.",
    ),
    "flag_nonfinite_fare_amount": FlagInfo(
        "Non-finite fare",
        "Fare and distance",
        "The fare amount is NaN or infinite.",
    ),
    "flag_negative_fare": FlagInfo(
        "Negative fare",
        "Fare and distance",
        "The fare amount is finite and below zero. Zero fares are not flagged.",
    ),
}
THEMES = ("Timestamps", "Passenger count", "Fare and distance", "Location")


@dataclass(frozen=True)
class KpiInfo:
    label: str
    requirement: str


KPI_INFO = {
    "eligible_trip_volume": KpiInfo(
        "Recorded-trip volume", "Pickup within the source month. No other requirement."
    ),
    "eligible_fare_analysis": KpiInfo(
        "Signed recorded fare",
        "Finite fare amount. Zero and negative fares are kept.",
    ),
    "eligible_passenger_count": KpiInfo(
        "Passenger count", "Recorded passenger count above zero."
    ),
    "eligible_trip_duration": KpiInfo(
        "Trip duration", "Finite drop-off strictly after the pickup."
    ),
    "eligible_trip_distance": KpiInfo(
        "Trip distance", "Finite recorded distance above zero."
    ),
}
# kpi_summary reports the same five flags for a pickup interval under these names.
SUMMARY_KEYS = {
    "eligible_trip_volume": "recorded_trips",
    "eligible_fare_analysis": "fare_eligible_trips",
    "eligible_passenger_count": "passenger_eligible_trips",
    "eligible_trip_duration": "duration_eligible_trips",
    "eligible_trip_distance": "distance_eligible_trips",
}


def rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


@dataclass(frozen=True)
class FlagCount:
    name: str
    category: str  # "Incomplete" or "Suspicious", as assigned by the validator
    records: int
    source_records: int

    @property
    def info(self) -> FlagInfo:
        return FLAG_INFO[self.name]

    @property
    def share(self) -> float | None:
        return rate(self.records, self.source_records)


@dataclass(frozen=True)
class Categories:
    """Overlapping validator categories plus the exclusive groups derived from them."""

    source_records: int
    neither: int
    incomplete: int
    suspicious: int
    both: int

    @property
    def incomplete_only(self) -> int:
        return self.incomplete - self.both

    @property
    def suspicious_only(self) -> int:
        return self.suspicious - self.both

    @property
    def flagged(self) -> int:
        """Records with at least one incomplete or suspicious flag (the union)."""
        return self.incomplete + self.suspicious - self.both

    def exclusive(self) -> tuple[tuple[str, int], ...]:
        return (
            ("Neither", self.neither),
            ("Incomplete only", self.incomplete_only),
            ("Suspicious only", self.suspicious_only),
            ("Both", self.both),
        )


@dataclass(frozen=True)
class ReportingWindow:
    before: int
    within: int
    after: int
    unusable: int
    outside_flag: int

    @property
    def outside(self) -> int:
        return self.before + self.after


@dataclass(frozen=True)
class Eligibility:
    name: str
    records: int
    denominator: int

    @property
    def info(self) -> KpiInfo:
        return KPI_INFO[self.name]

    @property
    def share(self) -> float | None:
        return rate(self.records, self.denominator)

    @property
    def excluded(self) -> int:
        return self.denominator - self.records


@dataclass(frozen=True)
class QualityReport:
    flags: tuple[FlagCount, ...]
    categories: Categories
    window: ReportingWindow
    eligibility: tuple[Eligibility, ...]
    reconciliation_difference: int


@dataclass(frozen=True)
class Lineage:
    source_filename: str
    raw_sha256: str
    validated_sha256: str
    quality_report_sha256: str
    validation_policy_version: str
    pipeline_version: str
    identity_version: str
    loaded_at: datetime
    validated_at_utc: str | None
    reconciled_at: datetime | None


@dataclass(frozen=True)
class BatchQuality:
    source_month: date
    source_records: int
    loaded_records: int
    lineage: Lineage
    report: QualityReport | None
    report_issue: str | None

    @property
    def identity(self) -> tuple[str, str, str, str]:
        """Changes whenever the batch or its report is replaced, for cache keys."""
        return (
            self.source_month.isoformat(),
            self.lineage.raw_sha256,
            self.lineage.loaded_at.isoformat(),
            (
                ""
                if self.lineage.reconciled_at is None
                else self.lineage.reconciled_at.isoformat()
            ),
        )

    @property
    def status(self) -> str:
        if self.report is not None:
            return "Loaded · report reconciled"
        if self.lineage.reconciled_at is None:
            return "Loaded · no quality report"
        return "Loaded · report failed checks"


class ReportError(ValueError):
    """The stored quality report is absent, malformed or internally inconsistent."""


def _count(value: Any, name: str) -> int:
    # bool is a subclass of int, so reject it explicitly.
    if type(value) is not int or value < 0:
        raise ReportError(f"{name} is not a non-negative whole number.")
    return value


def _section(value: Any, keys: Sequence[str], name: str) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ReportError(f"The {name} section is missing or not an object.")
    if set(value) != set(keys):
        raise ReportError(f"The {name} section does not list the expected fields.")
    return {key: _count(value[key], key) for key in keys}


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ReportError(message)


def parse_report(row: Mapping[str, Any], source_records: int) -> QualityReport:
    """Validate one persisted report against itself and its batch's source count."""
    if row.get("reconciled_at") is None:
        raise ReportError("No quality report is stored for this batch.")
    flags = _section(row.get("quality_flags"), REPORT_FLAGS, "quality-flag")
    categories = _section(
        row.get("quality_categories"), CATEGORY_KEYS, "quality-category"
    )
    eligibility = _section(row.get("kpi_eligibility"), KPI_FLAGS, "KPI eligibility")
    window = ReportingWindow(
        _count(row.get("before_count"), "before_count"),
        _count(row.get("within_count"), "within_count"),
        _count(row.get("after_count"), "after_count"),
        _count(row.get("unusable_count"), "unusable_count"),
        flags[WINDOW_FLAG],
    )
    difference = row.get("reconciliation_difference")
    if type(difference) is not int:
        raise ReportError("The pipeline reconciliation difference is unavailable.")

    split = Categories(
        source_records,
        categories["valid"],
        categories["incomplete"],
        categories["suspicious"],
        categories["incomplete_and_suspicious"],
    )
    _check(
        difference == 0, "The pipeline recorded a non-zero reconciliation difference."
    )
    _check(
        split.both <= min(split.incomplete, split.suspicious),
        "The overlap exceeds one of its categories.",
    )
    _check(
        split.neither + split.flagged == source_records,
        "The quality categories do not account for every source record.",
    )
    _check(
        window.before + window.within + window.after + window.unusable
        == source_records,
        "The pickup buckets do not account for every source record.",
    )
    _check(
        window.outside_flag == window.outside,
        "The outside-window flag disagrees with the pickup buckets.",
    )
    for names, total, label in (
        (INCOMPLETE_FLAGS, split.incomplete, "incomplete"),
        (SUSPICIOUS_FLAGS, split.suspicious, "suspicious"),
    ):
        counts = [flags[name] for name in names]
        # A category is the union of its flags: at least the largest, at most the sum.
        _check(
            max(counts) <= total <= sum(counts),
            f"The {label} category disagrees with its individual flags.",
        )
    _check(
        eligibility["eligible_trip_volume"] == window.within,
        "Recorded-trip eligibility differs from in-month pickups.",
    )
    _check(
        all(count <= window.within for count in eligibility.values()),
        "A KPI has more eligible records than in-month pickups.",
    )
    return QualityReport(
        tuple(
            FlagCount(
                name,
                "Incomplete" if name in INCOMPLETE_FLAGS else "Suspicious",
                flags[name],
                source_records,
            )
            for name in (*INCOMPLETE_FLAGS, *SUSPICIOUS_FLAGS)
        ),
        split,
        window,
        tuple(
            Eligibility(name, eligibility[name], window.within) for name in KPI_FLAGS
        ),
        difference,
    )


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value or not value.isprintable():
        raise ValueError(f"{name} is not a printable label.")
    return value


def _sha(value: Any, name: str) -> str:
    text = _text(value, name)
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise ValueError(f"{name} is not a SHA-256 digest.")
    return text


def parse_batch(row: Mapping[str, Any]) -> BatchQuality:
    """Read one view row. Lineage must be valid; report problems are kept as a status."""
    month = row.get("source_month")
    if type(month) is not date or month.day != 1 or row.get("dataset") != DATASET:
        raise ValueError("The batch month or dataset is not valid.")
    source = _count(row.get("source_row_count"), "source_row_count")
    loaded = _count(row.get("loaded_row_count"), "loaded_row_count")
    loaded_at, reconciled_at = row.get("loaded_at"), row.get("reconciled_at")
    if not isinstance(loaded_at, datetime) or not (
        reconciled_at is None or isinstance(reconciled_at, datetime)
    ):
        raise ValueError("The batch timestamps are not valid.")
    filename = _text(row.get("source_filename"), "source_filename")
    if "/" in filename or "\\" in filename:
        raise ValueError("The source filename must not contain a path.")
    validated_at = row.get("validated_at_utc")
    lineage = Lineage(
        filename,
        _sha(row.get("raw_sha256"), "raw_sha256"),
        _sha(row.get("validated_sha256"), "validated_sha256"),
        _sha(row.get("quality_report_sha256"), "quality_report_sha256"),
        _text(row.get("validation_policy_version"), "validation_policy_version"),
        _text(row.get("pipeline_version"), "pipeline_version"),
        _text(row.get("identity_version"), "identity_version"),
        loaded_at,
        (
            validated_at
            if type(validated_at) is str and validated_at.isprintable()
            else None
        ),
        reconciled_at,
    )
    try:
        if loaded != source:
            raise ReportError("Loaded rows differ from the source row count.")
        report, issue = parse_report(row, source), None
    except ReportError as error:
        report, issue = None, str(error)
    return BatchQuality(month, source, loaded, lineage, report, issue)


def parse_batches(rows: Sequence[Mapping[str, Any]]) -> tuple[BatchQuality, ...]:
    batches = tuple(parse_batch(row) for row in rows)
    months = [batch.source_month for batch in batches]
    if len(set(months)) != len(months):
        raise ValueError("A source month appears more than once.")
    return tuple(sorted(batches, key=lambda b: b.source_month, reverse=True))


@dataclass(frozen=True)
class LiveCounts:
    """Counts recomputed now from reporting.trip_metrics for the whole source batch."""

    source_records: int
    eligibility: Mapping[str, int]


def parse_live_counts(rows: Sequence[Mapping[str, Any]]) -> LiveCounts:
    if len(rows) != 1:
        raise ValueError("Expected one live count row.")
    (row,) = rows
    return LiveCounts(
        _count(row.get("source_records"), "source_records"),
        {name: _count(row.get(name), name) for name in KPI_FLAGS},
    )


@dataclass(frozen=True)
class Check:
    label: str
    evidence: str
    expected: int | None
    observed: int | None
    status: str  # "Matched", "Differs" or "Not available"


def _compare(
    label: str, evidence: str, expected: int | None, observed: int | None
) -> Check:
    if expected is None or observed is None:
        status = "Not available"
    else:
        status = "Matched" if expected == observed else "Differs"
    return Check(label, evidence, expected, observed, status)


def reconciliation(batch: BatchQuality, live: LiveCounts | None) -> tuple[Check, ...]:
    """Compare persisted batch counts with each other and with live reader counts."""
    report = batch.report
    categories = report.categories if report else None
    window = report.window if report else None
    stored = {e.name: e.records for e in report.eligibility} if report else {}
    checks = [
        _compare(
            "Loaded fact rows",
            "Ingestion metadata",
            batch.source_records,
            batch.loaded_records,
        ),
        _compare(
            "Live source-batch row count",
            "Live count from reporting view",
            batch.source_records,
            live.source_records if live else None,
        ),
        _compare(
            "Exclusive quality groups",
            "Persisted report",
            batch.source_records,
            sum(count for _, count in categories.exclusive()) if categories else None,
        ),
        _compare(
            "Pickup-window buckets",
            "Persisted report",
            batch.source_records,
            (
                window.before + window.within + window.after + window.unusable
                if window
                else None
            ),
        ),
    ]
    for name in KPI_FLAGS:
        checks.append(
            _compare(
                f"{KPI_INFO[name].label} eligibility",
                "Live count from reporting view",
                stored.get(name),
                live.eligibility[name] if live else None,
            )
        )
    return tuple(checks)


def range_eligibility(summary: Mapping[str, Any]) -> tuple[Eligibility, ...] | None:
    """Eligibility for a pickup-date interval; its denominator is recorded trips in it."""
    counts = {name: _count(summary.get(key), key) for name, key in SUMMARY_KEYS.items()}
    trips = counts["eligible_trip_volume"]
    if not trips:
        return None
    if any(value > trips for value in counts.values()):
        raise ValueError("Eligible counts exceed recorded trips for the interval.")
    return tuple(Eligibility(name, counts[name], trips) for name in KPI_FLAGS)


def short_hash(digest: str) -> str:
    return f"{digest[:12]}…{digest[-6:]}"
