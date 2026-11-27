"""Quality report parsing, overlap arithmetic, denominators and reconciliation."""

import copy
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from app.frontend import quality
from src.pipelines import monthly_pipeline, validate_data

LOADED = datetime(2025, 3, 2, 9, 30, tzinfo=UTC)
RECONCILED = datetime(2025, 3, 2, 9, 31, tzinfo=UTC)


def flags(**counts: int) -> dict[str, int]:
    values = dict.fromkeys(quality.REPORT_FLAGS, 0)
    values.update(counts)
    return values


def batch_row(month: date = date(2025, 1, 1), **changes) -> dict:
    """A synthetic view row: 100 records whose counts agree with each other."""
    row = {
        "dataset": "yellow_taxi",
        "source_month": month,
        "source_filename": f"yellow_tripdata_{month:%Y-%m}.parquet",
        "raw_sha256": "a" * 64,
        "validated_sha256": "b" * 64,
        "quality_report_sha256": "c" * 64,
        "validation_policy_version": "2.5.1",
        "pipeline_version": "2.6.0",
        "identity_version": "raw-parquet-ordinal-v1",
        "source_row_count": 100,
        "loaded_row_count": 100,
        "loaded_at": LOADED,
        "before_count": 2,
        "within_count": 97,
        "after_count": 1,
        "unusable_count": 0,
        "quality_flags": flags(
            flag_pickup_outside_window=3,
            flag_missing_passenger_count=25,
            flag_negative_fare=12,
            flag_nonpositive_trip_distance=8,
            flag_zero_duration=3,
            flag_dropoff_before_pickup=1,
            flag_nonpositive_passenger_count=2,
        ),
        "quality_categories": {
            "valid": 60,
            "incomplete": 25,
            "suspicious": 20,
            "incomplete_and_suspicious": 5,
        },
        "kpi_eligibility": {
            "eligible_trip_volume": 97,
            "eligible_fare_analysis": 97,
            "eligible_passenger_count": 75,
            "eligible_trip_duration": 95,
            "eligible_trip_distance": 90,
        },
        "reconciliation_difference": 0,
        "validated_at_utc": "2025-03-02T09:00:00+00:00",
        "reconciled_at": RECONCILED,
    }
    row.update(changes)
    return row


def live(source: int = 100, **changes: int) -> quality.LiveCounts:
    counts = dict(batch_row()["kpi_eligibility"]) | changes
    return quality.LiveCounts(source, counts)


def test_names_come_from_the_validator_not_the_dashboard():
    assert quality.REPORT_FLAGS == monthly_pipeline.QUALITY_FLAGS
    assert set(quality.FLAG_INFO) == set(
        validate_data.INCOMPLETE_FLAGS + validate_data.SUSPICIOUS_FLAGS
    )
    assert len(quality.FLAG_INFO) == 16
    assert tuple(quality.KPI_INFO) == validate_data.KPI_FLAGS
    assert {info.theme for info in quality.FLAG_INFO.values()} == set(quality.THEMES)
    summary_sql = (
        Path(__file__).resolve().parents[2] / "src/database/queries/kpi_summary.sql"
    ).read_text()
    assert all(f"AS {key}" in summary_sql for key in quality.SUMMARY_KEYS.values())


def test_report_parses_with_overlaps_exclusive_groups_and_denominators():
    batch = quality.parse_batch(batch_row())
    report = batch.report
    assert batch.report_issue is None and batch.status == "Loaded · report reconciled"
    split = report.categories
    assert (split.incomplete_only, split.suspicious_only, split.flagged) == (20, 15, 40)
    assert split.exclusive() == (
        ("Neither", 60),
        ("Incomplete only", 20),
        ("Suspicious only", 15),
        ("Both", 5),
    )
    assert sum(count for _, count in split.exclusive()) == batch.source_records
    # All 16 flags are present, zero counts included, each over source records.
    assert len(report.flags) == 16
    assert [f.name for f in report.flags if f.category == "Incomplete"] == list(
        validate_data.INCOMPLETE_FLAGS
    )
    by_name = {f.name: f for f in report.flags}
    assert by_name["flag_missing_pickup"].records == 0
    assert by_name["flag_negative_fare"].share == 12 / 100
    assert quality.WINDOW_FLAG not in by_name
    assert (report.window.outside, report.window.outside_flag) == (3, 3)
    # Eligibility divides by in-month pickups, not source records.
    passenger = report.eligibility[2]
    assert (passenger.records, passenger.denominator, passenger.excluded) == (
        75,
        97,
        22,
    )


def test_synthetic_overlapping_quality_groups_reconcile():
    synthetic = quality.Categories(100, 63, 24, 20, 7)
    assert synthetic.incomplete_only == 17
    assert synthetic.suspicious_only == 13
    assert synthetic.flagged == 37
    assert sum(count for _, count in synthetic.exclusive()) == 100
    # Adding the overlapping categories counts the seven shared records twice.
    assert synthetic.neither + synthetic.incomplete + synthetic.suspicious == 107


def test_missing_report_keeps_the_batch_with_a_truthful_status():
    row = batch_row(
        reconciled_at=None,
        before_count=None,
        within_count=None,
        after_count=None,
        unusable_count=None,
        quality_flags=None,
        quality_categories=None,
        kpi_eligibility=None,
        reconciliation_difference=None,
        validated_at_utc=None,
    )
    batch = quality.parse_batch(row)
    assert batch.report is None
    assert batch.report_issue == "No quality report is stored for this batch."
    assert batch.status == "Loaded · no quality report"
    assert batch.lineage.validated_at_utc is None


def _drop(section: str, key: str):
    def change(row):
        del row[section][key]

    return change


def _set(section: str, key: str, value):
    def change(row):
        row[section][key] = value

    return change


def _top(key: str, value):
    def change(row):
        row[key] = value

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_top("quality_flags", None), "quality-flag section is missing"),
        (_top("quality_flags", [1, 2]), "quality-flag section is missing"),
        (_drop("quality_flags", "flag_zero_duration"), "expected fields"),
        (_set("quality_flags", "flag_invented", 1), "expected fields"),
        (_set("quality_flags", "flag_zero_duration", True), "whole number"),
        (_set("quality_flags", "flag_zero_duration", -1), "whole number"),
        (_set("quality_flags", "flag_zero_duration", "3"), "whole number"),
        (_set("quality_flags", "flag_zero_duration", 3.0), "whole number"),
        (_set("quality_categories", "valid", 61), "every source record"),
        (_set("quality_categories", "incomplete_and_suspicious", 26), "overlap"),
        (_top("before_count", 3), "pickup buckets"),
        (_top("within_count", None), "within_count"),
        (_set("quality_flags", "flag_pickup_outside_window", 2), "outside-window"),
        (_set("quality_flags", "flag_missing_passenger_count", 26), "incomplete"),
        (_set("quality_flags", "flag_negative_fare", 3), "suspicious"),
        (_set("kpi_eligibility", "eligible_trip_volume", 96), "in-month pickups"),
        (_set("kpi_eligibility", "eligible_trip_distance", 98), "in-month pickups"),
        (_top("reconciliation_difference", 1), "non-zero reconciliation"),
        (_top("reconciliation_difference", "0"), "difference is unavailable"),
        (_top("loaded_row_count", 99), "Loaded rows differ"),
    ],
)
def test_inconsistent_reports_are_withheld_not_shown(change, message):
    row = copy.deepcopy(batch_row())
    change(row)
    batch = quality.parse_batch(row)
    assert batch.report is None and message in batch.report_issue
    assert batch.status == "Loaded · report failed checks"


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset": "green_taxi"},
        {"source_month": date(2025, 1, 2)},
        {"source_month": "2025-01-01"},
        {"raw_sha256": "A" * 64},
        {"validated_sha256": "b" * 63},
        {"source_filename": "/Users/someone/data/raw/file.parquet"},
        {"source_filename": "line\nbreak.parquet"},
        {"pipeline_version": ""},
        {"source_row_count": -1},
        {"loaded_at": None},
        {"reconciled_at": "yesterday"},
    ],
)
def test_invalid_lineage_rejects_the_batch(changes):
    with pytest.raises(ValueError):
        quality.parse_batch(batch_row(**changes))


def test_batches_are_newest_first_and_months_unique():
    rows = [
        batch_row(date(2025, 1, 1)),
        batch_row(date(2025, 2, 1), raw_sha256="d" * 64),
    ]
    assert [b.source_month.month for b in quality.parse_batches(rows)] == [2, 1]
    assert quality.parse_batches([]) == ()
    with pytest.raises(ValueError, match="more than once"):
        quality.parse_batches([batch_row(), batch_row()])


def test_batch_identity_changes_when_report_or_load_changes():
    base = quality.parse_batch(batch_row()).identity
    assert quality.parse_batch(batch_row(reconciled_at=LOADED)).identity != base
    assert quality.parse_batch(batch_row(raw_sha256="e" * 64)).identity != base
    assert quality.parse_batch(batch_row(reconciled_at=None)).identity != base


def test_reconciliation_compares_persisted_and_live_counts():
    batch = quality.parse_batch(batch_row())
    checks = quality.reconciliation(batch, live())
    assert len(checks) == 9
    assert {c.status for c in checks} == {"Matched"}
    differs = quality.reconciliation(batch, live(101, eligible_trip_distance=89))
    by_label = {c.label: c for c in differs}
    assert by_label["Live source-batch row count"].status == "Differs"
    assert by_label["Trip distance eligibility"].observed == 89
    assert by_label["Trip distance eligibility"].status == "Differs"
    assert by_label["Loaded fact rows"].status == "Matched"


def test_reconciliation_marks_missing_evidence_as_not_available():
    missing = quality.parse_batch(batch_row(reconciled_at=None))
    statuses = {c.label: c.status for c in quality.reconciliation(missing, live())}
    assert statuses["Loaded fact rows"] == "Matched"
    assert statuses["Live source-batch row count"] == "Matched"
    assert statuses["Exclusive quality groups"] == "Not available"
    assert statuses["Passenger count eligibility"] == "Not available"
    no_live = quality.reconciliation(quality.parse_batch(batch_row()), None)
    assert {c.label: c.status for c in no_live}["Live source-batch row count"] == (
        "Not available"
    )


def test_live_counts_are_parsed_strictly():
    row = {"source_records": 100, **batch_row()["kpi_eligibility"]}
    assert quality.parse_live_counts([row]).source_records == 100
    for rows in ([], [row, row], [row | {"source_records": None}]):
        with pytest.raises(ValueError):
            quality.parse_live_counts(rows)


def summary(**changes) -> dict:
    values = {
        "recorded_trips": 50,
        "fare_eligible_trips": 50,
        "passenger_eligible_trips": 40,
        "duration_eligible_trips": 49,
        "distance_eligible_trips": 45,
        "signed_fare_total": 12.5,
    }
    return values | changes


def test_pickup_date_eligibility_uses_recorded_trips_as_denominator():
    eligibility = quality.range_eligibility(summary())
    assert [e.denominator for e in eligibility] == [50] * 5
    assert [e.records for e in eligibility] == [50, 50, 40, 49, 45]
    assert quality.range_eligibility(summary(recorded_trips=0)) is None
    with pytest.raises(ValueError):
        quality.range_eligibility(summary(distance_eligible_trips=51))
    with pytest.raises(ValueError):
        quality.range_eligibility(summary(fare_eligible_trips=None))


def test_formatting_helpers():
    from app.frontend.quality_charts import pct

    assert [pct(v) for v in (None, 0, 0.000001, 0.0000357, 0.15543, 1)] == [
        "—",
        "0%",
        "<0.001%",
        "0.004%",
        "15.5%",
        "100.0%",
    ]
    assert quality.short_hash("0123456789ab" + "c" * 46 + "fedcba") == (
        "0123456789ab…fedcba"
    )


def test_migration_004_adds_only_the_batch_view_and_keeps_history():
    migrations = Path(__file__).resolve().parents[2] / "src/database/migrations"
    import hashlib

    # SHA-256 values in the application ledger before Stage 4.4.
    recorded = {
        "001_taxi_core.sql": "1e5a4eb4517deaf8a911cdc276e3779945c7f4fce0a98f16d4d116f0f23e9d81",
        "002_reporting_views.sql": "c8947ac64e62a547b64a099429ebe912b75acebd6cb3df41c350afc08f704360",
        "003_zone_lookup_boroughs.sql": "0f967d7291c747d3035e56b8936505b4c18a7ce75079d217a8f0736e691745a9",
    }
    for name, digest in recorded.items():
        assert hashlib.sha256((migrations / name).read_bytes()).hexdigest() == digest
    text = (migrations / "004_batch_quality_view.sql").read_text(encoding="utf-8")
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("--")
    )
    assert "CREATE VIEW reporting.batch_quality" in code
    assert "REVOKE ALL ON reporting.batch_quality FROM PUBLIC" in code
    # Grants live in the provisioning code; the view reads no trip rows.
    for forbidden in ("GRANT", "trip_fact", "batch_id,", "source_report AS", "::"):
        assert forbidden not in code, forbidden
