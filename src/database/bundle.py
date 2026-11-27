"""Verify a published monthly bundle against the immutable raw source."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import duckdb

from src.database.batches import BatchMetadata
from src.pipelines.monthly_pipeline import (
    DERIVED_COLUMNS,
    PARQUET_NAME,
    PIPELINE_NAME,
    QUALITY_FLAGS,
    REPORT_NAME,
    reporting_window,
)
from src.pipelines.validate_data import (
    KPI_FLAGS,
    PICKUP_BUCKETS,
    POLICY_VERSION,
    summarize_validation,
    validated_trips,
)

# Explicit types prevent silent timestamp rounding or float/numeric conversion.
SOURCE_TYPES = {
    "VendorID": "INTEGER",
    "tpep_pickup_datetime": "TIMESTAMP",
    "tpep_dropoff_datetime": "TIMESTAMP",
    "passenger_count": "BIGINT",
    "trip_distance": "DOUBLE",
    "RatecodeID": "BIGINT",
    "store_and_fwd_flag": "VARCHAR",
    "PULocationID": "INTEGER",
    "DOLocationID": "INTEGER",
    "payment_type": "BIGINT",
    "fare_amount": "DOUBLE",
    "extra": "DOUBLE",
    "mta_tax": "DOUBLE",
    "tip_amount": "DOUBLE",
    "tolls_amount": "DOUBLE",
    "improvement_surcharge": "DOUBLE",
    "total_amount": "DOUBLE",
    "congestion_surcharge": "DOUBLE",
    "Airport_fee": "DOUBLE",
    "cbd_congestion_fee": "DOUBLE",
}
SOURCE_NAMES = {
    "VendorID": "vendor_id",
    "RatecodeID": "rate_code_id",
    "PULocationID": "pu_location_id",
    "DOLocationID": "do_location_id",
}
PG_TYPES = {
    "INTEGER": "integer",
    "TIMESTAMP": "timestamp without time zone",
    "BIGINT": "bigint",
    "DOUBLE": "double precision",
    "VARCHAR": "text",
    "BOOLEAN": "boolean",
}
PAYLOAD_TYPES = SOURCE_TYPES | dict.fromkeys(sorted(DERIVED_COLUMNS), "BOOLEAN")
ORDINAL = "source_row_number"
PAYLOAD_COLUMNS = tuple(PAYLOAD_TYPES)
CSV_COLUMNS = (ORDINAL, *PAYLOAD_COLUMNS)
DB_COLUMNS = tuple(SOURCE_NAMES.get(name, name.lower()) for name in CSV_COLUMNS)
DB_SCHEMA = {
    "batch_id": ("bigint", "NO", None),
    ORDINAL: ("bigint", "NO", None),
} | {
    SOURCE_NAMES.get(name, name.lower()): (
        PG_TYPES[dtype],
        "YES" if name in SOURCE_TYPES else "NO",
        6 if dtype == "TIMESTAMP" else None,
    )
    for name, dtype in PAYLOAD_TYPES.items()
}
SUMMARY_GROUPS = {
    "pickup_buckets": PICKUP_BUCKETS,
    "quality_flags": QUALITY_FLAGS,
    "kpi_eligibility": KPI_FLAGS,
    "quality_categories": (
        "valid",
        "incomplete",
        "suspicious",
        "incomplete_and_suspicious",
    ),
}


@dataclass(frozen=True)
class CheckedBundle:
    """Verified source paths, provenance and expected reporting counts."""

    raw: Path
    validated: Path
    report_path: Path
    report: dict
    batch: BatchMetadata

    def verify_unchanged(self) -> None:
        """Abort if a source file was replaced during ingestion."""
        for path, expected in (
            (self.raw, self.batch.raw_sha256),
            (self.validated, self.batch.validated_sha256),
            (self.report_path, self.batch.quality_report_sha256),
        ):
            if _digest(path) != expected:
                raise ValueError(f"Bundle input changed during ingestion: {path.name}.")


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _assert_schema(
    relation: duckdb.DuckDBPyRelation, expected: dict[str, str], label: str
) -> None:
    actual = dict(zip(relation.columns, map(str, relation.types), strict=True))
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        mismatched = sorted(
            name
            for name in expected.keys() & actual.keys()
            if expected[name] != actual[name]
        )
        raise ValueError(
            f"{label} schema mismatch: missing={missing}, extra={extra}, types={mismatched}."
        )


def _read_bundle(raw: Path, directory: Path) -> CheckedBundle:
    raw = raw.resolve()
    validated = (directory / PARQUET_NAME).resolve()
    report_path = (directory / REPORT_NAME).resolve()
    for path in (raw, validated):
        if not path.is_file() or any(char in str(path) for char in "*?[]"):
            raise ValueError(f"Expected a single local Parquet file: {path.name}.")

    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    try:
        source = report["source"]
        period = report["reporting_period"]
        month = period["source_month"]
        start, end = reporting_window(month)
        if (
            report["pipeline"] != PIPELINE_NAME
            or not isinstance(report["pipeline_version"], str)
            or not report["pipeline_version"]
            or report["validation_policy_version"] != POLICY_VERSION
            or source["filename"] != raw.name
            or period["start_inclusive"] != start.isoformat()
            or period["end_exclusive"] != end.isoformat()
            or report["output"]
            != {"filename": PARQUET_NAME, "column_count": len(PAYLOAD_COLUMNS)}
        ):
            raise ValueError("Unsupported or inconsistent bundle metadata.")
        rows = report["row_counts"]["source"]
        counters = [
            rows,
            report["row_counts"]["output"],
            report["reconciliation_difference"],
        ]
        for group, names in SUMMARY_GROUPS.items():
            if set(report[group]) != set(names):
                raise ValueError(f"Unexpected quality report fields in {group}.")
            counters.extend(report[group].values())
        if any(type(count) is not int or count < 0 for count in counters):
            raise ValueError("Quality report counts must be nonnegative integers.")
        if rows != counters[1] or counters[2] != 0:
            raise ValueError("Source and output row counts do not reconcile.")
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing or malformed quality report metadata.") from exc

    raw_digest = _digest(raw)
    if source["sha256"] != raw_digest:
        raise ValueError("Raw Parquet SHA-256 does not match the quality report.")
    return CheckedBundle(
        raw,
        validated,
        report_path,
        report,
        BatchMetadata(
            dataset="yellow_taxi",
            source_month=start,
            source_filename=raw.name,
            raw_sha256=raw_digest,
            validated_sha256=_digest(validated),
            quality_report_sha256=hashlib.sha256(report_bytes).hexdigest(),
            validation_policy_version=POLICY_VERSION,
            pipeline_version=report["pipeline_version"],
            identity_version="raw-parquet-ordinal-v1",
            row_count=rows,
        ),
    )


def _check_report(counts: dict[str, int], bundle: CheckedBundle) -> None:
    if (
        counts["source_rows"] != bundle.batch.row_count
        or counts["reconciliation_difference"]
    ):
        raise ValueError("Validated Parquet and report row counts do not reconcile.")
    for group, keys in SUMMARY_GROUPS.items():
        if group == "quality_categories":
            expected = {
                key: counts[f"is_{key}"]
                for key in ("valid", "incomplete", "suspicious")
            }
            expected["incomplete_and_suspicious"] = (
                sum(expected.values()) - counts["source_rows"]
            )
        else:
            expected = {key: counts[key] for key in keys}
        if expected != bundle.report[group]:
            raise ValueError(
                f"Validated Parquet disagrees with quality report {group}."
            )


def inspect_bundle(
    connection: duckdb.DuckDBPyConnection, raw: Path, directory: Path
) -> tuple[CheckedBundle, duckdb.DuckDBPyRelation]:
    """Verify the bundle and return validated raw rows with their physical ordinals."""
    bundle = _read_bundle(raw, directory)
    published = connection.read_parquet(str(bundle.validated), hive_partitioning=False)
    _assert_schema(published, PAYLOAD_TYPES, "Validated Parquet")
    _check_report(summarize_validation(published), bundle)

    source = connection.read_parquet(str(bundle.raw), hive_partitioning=False)
    _assert_schema(source, SOURCE_TYPES, "Raw Parquet")
    start, end = reporting_window(bundle.report["reporting_period"]["source_month"])
    regenerated = validated_trips(
        connection, bundle.raw, start, end, include_source_row_number=True
    )
    fields = ", ".join(f'"{name}"' for name in PAYLOAD_COLUMNS)
    regenerated.project(fields).create_view("raw_payload", replace=True)
    published.project(fields).create_view("published_payload", replace=True)
    # Compare complete rows and their multiplicities, independent of file order.
    difference = connection.sql("""
        SELECT * EXCLUDE (delta), sum(delta) AS difference
        FROM (
            SELECT *, 1 AS delta FROM raw_payload
            UNION ALL
            SELECT *, -1 AS delta FROM published_payload
        ) AS compared
        GROUP BY ALL
        HAVING sum(delta) <> 0
        LIMIT 1
        """).fetchall()
    if difference:
        raise ValueError(
            "Validated Parquet row values differ from regenerated source rows."
        )
    bundle.verify_unchanged()
    return bundle, regenerated
