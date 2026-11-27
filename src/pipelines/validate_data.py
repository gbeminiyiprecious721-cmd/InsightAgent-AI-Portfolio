"""Validate Yellow Taxi Parquet rows without changing source values."""

from datetime import date
from pathlib import Path

import duckdb

SOURCE = Path("data/raw/yellow_tripdata_2025-01.parquet")
WINDOW_START = date(2025, 1, 1)
WINDOW_END = date(2025, 2, 1)
POLICY_VERSION = "2.5.1"

INCOMPLETE_FLAGS = (
    "flag_missing_pickup",
    "flag_missing_dropoff",
    "flag_missing_passenger_count",
    "flag_missing_trip_distance",
    "flag_missing_fare_amount",
    "flag_missing_pickup_location",
    "flag_missing_dropoff_location",
)
SUSPICIOUS_FLAGS = (
    "flag_nonfinite_pickup",
    "flag_nonfinite_dropoff",
    "flag_dropoff_before_pickup",
    "flag_zero_duration",
    "flag_nonpositive_passenger_count",
    "flag_nonfinite_trip_distance",
    "flag_nonpositive_trip_distance",
    "flag_nonfinite_fare_amount",
    "flag_negative_fare",
)
PICKUP_BUCKETS = (
    "before_reporting_window",
    "within_reporting_window",
    "after_reporting_window",
    "unusable_pickup_for_window",
)
KPI_FLAGS = (
    "eligible_trip_volume",
    "eligible_fare_analysis",
    "eligible_passenger_count",
    "eligible_trip_duration",
    "eligible_trip_distance",
)


def validated_trips(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    window_start: date = WINDOW_START,
    window_end: date = WINDOW_END,
    *,
    include_source_row_number: bool = False,
) -> duckdb.DuckDBPyRelation:
    """Return a lazy relation with every source column, quality flag and KPI flag."""
    if window_start >= window_end:
        raise ValueError("Reporting window start must precede its end.")

    projection = "trips.*"
    if include_source_row_number:
        source_columns = connection.read_parquet(
            str(path), hive_partitioning=False
        ).columns
        if {"file_row_number", "source_row_number"} & {
            name.lower() for name in source_columns
        }:
            raise ValueError(
                "Source Parquet contains a reserved physical row number column."
            )
        # DuckDB returns the physical Parquet position instead of query output order.
        projection = "trips.* RENAME (file_row_number AS source_row_number)"

    incomplete = " OR ".join(INCOMPLETE_FLAGS)
    suspicious = " OR ".join(SUSPICIOUS_FLAGS)
    # SQL fragments are fixed. Dates, the file path and the ordinal option are bound.
    return connection.sql(
        f"""
        WITH bounds AS (
            SELECT ?::TIMESTAMP AS window_start, ?::TIMESTAMP AS window_end
        ),
        flagged AS (
            SELECT {projection},
                   coalesce(isfinite(tpep_pickup_datetime)
                       AND tpep_pickup_datetime < window_start, false)
                       AS before_reporting_window,
                   coalesce(isfinite(tpep_pickup_datetime)
                       AND tpep_pickup_datetime >= window_start
                       AND tpep_pickup_datetime < window_end, false)
                       AS within_reporting_window,
                   coalesce(isfinite(tpep_pickup_datetime)
                       AND tpep_pickup_datetime >= window_end, false)
                       AS after_reporting_window,
                   tpep_pickup_datetime IS NULL AS flag_missing_pickup,
                   tpep_dropoff_datetime IS NULL AS flag_missing_dropoff,
                   coalesce(NOT isfinite(tpep_pickup_datetime), false)
                       AS flag_nonfinite_pickup,
                   coalesce(NOT isfinite(tpep_dropoff_datetime), false)
                       AS flag_nonfinite_dropoff,
                   coalesce(isfinite(tpep_pickup_datetime)
                       AND isfinite(tpep_dropoff_datetime)
                       AND tpep_dropoff_datetime < tpep_pickup_datetime, false)
                       AS flag_dropoff_before_pickup,
                   coalesce(isfinite(tpep_pickup_datetime)
                       AND tpep_dropoff_datetime = tpep_pickup_datetime, false)
                       AS flag_zero_duration,
                   passenger_count IS NULL AS flag_missing_passenger_count,
                   coalesce(passenger_count <= 0, false)
                       AS flag_nonpositive_passenger_count,
                   trip_distance IS NULL AS flag_missing_trip_distance,
                   coalesce(NOT isfinite(trip_distance), false)
                       AS flag_nonfinite_trip_distance,
                   coalesce(isfinite(trip_distance) AND trip_distance <= 0, false)
                       AS flag_nonpositive_trip_distance,
                   fare_amount IS NULL AS flag_missing_fare_amount,
                   coalesce(NOT isfinite(fare_amount), false)
                       AS flag_nonfinite_fare_amount,
                   coalesce(isfinite(fare_amount) AND fare_amount < 0, false)
                       AS flag_negative_fare,
                   PULocationID IS NULL AS flag_missing_pickup_location,
                   DOLocationID IS NULL AS flag_missing_dropoff_location
            FROM read_parquet(?, hive_partitioning = false, file_row_number = ?) AS trips
            CROSS JOIN bounds
        ),
        classified AS (
            SELECT *,
                   before_reporting_window OR after_reporting_window
                       AS flag_pickup_outside_window,
                   flag_missing_pickup OR flag_nonfinite_pickup
                       AS unusable_pickup_for_window,
                   ({incomplete}) AS is_incomplete,
                   ({suspicious}) AS is_suspicious
            FROM flagged
        )
        SELECT *,
               NOT (is_incomplete OR is_suspicious) AS is_valid,
               within_reporting_window AS eligible_trip_volume,
               within_reporting_window
                   AND NOT (flag_missing_fare_amount OR flag_nonfinite_fare_amount)
                   AS eligible_fare_analysis,
               within_reporting_window AND NOT (
                   flag_missing_passenger_count OR flag_nonpositive_passenger_count
               ) AS eligible_passenger_count,
               within_reporting_window AND NOT (
                   flag_missing_dropoff OR flag_nonfinite_dropoff
                   OR flag_dropoff_before_pickup OR flag_zero_duration
               ) AS eligible_trip_duration,
               within_reporting_window AND NOT (
                   flag_missing_trip_distance OR flag_nonfinite_trip_distance
                   OR flag_nonpositive_trip_distance
               ) AS eligible_trip_distance
        FROM classified
        """,
        params=[window_start, window_end, str(path), include_source_row_number],
    )


def summarize_validation(trips: duckdb.DuckDBPyRelation) -> dict[str, int]:
    """Count flags and reconcile the four disjoint pickup buckets in one scan."""
    fields = (
        *PICKUP_BUCKETS,
        "flag_pickup_outside_window",
        *INCOMPLETE_FLAGS,
        *SUSPICIOUS_FLAGS,
        "is_valid",
        "is_incomplete",
        "is_suspicious",
        *KPI_FLAGS,
    )
    # COUNT with FILTER gives zero even when the source has no rows.
    counts = [f"count(*) FILTER (WHERE {field})" for field in fields]
    result = trips.aggregate(", ".join(["count(*)", *counts])).fetchall()[0]
    summary = dict(zip(("source_rows", *fields), result, strict=True))
    summary["reconciliation_difference"] = summary["source_rows"] - sum(
        summary[bucket] for bucket in PICKUP_BUCKETS
    )
    return summary


def main() -> None:
    """Print a reproducible summary for the January 2025 baseline."""
    path = Path(__file__).resolve().parents[2] / SOURCE
    with duckdb.connect(":memory:") as connection:
        summary = summarize_validation(validated_trips(connection, path))

    print(f"Source: {SOURCE}")
    print(f"Policy: {POLICY_VERSION} | DuckDB: {duckdb.__version__}")
    print(f"Pickup window: [{WINDOW_START}, {WINDOW_END}) as recorded")
    for name, count in summary.items():
        print(f"{name} | {count:,}")


if __name__ == "__main__":
    main()
