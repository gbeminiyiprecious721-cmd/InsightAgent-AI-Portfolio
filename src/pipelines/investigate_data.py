"""Report quality flags in the January 2025 NYC Yellow Taxi Parquet file."""

from pathlib import Path

import duckdb

SOURCE = Path("data/raw/yellow_tripdata_2025-01.parquet")


def pickup_window(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> tuple[int, int, int, int, int]:
    """Return total, pre-January, January, post-January, and null counts."""
    # A half-open interval includes all of January, down to fractional seconds.
    return connection.execute(
        """
        SELECT count(*),
               count_if(tpep_pickup_datetime < TIMESTAMP '2025-01-01 00:00:00'),
               count_if(tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
                    AND tpep_pickup_datetime < TIMESTAMP '2025-02-01 00:00:00'),
               count_if(tpep_pickup_datetime >= TIMESTAMP '2025-02-01 00:00:00'),
               count(*) - count(tpep_pickup_datetime)
        FROM read_parquet(?)
        """,
        [str(path)],
    ).fetchall()[0]


def negative_fares_by_payment(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> list[tuple[int | None, int]]:
    """Return negative fare counts by recorded payment code, including nulls."""
    return connection.execute(
        """
        SELECT payment_type, count(*)
        FROM read_parquet(?)
        WHERE fare_amount < 0
        GROUP BY payment_type
        ORDER BY payment_type NULLS LAST
        """,
        [str(path)],
    ).fetchall()


def distance_summary(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> tuple[int, int, int, int, int, int]:
    """Return trip counts and positive fare counts for each distance group."""
    # DuckDB sorts NaN above finite numbers, so require a finite positive fare.
    return connection.execute(
        """
        SELECT count(*) FILTER (WHERE trip_distance = 0),
               count(*) FILTER (WHERE trip_distance = 0 AND positive_fare),
               count(*) FILTER (WHERE trip_distance < 0),
               count(*) FILTER (WHERE trip_distance < 0 AND positive_fare),
               count(*),
               count(*) FILTER (WHERE positive_fare)
        FROM (
            SELECT trip_distance,
                   isfinite(fare_amount) AND fare_amount > 0 AS positive_fare
            FROM read_parquet(?)
            WHERE trip_distance <= 0
        ) AS flagged_trips
        """,
        [str(path)],
    ).fetchall()[0]


def main() -> None:
    """Read the local source and print aggregate counts."""
    path = Path(__file__).resolve().parents[2] / SOURCE
    # The connection is in memory and the source file is only read by SELECT.
    with duckdb.connect(":memory:") as connection:
        total, before, within, after, missing = pickup_window(connection, path)
        fares = negative_fares_by_payment(connection, path)
        zero, zero_paid, negative, negative_paid, nonpositive, paid = distance_summary(
            connection, path
        )

    print(f"Source: {SOURCE}")
    print("\nPickup window | Trips")
    print(f"Before January 2025 | {before:,}")
    print(f"Within January 2025 | {within:,}")
    print(f"After January 2025 | {after:,}")
    print(f"Missing pickup timestamp | {missing:,}")
    print(f"Total | {total:,}")

    print("\nPayment type | Negative-fare trips")
    for payment_type, count in fares:
        label = "NULL" if payment_type is None else str(payment_type)
        print(f"{label} | {count:,}")
    print(f"Total | {sum(count for _, count in fares):,}")

    print("\nDistance | Trips | Trips with finite positive fare_amount")
    print(f"Zero | {zero:,} | {zero_paid:,}")
    print(f"Negative | {negative:,} | {negative_paid:,}")
    print(f"Nonpositive total | {nonpositive:,} | {paid:,}")


if __name__ == "__main__":
    main()
