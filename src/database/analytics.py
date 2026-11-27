"""Execute the project's approved parameterised reporting queries."""

import argparse
import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row

from src.pipelines.monthly_pipeline import reporting_window

QUERY_DIR = Path(__file__).with_name("queries")
QUERIES = (
    "kpi_summary",
    "daily_trips",
    "hourly_trips",
    "weekday_trips",
    "top_pickup_zones",
    "zone_flows",
    "signed_fares_by_zone",
    "average_trip_distance",
    "average_trip_duration",
    "passenger_distribution",
    "tips_by_payment",
    "zone_reference",
    "borough_flows",
    "zone_pair_flows",
    "batch_quality",
    "batch_row_counts",
)


@dataclass(frozen=True)
class ReportingPeriod:
    """Select a source batch and an optional half-open recorded pickup interval."""

    source_month: date
    start: datetime | None = None
    end: datetime | None = None

    def __post_init__(self) -> None:
        if type(self.source_month) is not date or self.source_month.day != 1:
            raise ValueError(
                "source_month must be a date on the first day of the month."
            )
        month_start, month_end = reporting_window(self.source_month.isoformat()[:7])
        start = (
            self.start
            if self.start is not None
            else datetime.combine(month_start, datetime.min.time())
        )
        end = (
            self.end
            if self.end is not None
            else datetime.combine(month_end, datetime.min.time())
        )
        if any(
            not isinstance(value, datetime) or value.tzinfo is not None
            for value in (start, end)
        ):
            raise ValueError("Pickup bounds must be datetimes without a timezone.")
        if start >= end:
            raise ValueError("Pickup start must precede the exclusive end.")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)


def run_query(
    connection: psycopg.Connection,
    query: str,
    period: ReportingPeriod,
    *,
    pickup_zone: int | None = None,
    pickup_borough: str | None = None,
    limit: int = 20,
    timeout_ms: int = 30_000,
    explain: bool = False,
) -> list[dict[str, Any]]:
    """Return structured query results or a read-only EXPLAIN ANALYZE plan."""
    if query not in QUERIES:
        raise ValueError(f"Unknown reporting query: {query}.")
    if pickup_zone is not None and (
        type(pickup_zone) is not int or not -(2**31) <= pickup_zone < 2**31
    ):
        raise ValueError("pickup_zone must be a PostgreSQL integer or omitted.")
    # The label is always bound as a value; this check only rejects malformed input.
    if pickup_borough is not None and (
        type(pickup_borough) is not str
        or not 1 <= len(pickup_borough) <= 64
        or not pickup_borough.isprintable()
    ):
        raise ValueError("pickup_borough must be a short printable label or omitted.")
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("limit must be an integer between 1 and 1000.")
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= 120_000:
        raise ValueError("timeout_ms must be an integer between 1 and 120000.")
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise ValueError(
            "Use an idle connection for a read-only reporting transaction."
        )

    statement = (QUERY_DIR / "scope.sql").read_text(encoding="utf-8") + (
        QUERY_DIR / f"{query}.sql"
    ).read_text(encoding="utf-8")
    if explain:
        statement = "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + statement
    parameters = {
        "source_month": period.source_month,
        "start": period.start,
        "end": period.end,
        "pickup_zone": pickup_zone,
        "pickup_borough": pickup_borough,
        "limit": limit,
    }
    with connection.transaction():
        connection.execute("SET TRANSACTION READ ONLY")
        connection.execute(
            "SELECT set_config('statement_timeout', %s, true), "
            "set_config('lock_timeout', %s, true)",
            (f"{timeout_ms}ms", f"{min(timeout_ms, 3000)}ms"),
        )
        with connection.cursor(row_factory=dict_row) as cursor:
            return cursor.execute(statement, parameters).fetchall()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, help="Target PostgreSQL database")
    parser.add_argument("--query", required=True, choices=QUERIES)
    parser.add_argument(
        "--source-month", required=True, help="Assigned month in YYYY-MM"
    )
    parser.add_argument(
        "--start", type=datetime.fromisoformat, help="Inclusive pickup bound"
    )
    parser.add_argument(
        "--end", type=datetime.fromisoformat, help="Exclusive pickup bound"
    )
    parser.add_argument("--pickup-zone", type=int)
    parser.add_argument(
        "--pickup-borough", help="Official borough label for zone_pair_flows"
    )
    parser.add_argument("--limit", type=int, default=20, help="Ranking result limit")
    parser.add_argument("--timeout-ms", type=int, default=30_000)
    parser.add_argument(
        "--explain", action="store_true", help="Return the executed query plan"
    )
    args = parser.parse_args()

    try:
        month, _ = reporting_window(args.source_month)
        period = ReportingPeriod(month, args.start, args.end)
        with psycopg.connect(dbname=args.database, connect_timeout=3) as connection:
            results = run_query(
                connection,
                args.query,
                period,
                pickup_zone=args.pickup_zone,
                pickup_borough=args.pickup_borough,
                limit=args.limit,
                timeout_ms=args.timeout_ms,
                explain=args.explain,
            )
    except psycopg.Error as exc:
        parser.exit(
            1,
            f"Reporting query failed ({type(exc).__name__}, SQLSTATE {exc.sqlstate or 'unavailable'}).\n",
        )
    except ValueError as exc:
        parser.exit(1, f"Reporting query failed: {exc}\n")
    print(json.dumps(results, default=str, indent=2))


if __name__ == "__main__":
    main()
