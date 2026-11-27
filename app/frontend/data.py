"""Read dashboard data through the existing parameterised analytics API."""

import math
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import psycopg

from app.frontend import geography, quality
from app.frontend.config import DATABASE, READER, ReaderSettings
from app.frontend.trends import Trends, build_trends
from src.database.analytics import ReportingPeriod, run_query

SOURCE_MONTH = date(2025, 1, 1)
TIMEOUT_MS = 5000
# Independent full-month scans run side by side; each uses its own reader connection.
MAX_PARALLEL_QUERIES = 6


class DashboardDataError(RuntimeError):
    """Safe error for a failed reader connection or reporting query."""


@dataclass(frozen=True)
class Overview:
    trips: int
    signed_fares: float | None
    signed_tips: float | None


@dataclass(frozen=True)
class DashboardSnapshot:
    overview: Overview
    trends: Trends


@contextmanager
def _reader(settings: ReaderSettings) -> Iterator[psycopg.Connection]:
    try:
        with psycopg.connect(
            host=settings.socket,
            port=settings.port,
            user=READER,
            dbname=DATABASE,
            passfile=str(settings.passfile),
            require_auth="scram-sha-256",
            connect_timeout=3,
        ) as connection:
            yield connection
    except psycopg.Error:
        raise DashboardDataError(
            "The reporting database is temporarily unavailable."
        ) from None


Job = tuple[str, ReportingPeriod, Mapping[str, Any]]


def _run_one(settings: ReaderSettings, job: Job) -> list[dict[str, Any]]:
    query, period, options = job
    with _reader(settings) as connection:
        return run_query(connection, query, period, **options)


def run_parallel(
    settings: ReaderSettings, jobs: Mapping[str, Job]
) -> dict[str, list[dict[str, Any]]]:
    """Run independent named queries concurrently, one reader connection each.

    Each query keeps its own read-only transaction and statement timeout, exactly
    as when run one after another. If any query fails, no partial result is
    returned: the caller receives one safe DashboardDataError.
    """
    if not jobs:
        return {}
    workers = min(len(jobs), MAX_PARALLEL_QUERIES)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="reader") as pool:
        futures = {
            name: pool.submit(_run_one, settings, job) for name, job in jobs.items()
        }
        try:
            return {name: future.result() for name, future in futures.items()}
        except DashboardDataError:
            for future in futures.values():
                future.cancel()
            raise


def pickup_period(
    source_month: date, dates: tuple[date, ...]
) -> ReportingPeriod | None:
    """Translate the inclusive UI date range into the analytics API's half-open range."""
    if len(dates) != 2 or dates[0] > dates[1]:
        return None
    start, end = dates
    source = ReportingPeriod(source_month)
    assert source.end is not None
    if start < source_month or end >= source.end.date():
        return None
    return ReportingPeriod(
        source_month,
        datetime.combine(start, datetime.min.time()),
        datetime.combine(end + timedelta(days=1), datetime.min.time()),
    )


def load_zones(settings: ReaderSettings, period: ReportingPeriod) -> dict[int, str]:
    """Offer zones recorded in the source month using the approved ranking query."""
    with _reader(settings) as connection:
        rows = run_query(
            connection, "top_pickup_zones", period, limit=1000, timeout_ms=TIMEOUT_MS
        )

    return {
        row["pickup_zone_id"]: row["pickup_zone_name"]
        or f"Location {row['pickup_zone_id']}"
        for row in rows
        if row["pickup_zone_id"] is not None
    }


def load_dashboard(
    settings: ReaderSettings, period: ReportingPeriod, pickup_zone: int | None
) -> DashboardSnapshot | None:
    """Read and reconcile all KPIs and trends for the same date and zone selection."""
    source = ReportingPeriod(period.source_month)
    if period.start < source.start or period.end > source.end:
        raise DashboardDataError("Select pickup dates within the source month.")
    options = {"pickup_zone": pickup_zone, "timeout_ms": TIMEOUT_MS}
    # The KPI query runs first so an empty selection issues no further queries.
    summary = _run_one(settings, ("kpi_summary", period, options))
    if not summary:
        return None
    totals = summary[0]
    if not totals["recorded_trips"]:
        return None
    results = run_parallel(
        settings,
        {
            name: (name, period, options)
            for name in (
                "tips_by_payment",
                "daily_trips",
                "hourly_trips",
                "weekday_trips",
            )
        },
    )
    tips, daily, hourly, weekday = (
        results[name]
        for name in ("tips_by_payment", "daily_trips", "hourly_trips", "weekday_trips")
    )
    try:
        trends = build_trends(period, totals["recorded_trips"], daily, hourly, weekday)
    except ValueError:
        raise DashboardDataError(
            "The reporting totals do not reconcile. Retry the same filters."
        ) from None
    values = [
        group["signed_recorded_tip_total"]
        for group in tips
        if group["signed_recorded_tip_total"] is not None
    ]
    return DashboardSnapshot(
        Overview(
            totals["recorded_trips"],
            totals["signed_fare_total"],
            math.fsum(values) if values else None,
        ),
        trends,
    )


def load_zone_reference(
    settings: ReaderSettings, period: ReportingPeriod
) -> dict[int, geography.ZoneInfo]:
    """Read the official zone labels, including borough, through the reader view."""
    with _reader(settings) as connection:
        rows = run_query(
            connection,
            "zone_reference",
            period,
            limit=geography.COMPLETE_LIMIT,
            timeout_ms=TIMEOUT_MS,
        )
    try:
        return geography.parse_reference(rows)
    except ValueError:
        raise DashboardDataError("The zone reference could not be verified.") from None


def load_geography(
    settings: ReaderSettings,
    period: ReportingPeriod,
    reference: dict[int, geography.ZoneInfo],
    *,
    pickup_borough: str | None,
    focus_zone: int | None,
    top_n: int,
) -> geography.GeoSnapshot | None:
    """Read and reconcile every geographic aggregate for one committed selection."""
    source = ReportingPeriod(period.source_month)
    if period.start < source.start or period.end > source.end:
        raise DashboardDataError("Select pickup dates within the source month.")
    complete = {"limit": geography.COMPLETE_LIMIT, "timeout_ms": TIMEOUT_MS}
    summary = _run_one(settings, ("kpi_summary", period, {"timeout_ms": TIMEOUT_MS}))
    if not summary or not summary[0]["recorded_trips"]:
        return None
    jobs: dict[str, Job] = {
        "top_pickup_zones": ("top_pickup_zones", period, complete),
        "signed_fares_by_zone": ("signed_fares_by_zone", period, complete),
        "borough_flows": ("borough_flows", period, complete),
        "zone_pair_flows": (
            "zone_pair_flows",
            period,
            {
                "pickup_borough": pickup_borough,
                "limit": top_n,
                "timeout_ms": TIMEOUT_MS,
            },
        ),
    }
    if focus_zone is not None:
        jobs["zone_flows"] = (
            "zone_flows",
            period,
            {"pickup_zone": focus_zone, **complete},
        )
    results = run_parallel(settings, jobs)
    trips, fares, flows, pairs = (
        results[name]
        for name in (
            "top_pickup_zones",
            "signed_fares_by_zone",
            "borough_flows",
            "zone_pair_flows",
        )
    )
    destinations = results.get("zone_flows")
    try:
        return geography.build_snapshot(
            summary[0],
            trips,
            fares,
            flows,
            pairs,
            reference,
            pickup_borough=pickup_borough,
            destination_rows=destinations,
            focus_zone=focus_zone,
        )
    except ValueError:
        raise DashboardDataError(
            "The geographic totals do not reconcile. Retry the same filters."
        ) from None


def load_batches(settings: ReaderSettings) -> tuple[quality.BatchQuality, ...]:
    """Read every published batch with its lineage and persisted quality report."""
    with _reader(settings) as connection:
        # The query ignores the pickup scope; the period only satisfies the shared API.
        rows = run_query(
            connection,
            "batch_quality",
            ReportingPeriod(SOURCE_MONTH),
            limit=quality.MAX_BATCHES,
            timeout_ms=TIMEOUT_MS,
        )
    try:
        return quality.parse_batches(rows)
    except ValueError:
        raise DashboardDataError("The batch metadata could not be verified.") from None


def load_live_counts(
    settings: ReaderSettings, source_month: date
) -> quality.LiveCounts:
    """Recount every row of one source batch through the reporting view."""
    with _reader(settings) as connection:
        rows = run_query(
            connection,
            "batch_row_counts",
            ReportingPeriod(source_month),
            timeout_ms=TIMEOUT_MS,
        )
    try:
        return quality.parse_live_counts(rows)
    except ValueError:
        raise DashboardDataError(
            "The live batch counts could not be verified."
        ) from None


def load_range_eligibility(
    settings: ReaderSettings, period: ReportingPeriod
) -> tuple[quality.Eligibility, ...] | None:
    """KPI eligibility for recorded pickups inside one pickup-date interval."""
    source = ReportingPeriod(period.source_month)
    if period.start < source.start or period.end > source.end:
        raise DashboardDataError("Select pickup dates within the source month.")
    with _reader(settings) as connection:
        rows = run_query(connection, "kpi_summary", period, timeout_ms=TIMEOUT_MS)
    if len(rows) != 1:
        raise DashboardDataError("The eligibility counts could not be verified.")
    try:
        return quality.range_eligibility(rows[0])
    except ValueError:
        raise DashboardDataError(
            "The eligibility counts could not be verified."
        ) from None
