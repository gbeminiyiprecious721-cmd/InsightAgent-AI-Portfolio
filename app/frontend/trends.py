"""Calendar alignment for the approved, sparse trip-volume query results."""

from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from src.database.analytics import ReportingPeriod


@dataclass(frozen=True)
class Weekday:
    iso_day: int
    trips: int
    date_count: int

    @property
    def average(self) -> float | None:
        return self.trips / self.date_count if self.date_count else None


@dataclass(frozen=True)
class Trends:
    daily: tuple[tuple[date, int], ...]
    hourly: tuple[int, ...]
    weekdays: tuple[Weekday, ...]


def _counts(
    rows: list[dict[str, Any]], field: str, buckets: tuple, recorded_trips: int
) -> dict:
    values = {row[field]: row["recorded_trips"] for row in rows}
    if (
        len(values) != len(rows)
        or not values.keys() <= set(buckets)
        or any(type(count) is not int or count < 0 for count in values.values())
        or sum(values.values()) != recorded_trips
    ):
        raise ValueError("Trip trend counts do not reconcile.")
    return values


def build_trends(
    period: ReportingPeriod,
    recorded_trips: int,
    daily_rows: list[dict[str, Any]],
    hourly_rows: list[dict[str, Any]],
    weekday_rows: list[dict[str, Any]],
) -> Trends:
    """Fill missing buckets for a known reporting window, without altering source rows."""
    assert period.start is not None and period.end is not None
    first = period.start.date()
    last = (period.end - timedelta(microseconds=1)).date()
    days = tuple(
        first + timedelta(days=offset) for offset in range((last - first).days + 1)
    )
    hours, weekdays = tuple(range(24)), tuple(range(1, 8))
    daily = _counts(daily_rows, "pickup_date", days, recorded_trips)
    hourly = _counts(hourly_rows, "pickup_hour", hours, recorded_trips)
    weekday = _counts(weekday_rows, "iso_weekday", weekdays, recorded_trips)
    date_counts = Counter(day.isoweekday() for day in days)
    daily_weekday = Counter()
    for day, count in daily.items():
        daily_weekday[day.isoweekday()] += count
    if any(weekday.get(day, 0) != daily_weekday[day] for day in weekdays):
        raise ValueError("Daily and weekday counts do not reconcile.")
    return Trends(
        tuple((day, daily.get(day, 0)) for day in days),
        tuple(hourly.get(hour, 0) for hour in hours),
        tuple(Weekday(day, weekday.get(day, 0), date_counts[day]) for day in weekdays),
    )
