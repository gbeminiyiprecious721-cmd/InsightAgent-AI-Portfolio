"""Reconcile pickup-zone, borough and flow results for the geographic workspace.

All inputs are rows from the approved named queries. Nothing here reads trip
facts directly; it only combines complete, bounded aggregates and checks that
they agree with the KPI summary before anything is drawn.
"""

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

# Official TLC borough labels. EWR, Unknown and N/A are lookup values, not boroughs.
NYC_BOROUGHS = ("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island")
SPECIAL_CATEGORIES = {
    "EWR": "Newark Airport (EWR)",
    "Unknown": "Unknown location (TLC)",
    "N/A": "Outside NYC (TLC)",
}
NO_ZONE = "No matching zone ID"
COMPLETE_LIMIT = (
    1000  # larger than the 265 official IDs plus NULL, so results are complete
)
FLOAT_TOLERANCE = {"rel_tol": 1e-9, "abs_tol": 1e-4}


@dataclass(frozen=True)
class ZoneInfo:
    location_id: int
    zone: str
    borough: str
    service_zone: str


@dataclass(frozen=True)
class ZoneMetric:
    location_id: int | None
    label: str
    category: str
    recorded_trips: int
    fare_eligible_trips: int
    signed_fare_total: float | None
    average_recorded_fare: float | None


@dataclass(frozen=True)
class CategoryMetric:
    category: str
    is_nyc_borough: bool
    zones_with_trips: int
    recorded_trips: int
    trip_share: float
    fare_eligible_trips: int
    signed_fare_total: float | None

    @property
    def average_recorded_fare(self) -> float | None:
        """Total over fare-eligible records, never an average of zone averages."""
        if not self.fare_eligible_trips or self.signed_fare_total is None:
            return None
        return self.signed_fare_total / self.fare_eligible_trips


@dataclass(frozen=True)
class CategoryFlow:
    pickup: str
    dropoff: str
    recorded_trips: int


@dataclass(frozen=True)
class ZonePair:
    pickup_id: int | None
    pickup: str
    pickup_category: str
    dropoff_id: int | None
    dropoff: str
    dropoff_category: str
    recorded_trips: int


@dataclass(frozen=True)
class GeoSnapshot:
    recorded_trips: int
    fare_eligible_trips: int
    signed_fare_total: float | None
    zones: tuple[ZoneMetric, ...]
    categories: tuple[CategoryMetric, ...]
    flows: tuple[CategoryFlow, ...]
    top_pairs: tuple[ZonePair, ...]
    destinations: tuple[ZoneMetric, ...] | None


def category_of(borough: str | None) -> str:
    """Map an official borough label to its display category."""
    if borough is None:
        return NO_ZONE
    if borough in NYC_BOROUGHS:
        return borough
    # Unexpected official labels stay visible verbatim rather than being merged.
    return SPECIAL_CATEGORIES.get(borough, borough)


def category_order(categories: Iterable[str]) -> list[str]:
    """Order observed categories: NYC boroughs, then TLC special values, then no ID."""
    rank = {name: index for index, name in enumerate(NYC_BOROUGHS)}
    rank |= {
        name: len(NYC_BOROUGHS) + index
        for index, name in enumerate(SPECIAL_CATEGORIES.values())
    }
    rank[NO_ZONE] = len(rank) + 1
    return sorted(set(categories), key=lambda name: (rank.get(name, len(rank)), name))


def parse_reference(rows: list[dict[str, Any]]) -> dict[int, ZoneInfo]:
    """Validate the zone reference rows returned by the reader."""
    zones = {}
    for row in rows:
        location = row["location_id"]
        if type(location) is not int or location in zones:
            raise ValueError("Zone reference IDs must be unique integers.")
        zones[location] = ZoneInfo(
            location, row["zone_name"], row["borough"], row["service_zone"]
        )
    if not zones or len(rows) >= COMPLETE_LIMIT:
        raise ValueError("The zone reference is empty or truncated.")
    return zones


def zone_label(location: int | None, reference: Mapping[int, ZoneInfo]) -> str:
    if location is None:
        return "Missing zone ID"
    if location not in reference:
        return f"Unmatched zone ID {location}"
    zone = reference[location].zone
    if zone == "N/A":
        # TLC uses N/A as the zone name for its Unknown location (ID 264).
        return f"Unknown location, TLC N/A ({location})"
    return f"{zone} ({location})"


def _category_for(location: int | None, reference: Mapping[int, ZoneInfo]) -> str:
    info = reference.get(location) if location is not None else None
    return category_of(info.borough if info else None)


def _complete(rows: list[dict[str, Any]], name: str) -> None:
    if len(rows) >= COMPLETE_LIMIT:
        raise ValueError(f"The {name} result may be truncated.")


def build_zones(
    trip_rows: list[dict[str, Any]],
    fare_rows: list[dict[str, Any]],
    reference: Mapping[int, ZoneInfo],
) -> tuple[ZoneMetric, ...]:
    """Merge complete trip-volume and fare-eligible rankings by pickup zone ID."""
    _complete(trip_rows, "pickup-zone ranking")
    _complete(fare_rows, "pickup-zone fare")
    trips = {row["pickup_zone_id"]: row["recorded_trips"] for row in trip_rows}
    fares = {row["pickup_zone_id"]: row for row in fare_rows}
    if len(trips) != len(trip_rows) or len(fares) != len(fare_rows):
        raise ValueError("Duplicate pickup zones in a ranking.")
    zones = []
    for location in trips.keys() | fares.keys():
        fare = fares.get(location, {})
        zones.append(
            ZoneMetric(
                location,
                zone_label(location, reference),
                _category_for(location, reference),
                trips.get(location, 0),
                fare.get("fare_eligible_trips", 0),
                fare.get("signed_fare_total"),
                fare.get("average_recorded_fare"),
            )
        )
    zones.sort(
        key=lambda zone: (
            -zone.recorded_trips,
            zone.location_id is None,
            zone.location_id or 0,
        )
    )
    return tuple(zones)


def build_categories(
    zones: Iterable[ZoneMetric], recorded_trips: int
) -> tuple[CategoryMetric, ...]:
    """Sum complete zone results by category; shares use all selected recorded trips."""
    grouped: dict[str, list[ZoneMetric]] = defaultdict(list)
    for zone in zones:
        grouped[zone.category].append(zone)
    result = []
    for category in category_order(grouped):
        members = grouped[category]
        fare_values = [
            z.signed_fare_total for z in members if z.signed_fare_total is not None
        ]
        trips = sum(z.recorded_trips for z in members)
        result.append(
            CategoryMetric(
                category,
                category in NYC_BOROUGHS,
                sum(1 for z in members if z.recorded_trips),
                trips,
                trips / recorded_trips if recorded_trips else 0.0,
                sum(z.fare_eligible_trips for z in members),
                math.fsum(fare_values) if fare_values else None,
            )
        )
    return tuple(result)


def build_flows(rows: list[dict[str, Any]]) -> tuple[CategoryFlow, ...]:
    """Convert borough flow rows into display categories without merging groups."""
    _complete(rows, "borough flow")
    keys = [(row["pickup_borough"], row["dropoff_borough"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate borough flow groups.")
    return tuple(
        CategoryFlow(
            category_of(row["pickup_borough"]),
            category_of(row["dropoff_borough"]),
            row["recorded_trips"],
        )
        for row in rows
    )


def build_pairs(
    rows: list[dict[str, Any]], reference: Mapping[int, ZoneInfo]
) -> tuple[ZonePair, ...]:
    return tuple(
        ZonePair(
            row["pickup_zone_id"],
            zone_label(row["pickup_zone_id"], reference),
            _category_for(row["pickup_zone_id"], reference),
            row["dropoff_zone_id"],
            zone_label(row["dropoff_zone_id"], reference),
            _category_for(row["dropoff_zone_id"], reference),
            row["recorded_trips"],
        )
        for row in rows
    )


def build_destinations(
    rows: list[dict[str, Any]], reference: Mapping[int, ZoneInfo]
) -> tuple[ZoneMetric, ...]:
    """Drop-off zones for one pickup zone, from a complete zone_flows result."""
    _complete(rows, "destination")
    return tuple(
        ZoneMetric(
            row["dropoff_zone_id"],
            zone_label(row["dropoff_zone_id"], reference),
            _category_for(row["dropoff_zone_id"], reference),
            row["recorded_trips"],
            0,
            None,
            None,
        )
        for row in rows
    )


def build_snapshot(
    summary: Mapping[str, Any],
    trip_rows: list[dict[str, Any]],
    fare_rows: list[dict[str, Any]],
    flow_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    reference: Mapping[int, ZoneInfo],
    *,
    pickup_borough: str | None = None,
    destination_rows: list[dict[str, Any]] | None = None,
    focus_zone: int | None = None,
) -> GeoSnapshot:
    """Combine and cross-check every geographic result for one filter selection."""
    total = summary["recorded_trips"]
    zones = build_zones(trip_rows, fare_rows, reference)
    if sum(zone.recorded_trips for zone in zones) != total:
        raise ValueError("Pickup-zone trips do not reconcile with the KPI total.")
    if (
        sum(zone.fare_eligible_trips for zone in zones)
        != summary["fare_eligible_trips"]
    ):
        raise ValueError("Fare-eligible zone counts do not reconcile.")
    fare_values = [
        z.signed_fare_total for z in zones if z.signed_fare_total is not None
    ]
    kpi_fares = summary["signed_fare_total"]
    if (kpi_fares is None) != (not fare_values) or (
        kpi_fares is not None
        and not math.isclose(math.fsum(fare_values), kpi_fares, **FLOAT_TOLERANCE)
    ):
        raise ValueError("Signed zone fares do not reconcile with the KPI total.")

    categories = build_categories(zones, total)
    flows = build_flows(flow_rows)
    if sum(flow.recorded_trips for flow in flows) != total:
        raise ValueError("Borough flows do not reconcile with the KPI total.")
    pickup_side: dict[str, int] = defaultdict(int)
    for flow in flows:
        pickup_side[flow.pickup] += flow.recorded_trips
    if any(pickup_side[c.category] != c.recorded_trips for c in categories):
        raise ValueError("Borough flows disagree with pickup-zone totals.")

    pairs = build_pairs(pair_rows, reference)
    if pickup_borough is not None and any(
        pair.pickup_category != category_of(pickup_borough) for pair in pairs
    ):
        raise ValueError("A zone pair lies outside the selected pickup borough.")

    destinations = None
    if focus_zone is not None:
        destinations = build_destinations(destination_rows or [], reference)
        expected = next(
            (zone.recorded_trips for zone in zones if zone.location_id == focus_zone), 0
        )
        if sum(zone.recorded_trips for zone in destinations) != expected:
            raise ValueError("Destination trips do not reconcile with the pickup zone.")
    return GeoSnapshot(
        total,
        summary["fare_eligible_trips"],
        kpi_fares,
        zones,
        categories,
        flows,
        pairs,
        destinations,
    )


def zones_in(zones: Iterable[ZoneMetric], category: str | None) -> list[ZoneMetric]:
    """Restrict complete zone results to one category; None keeps all."""
    return [zone for zone in zones if category is None or zone.category == category]


def rank_zones(
    zones: Iterable[ZoneMetric], metric: str, top_n: int, *, min_fare_trips: int
) -> tuple[list[ZoneMetric], int]:
    """Return the top-N zones for a metric and how many lacked enough fare records."""
    candidates = list(zones)
    excluded = 0
    if metric == "recorded_trips":
        candidates = [z for z in candidates if z.recorded_trips]
    elif metric == "signed_fare_total":
        candidates = [z for z in candidates if z.signed_fare_total is not None]
    else:
        eligible = [z for z in candidates if z.fare_eligible_trips >= min_fare_trips]
        excluded = sum(
            1 for z in candidates if 0 < z.fare_eligible_trips < min_fare_trips
        )
        candidates = [z for z in eligible if z.average_recorded_fare is not None]
    candidates.sort(
        key=lambda z: (
            -(getattr(z, metric) or 0),
            z.location_id is None,
            z.location_id or 0,
        )
    )
    return candidates[:top_n], excluded


def mapped_coverage(
    zones: Iterable[ZoneMetric], mapped_ids: set[int]
) -> tuple[int, int, dict[str, int]]:
    """Split recorded trips into mapped and unmapped totals, with unmapped reasons."""
    mapped = 0
    unmapped: dict[str, int] = defaultdict(int)
    for zone in zones:
        if zone.location_id in mapped_ids:
            mapped += zone.recorded_trips
        elif zone.recorded_trips:
            unmapped[zone.label] += zone.recorded_trips
    return mapped, sum(unmapped.values()), dict(unmapped)
