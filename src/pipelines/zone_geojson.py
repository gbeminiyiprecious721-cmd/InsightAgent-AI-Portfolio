"""Validate taxi-zone polygons and prepared GeoJSON using only the standard library.

The dashboard imports this module to check the prepared map file before drawing it,
so it must not depend on the geographic preparation packages (pyshp and pyproj).
"""

import math
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

Ring = Sequence[Sequence[float]]

# Generous longitude/latitude envelope around the five boroughs and Newark Airport.
# It catches swapped axes or an untransformed planar CRS, not small boundary errors.
NYC_ENVELOPE = (-74.40, 40.40, -73.60, 41.00)


class GeometryError(ValueError):
    """A zone geometry or prepared map file failed validation."""


def signed_area(ring: Ring) -> float:
    """Return the shoelace area; positive means counter-clockwise in x/y order."""
    return 0.5 * math.fsum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in pairwise(ring))


def _orientation(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, c) -> bool:
    return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[
        1
    ] <= max(a[1], b[1])


def _segments_cross(p1, p2, q1, q2) -> bool:
    d1, d2 = _orientation(q1, q2, p1), _orientation(q1, q2, p2)
    d3, d4 = _orientation(p1, p2, q1), _orientation(p1, p2, q2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    return (
        (d1 == 0 and _on_segment(q1, q2, p1))
        or (d2 == 0 and _on_segment(q1, q2, p2))
        or (d3 == 0 and _on_segment(p1, p2, q1))
        or (d4 == 0 and _on_segment(p1, p2, q2))
    )


def ring_self_intersects(ring: Ring) -> bool:
    """Detect crossing or touching non-adjacent edges with an x-sorted sweep."""
    edges = list(pairwise(ring))
    count = len(edges)
    order = sorted(range(count), key=lambda i: min(edges[i][0][0], edges[i][1][0]))
    active: list[int] = []
    for i in order:
        a, b = edges[i]
        left = min(a[0], b[0])
        active = [j for j in active if max(edges[j][0][0], edges[j][1][0]) >= left]
        low, high = min(a[1], b[1]), max(a[1], b[1])
        for j in active:
            # Consecutive edges share a vertex by design, including the closing edge.
            if abs(i - j) == 1 or abs(i - j) == count - 1:
                continue
            c, d = edges[j]
            if max(c[1], d[1]) < low or min(c[1], d[1]) > high:
                continue
            if _segments_cross(a, b, c, d):
                return True
        active.append(i)
    return False


def point_in_ring(point: Sequence[float], ring: Ring) -> bool:
    """Even-odd ray casting test for a point strictly inside a closed ring."""
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in pairwise(ring):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def validate_polygon(rings: Sequence[Ring], *, label: str) -> None:
    """Check closure, finiteness, area, simplicity and hole placement of one polygon."""
    if not rings:
        raise GeometryError(f"{label}: polygon has no rings.")
    for index, ring in enumerate(rings):
        if len(ring) < 4:
            raise GeometryError(f"{label}: ring {index} has fewer than four positions.")
        if any(
            len(position) != 2 or not all(math.isfinite(v) for v in position)
            for position in ring
        ):
            raise GeometryError(f"{label}: ring {index} has invalid coordinates.")
        if tuple(ring[0]) != tuple(ring[-1]):
            raise GeometryError(f"{label}: ring {index} is not closed.")
        if signed_area(ring) == 0:
            raise GeometryError(f"{label}: ring {index} has zero area.")
        if ring_self_intersects(ring):
            raise GeometryError(f"{label}: ring {index} intersects itself.")
    for index, hole in enumerate(rings[1:], start=1):
        if not point_in_ring(hole[0], rings[0]):
            raise GeometryError(f"{label}: hole {index} lies outside its exterior.")


def polygons_of(geometry: Mapping[str, Any]) -> list[list[list[list[float]]]]:
    """Return a GeoJSON Polygon or MultiPolygon as a list of polygons."""
    kind, coordinates = geometry.get("type"), geometry.get("coordinates")
    if kind == "Polygon" and isinstance(coordinates, list):
        return [coordinates]
    if kind == "MultiPolygon" and isinstance(coordinates, list) and coordinates:
        return coordinates
    raise GeometryError("Expected a Polygon or MultiPolygon geometry.")


def validate_collection(
    collection: Mapping[str, Any],
    zone_labels: Mapping[int, tuple[str, str]],
    *,
    envelope: tuple[float, float, float, float] = NYC_ENVELOPE,
) -> set[int]:
    """Validate prepared GeoJSON against the official labels and return mapped IDs.

    ``zone_labels`` maps each official LocationID to its (zone, borough) labels.
    Every feature must carry a known, unique ID with matching labels, valid
    longitude/latitude rings in RFC 7946 orientation, and stay inside the envelope.
    """
    if collection.get("type") != "FeatureCollection" or not isinstance(
        collection.get("features"), list
    ):
        raise GeometryError("Expected a GeoJSON FeatureCollection.")
    west, south, east, north = envelope
    seen: set[int] = set()
    for feature in collection["features"]:
        properties = feature.get("properties") or {}
        location = feature.get("id")
        if type(location) is not int or properties.get("location_id") != location:
            raise GeometryError("Each feature needs a matching integer location ID.")
        if location in seen:
            raise GeometryError(f"Duplicate geometry for zone {location}.")
        if location not in zone_labels:
            raise GeometryError(f"Zone {location} is not in the official lookup.")
        if (properties.get("zone"), properties.get("borough")) != zone_labels[location]:
            raise GeometryError(f"Zone {location} labels differ from the lookup.")
        seen.add(location)
        for polygon in polygons_of(feature.get("geometry") or {}):
            validate_polygon(polygon, label=f"Zone {location}")
            for index, ring in enumerate(polygon):
                # RFC 7946: exterior rings counter-clockwise, holes clockwise.
                if (signed_area(ring) > 0) != (index == 0):
                    raise GeometryError(f"Zone {location}: ring {index} orientation.")
                if any(
                    not (west <= lon <= east and south <= lat <= north)
                    for lon, lat in ring
                ):
                    raise GeometryError(
                        f"Zone {location}: coordinates outside the NYC envelope."
                    )
    if not seen:
        raise GeometryError("The prepared map contains no zone geometry.")
    return seen
