"""Plotly figures for the geographic workspace, drawn only from reconciled results."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import plotly.graph_objects as go

from app.frontend.geography import (
    CategoryFlow,
    CategoryMetric,
    ZoneMetric,
    category_order,
)
from src.pipelines.zone_geojson import polygons_of

TEAL, NAVY, MUTED, RUST = "#087C73", "#14243A", "#8FA3B8", "#A04A2A"
NO_DATA, OUTSIDE = "#E3E9EF", "#F3F6F9"
SEQUENTIAL = [[0, "#EAF5F3"], [0.35, "#8DCBC1"], [0.7, TEAL], [1, "#06403B"]]
# Signed values use a diverging scale centred on zero so negatives stand out.
DIVERGING = [[0, RUST], [0.5, "#F5F2EE"], [1, TEAL]]
GRID = "#E3EAF1"


@dataclass(frozen=True)
class Metric:
    key: str
    title: str
    unit: str
    money: bool


METRICS = {
    "recorded_trips": Metric("recorded_trips", "Recorded trips", "trips", False),
    "signed_fare_total": Metric(
        "signed_fare_total", "Signed recorded fares", "USD", True
    ),
    "average_recorded_fare": Metric(
        "average_recorded_fare", "Average recorded fare", "USD", True
    ),
}


def fmt(value: float | None, money: bool) -> str:
    if value is None:
        return "—"
    if money:
        return f"{'-' if value < 0 else ''}${abs(value):,.2f}"
    return f"{value:,.0f}"


def _base(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        showlegend=False,
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        dragmode=False,
        separators=".,",
        font={"color": NAVY},
        hoverlabel={"bgcolor": "white", "font": {"color": NAVY}},
    )
    return figure


def _value_range(values: Sequence[float]) -> list[float]:
    """Pad the value axis so outside bar labels are never clipped."""
    low, high = min(0.0, *values), max(0.0, *values)
    span = (high - low) or 1.0
    return [low - (0.3 * span if low < 0 else 0), high + 0.3 * span]


def _bounds(features: Iterable[dict[str, Any]]) -> tuple[float, float, float, float]:
    lons, lats = [], []
    for feature in features:
        for polygon in polygons_of(feature["geometry"]):
            for lon, lat in polygon[0]:
                lons.append(lon)
                lats.append(lat)
    return min(lons), min(lats), max(lons), max(lats)


def _view(bounds: tuple[float, float, float, float]) -> tuple[dict[str, float], float]:
    """Centre and Web Mercator zoom that fit the bounds in a ~640 x 460 px frame."""
    west, south, east, north = bounds
    centre = {"lon": (west + east) / 2, "lat": (south + north) / 2}
    lon_span = max(east - west, 0.005)
    lat_span = max(north - south, 0.005) / math.cos(math.radians(centre["lat"]))
    zoom = min(
        math.log2(360 * 640 / (512 * lon_span)), math.log2(360 * 460 / (512 * lat_span))
    )
    return centre, max(8.0, min(13.0, zoom - 0.25))


def zone_map(
    collection: dict[str, Any],
    zones: Sequence[ZoneMetric],
    metric: Metric,
    *,
    in_scope: set[int] | None = None,
    value_title: str | None = None,
) -> go.Figure:
    """Official zones coloured by a metric; each polygon is sent to the browser once.

    Zones outside the borough filter, and zones without an eligible value, are
    drawn in neutral grey. No approximate shapes are ever added.
    """
    values = {
        z.location_id: getattr(z, metric.key)
        for z in zones
        if z.location_id is not None
    }
    details = {z.location_id: z for z in zones if z.location_id is not None}
    coloured, grey, outside = [], [], []
    for feature in collection["features"]:
        location = feature["id"]
        if in_scope is not None and location not in in_scope:
            outside.append(feature)
        elif values.get(location) is None:
            grey.append(feature)
        else:
            coloured.append(feature)
    figure = go.Figure()
    for features, colour, note in (
        (outside, OUTSIDE, "Outside the selected borough"),
        (grey, NO_DATA, "No eligible records in this selection"),
    ):
        if features:
            figure.add_trace(
                go.Choroplethmap(
                    geojson={"type": "FeatureCollection", "features": features},
                    locations=[f["id"] for f in features],
                    z=[0] * len(features),
                    colorscale=[[0, colour], [1, colour]],
                    showscale=False,
                    marker={"line": {"color": "white", "width": 0.6}},
                    customdata=[
                        [f["properties"]["zone"], f["properties"]["borough"]]
                        for f in features
                    ],
                    hovertemplate=(
                        "<b>%{customdata[0]} (%{location})</b><br>%{customdata[1]}"
                        f"<br>{note}<extra></extra>"
                    ),
                )
            )
    if coloured:
        ids = [f["id"] for f in coloured]
        z = [values[i] for i in ids]
        signed = min(z) < 0
        money = ":$,.2f" if metric.money else ":,.0f"
        figure.add_trace(
            go.Choroplethmap(
                geojson={"type": "FeatureCollection", "features": coloured},
                locations=ids,
                z=z,
                zmid=0 if signed else None,
                zmin=None if signed else 0,
                colorscale=DIVERGING if signed else SEQUENTIAL,
                marker={"line": {"color": "white", "width": 0.6}},
                colorbar={
                    "title": {"text": value_title or metric.title, "side": "right"},
                    "thickness": 12,
                    "len": 0.75,
                    "tickformat": "$,.0f" if metric.money else "~s",
                    "outlinewidth": 0,
                },
                customdata=[
                    [
                        f["properties"]["zone"],
                        f["properties"]["borough"],
                        details[f["id"]].recorded_trips,
                        details[f["id"]].fare_eligible_trips,
                    ]
                    for f in coloured
                ],
                hovertemplate=(
                    "<b>%{customdata[0]} (%{location})</b><br>%{customdata[1]}"
                    f"<br>{value_title or metric.title}: %{{z{money}}}"
                    # Count metrics already show the trip count as the value itself.
                    + (
                        "<br>Recorded trips: %{customdata[2]:,}"
                        "<br>Fare-eligible records: %{customdata[3]:,}"
                        if metric.money
                        else ""
                    )
                    + "<extra></extra>"
                ),
            )
        )
    centre, zoom = _view(_bounds(coloured or grey or outside))
    figure.update_layout(map={"style": "white-bg", "center": centre, "zoom": zoom})
    return _base(figure, 470)


def ranking_bars(
    zones: Sequence[ZoneMetric], metric: Metric, *, value_title: str | None = None
) -> go.Figure:
    """Horizontal bars in rank order, longest at the top, signed values kept."""
    labels = [z.label for z in zones][::-1]
    values = [getattr(z, metric.key) for z in zones][::-1]
    money = ":$,.2f" if metric.money else ":,.0f"
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=[RUST if v < 0 else TEAL for v in values],
            text=[fmt(v, metric.money) for v in values],
            # Long bars hold their label inside; short bars place it outside.
            # This keeps every value visible at phone width.
            textposition="auto",
            insidetextanchor="end",
            insidetextfont={"color": "white"},
            outsidetextfont={"color": NAVY},
            cliponaxis=False,
            customdata=[
                [z.category, z.recorded_trips, z.fare_eligible_trips] for z in zones
            ][::-1],
            hovertemplate=(
                f"<b>%{{y}}</b><br>%{{customdata[0]}}<br>{value_title or metric.title}: %{{x{money}}}"
                "<br>Recorded trips: %{customdata[1]:,}"
                + (
                    "<br>Fare-eligible records: %{customdata[2]:,}"
                    if metric.money
                    else ""
                )
                + "<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(
        title_text=value_title or f"{metric.title} ({metric.unit})",
        tickformat="$,.0f" if metric.money else "~s",
        gridcolor=GRID,
        fixedrange=True,
        zeroline=True,
        zerolinecolor=MUTED,
        range=_value_range(values),
    )
    figure.update_yaxes(fixedrange=True, automargin=True, tickfont={"size": 12})
    return _base(figure, max(220, 34 * len(zones) + 70))


def category_bars(
    categories: Sequence[CategoryMetric], metric: Metric, selected: str | None
) -> go.Figure:
    """Compare boroughs and TLC special categories; the selection is highlighted."""
    rows = [c for c in categories if getattr(c, metric.key) is not None][::-1]
    values = [getattr(c, metric.key) for c in rows]
    money = ":$,.2f" if metric.money else ":,.0f"
    colours = [
        RUST if v < 0 else (TEAL if selected in (None, c.category) else MUTED)
        for c, v in zip(rows, values, strict=True)
    ]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=[c.category for c in rows],
            orientation="h",
            marker_color=colours,
            text=[fmt(v, metric.money) for v in values],
            # Long bars hold their label inside; short bars place it outside.
            # This keeps every value visible at phone width.
            textposition="auto",
            insidetextanchor="end",
            insidetextfont={"color": "white"},
            outsidetextfont={"color": NAVY},
            cliponaxis=False,
            customdata=[
                [
                    c.trip_share,
                    c.recorded_trips,
                    c.fare_eligible_trips,
                    c.zones_with_trips,
                ]
                for c in rows
            ],
            hovertemplate=(
                f"<b>%{{y}}</b><br>{metric.title}: %{{x{money}}}"
                "<br>Recorded trips: %{customdata[1]:,} (%{customdata[0]:.1%} of all)"
                "<br>Fare-eligible records: %{customdata[2]:,}"
                "<br>Pickup zones with trips: %{customdata[3]}<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(
        title_text=f"{metric.title} ({metric.unit})",
        tickformat="$,.0f" if metric.money else "~s",
        gridcolor=GRID,
        fixedrange=True,
        range=_value_range(values),
    )
    figure.update_yaxes(fixedrange=True, automargin=True)
    return _base(figure, max(240, 36 * len(rows) + 70))


SHORT_LABELS = {
    "Staten Island": "Staten Is.",
    "Newark Airport (EWR)": "EWR",
    "Unknown location (TLC)": "Unknown",
    "Outside NYC (TLC)": "Outside NYC",
    "No matching zone ID": "No zone ID",
}


def _share_text(share: float | None) -> str:
    # Whole percentages without the % sign keep nine columns legible at phone
    # width. Cells under 1% stay blank; hover shows the exact share and count.
    if not share or share < 0.01:
        return ""
    return f"{share * 100:.0f}"


def flow_matrix(flows: Sequence[CategoryFlow], selected: str | None) -> go.Figure:
    """Row-normalised pickup-to-drop-off matrix over the observed categories only."""
    pickups = category_order(f.pickup for f in flows)
    if selected is not None:
        pickups = [p for p in pickups if p == selected]
    dropoffs = category_order(f.dropoff for f in flows)
    counts = {(f.pickup, f.dropoff): f.recorded_trips for f in flows}
    totals = {p: sum(counts.get((p, d), 0) for d in dropoffs) for p in pickups}
    shares = [
        [counts.get((p, d), 0) / totals[p] if totals[p] else None for d in dropoffs]
        for p in pickups
    ]
    figure = go.Figure(
        go.Heatmap(
            z=shares,
            x=[SHORT_LABELS.get(d, d) for d in dropoffs],
            y=[SHORT_LABELS.get(p, p) for p in pickups],
            zmin=0,
            zmax=1,
            colorscale=SEQUENTIAL,
            xgap=2,
            ygap=2,
            text=[[_share_text(s) for s in row] for row in shares],
            texttemplate="%{text}",
            textfont={"size": 11},
            customdata=[
                [[counts.get((p, d), 0), p, d] for d in dropoffs] for p in pickups
            ],
            hovertemplate=(
                "Pickup: <b>%{customdata[1]}</b><br>Drop-off: <b>%{customdata[2]}</b><br>"
                "%{customdata[0]:,} recorded trips<br>%{z:.1%} of this pickup row"
                "<extra></extra>"
            ),
            # Every cell is labelled, so a colour bar would only take width.
            showscale=False,
        )
    )
    figure.update_xaxes(
        title_text="Drop-off category", tickangle=-40, fixedrange=True, automargin=True
    )
    figure.update_yaxes(
        title_text=None,  # the caption names the rows to save width on phones
        autorange="reversed",
        fixedrange=True,
        automargin=True,
    )
    return _base(figure, max(240, 46 * len(pickups) + 170))
