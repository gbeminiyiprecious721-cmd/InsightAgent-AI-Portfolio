"""Filters, cached reads and panels for the Geographic Intelligence workspace."""

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from app.frontend import data, geo_charts, geography
from app.frontend.config import ReaderSettings
from app.frontend.geo_map import MAP_DIR, ZoneMap, load_zone_map
from app.frontend.layout import table_scroll_hint
from src.database.analytics import ReportingPeriod

TOP_N_OPTIONS = (5, 10, 15, 20, 25, 30, 40, 50)
# Average-fare rankings skip zones with too few fare records to compare fairly.
MIN_FARE_RECORDS = 100


@dataclass(frozen=True)
class GeoFilters:
    dates: tuple[date, ...]
    borough: str | None  # official lookup label, for example "Manhattan" or "EWR"
    focus_zone: int | None
    metric: str
    top_n: int


# Caches are process-wide (ADR-011): every session reads the same aggregate data
# through the same restricted reader, so sharing results exposes nothing new.
# Only the endpoint and filter values form cache keys; private settings are excluded.
@st.cache_data(ttl=300, max_entries=4, show_spinner=False)
def _cached_reference(
    endpoint: tuple[str, int], _settings: ReaderSettings, period: ReportingPeriod
) -> dict[int, geography.ZoneInfo]:
    return data.load_zone_reference(_settings, period)


def get_reference(
    settings: ReaderSettings, period: ReportingPeriod
) -> dict[int, geography.ZoneInfo]:
    return _cached_reference((settings.socket, settings.port), settings, period)


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def _cached_geography(
    endpoint: tuple[str, int],
    _settings: ReaderSettings,
    _reference: dict[int, geography.ZoneInfo],
    period: ReportingPeriod,
    borough: str | None,
    focus_zone: int | None,
    top_n: int,
) -> geography.GeoSnapshot | None:
    return data.load_geography(
        _settings,
        period,
        _reference,
        pickup_borough=borough,
        focus_zone=focus_zone,
        top_n=top_n,
    )


def get_geography(
    settings: ReaderSettings,
    reference: dict[int, geography.ZoneInfo],
    period: ReportingPeriod,
    filters: GeoFilters,
) -> geography.GeoSnapshot | None:
    return _cached_geography(
        (settings.socket, settings.port),
        settings,
        reference,
        period,
        filters.borough,
        filters.focus_zone,
        filters.top_n,
    )


@st.cache_resource(max_entries=2, show_spinner=False)
def _cached_map(
    labels: tuple[tuple[int, str, str], ...],
    file_version: int,
    _reference: dict[int, geography.ZoneInfo],
) -> ZoneMap:
    return load_zone_map(_reference)


def get_zone_map(reference: dict[int, geography.ZoneInfo]) -> ZoneMap:
    """Validate once per map file version and label set; raises MapUnavailable."""
    try:
        version = (MAP_DIR / "taxi_zones.geojson").stat().st_mtime_ns
    except OSError:
        version = 0
    labels = tuple(
        (key, info.zone, info.borough) for key, info in sorted(reference.items())
    )
    return _cached_map(labels, version, reference)


def _reset_filters() -> None:
    st.session_state["geo_filter_generation"] = (
        st.session_state.get("geo_filter_generation", 0) + 1
    )


def filters(month: date, reference: dict[int, geography.ZoneInfo]) -> GeoFilters:
    """One form so every panel reflects the same committed selection."""
    bounds = ReportingPeriod(month)
    assert bounds.end is not None
    last_day = bounds.end.date() - timedelta(days=1)
    generation = st.session_state.get("geo_filter_generation", 0)
    labels = {info.borough for info in reference.values()}
    order = geography.category_order(geography.category_of(b) for b in labels)
    boroughs = sorted(labels, key=lambda b: order.index(geography.category_of(b)))
    zones = sorted(reference, key=lambda key: (reference[key].zone.casefold(), key))
    with st.form("geo_filters", border=True):
        first = st.columns([3, 2.2, 3.2], vertical_alignment="bottom")
        dates = first[0].date_input(
            "Pickup dates",
            key=f"geo_dates_{generation}",
            value=(month, last_day),
            min_value=month,
            max_value=last_day,
            format="YYYY-MM-DD",
        )
        borough = first[1].selectbox(
            "Pickup borough",
            [None, *boroughs],
            key=f"geo_borough_{generation}",
            format_func=lambda b: (
                "All locations" if b is None else geography.category_of(b)
            ),
        )
        focus = first[2].selectbox(
            "Focus pickup zone (drop-off analysis)",
            [None, *zones],
            key=f"geo_focus_{generation}",
            format_func=lambda key: (
                "None selected"
                if key is None
                else f"{reference[key].zone} ({key}) · {geography.category_of(reference[key].borough)}"
            ),
        )
        second = st.columns([4.2, 2.6, 1.5, 1.1], vertical_alignment="bottom")
        metric = second[0].radio(
            "Map and ranking metric",
            list(geo_charts.METRICS),
            key=f"geo_metric_{generation}",
            format_func=lambda key: geo_charts.METRICS[key].title,
            horizontal=True,
        )
        top_n = second[1].select_slider(
            "Ranking size (top N)",
            TOP_N_OPTIONS,
            value=10,
            key=f"geo_top_{generation}",
        )
        second[2].form_submit_button("Apply filters", type="primary", width="stretch")
        second[3].form_submit_button("Reset", width="stretch", on_click=_reset_filters)
    return GeoFilters(tuple(dates), borough, focus, metric, top_n)


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "—"


def summary_cards(
    zones: list[geography.ZoneMetric],
    snapshot: geography.GeoSnapshot,
    borough: str | None,
    zone_map: ZoneMap | None,
) -> None:
    trips = sum(z.recorded_trips for z in zones)
    fares = [z.signed_fare_total for z in zones if z.signed_fare_total is not None]
    # The signed fare total is the longest value, so its card is wider.
    volume, scope, money, coverage = st.columns([1, 1, 1.45, 1], gap="medium")
    volume.metric(
        "Recorded trips",
        f"{trips:,}",
        border=True,
        help="Eligible recorded pickups (Stage 2.5 trip-volume flag). Not total passenger demand.",
    )
    if borough is None:
        scope.metric(
            "Pickup zones with trips",
            f"{sum(1 for z in zones if z.recorded_trips):,}",
            border=True,
            help="Distinct recorded pickup IDs with at least one eligible trip, including TLC special IDs.",
        )
    else:
        scope.metric(
            "Share of all trips",
            _share(trips, snapshot.recorded_trips),
            border=True,
            help="Selected borough's recorded pickups divided by all recorded pickups for the same dates.",
        )
    money.metric(
        "Signed recorded fares",
        geo_charts.fmt(sum(fares) if fares else None, money=True),
        border=True,
        help="Sum of fare-eligible signed fare_amount values in USD. Not revenue or profit.",
    )
    if zone_map is None:
        coverage.metric(
            "Mapped trip coverage",
            "—",
            border=True,
            help="The official map is unavailable.",
        )
    else:
        mapped, _, _ = geography.mapped_coverage(zones, set(zone_map.mapped_ids))
        coverage.metric(
            "Mapped trip coverage",
            _share(mapped, trips),
            border=True,
            help="Recorded trips whose pickup zone has official TLC geometry. Others stay in every total.",
        )


def coverage_note(zones: list[geography.ZoneMetric], zone_map: ZoneMap | None) -> None:
    if zone_map is None:
        return
    _, unmapped, reasons = geography.mapped_coverage(zones, set(zone_map.mapped_ids))
    if not unmapped:
        st.caption(
            "Every recorded pickup in this selection falls in a zone with official geometry."
        )
        return
    total = sum(z.recorded_trips for z in zones)
    detail = "; ".join(
        f"{label}: {count:,}" for label, count in sorted(reasons.items())
    )
    st.caption(
        f"{unmapped:,} recorded trips ({_share(unmapped, total)}) have pickup IDs without "
        f"official geometry ({detail}). They are not drawn on the map but remain in every total, "
        "ranking and borough comparison."
    )


def map_panel(
    zone_map: ZoneMap | None,
    map_error: str | None,
    zones: list[geography.ZoneMetric],
    snapshot: geography.GeoSnapshot,
    filters: GeoFilters,
    reference: dict[int, geography.ZoneInfo],
) -> None:
    metric = geo_charts.METRICS[filters.metric]
    with st.container(border=True):
        layers = ["pickups"]
        if snapshot.destinations is not None:
            layers.append("dropoffs")
        layer = "pickups"
        if len(layers) > 1:
            layer = st.radio(
                "Map layer",
                layers,
                horizontal=True,
                key="geo_map_layer",
                format_func=lambda key: (
                    f"Pickups by {metric.title.lower()}"
                    if key == "pickups"
                    else f"Drop-offs from {reference[filters.focus_zone].zone}"
                ),
            )
        title = (
            f"**Pickup zones · {metric.title.lower()}**"
            if layer == "pickups"
            else f"**Recorded drop-offs from {geography.zone_label(filters.focus_zone, reference)}**"
        )
        st.markdown(title)
        if zone_map is None:
            st.info(
                map_error or "The official zone map is unavailable.",
                title="Map not shown",
            )
            return
        in_scope = (
            {k for k, info in reference.items() if info.borough == filters.borough}
            if filters.borough is not None and layer == "pickups"
            else None
        )
        if layer == "pickups":
            figure = geo_charts.zone_map(
                zone_map.collection, zones, metric, in_scope=in_scope
            )
            alt = f"Map of official TLC taxi zones coloured by {metric.title.lower()}."
        else:
            figure = geo_charts.zone_map(
                zone_map.collection,
                list(snapshot.destinations or ()),
                geo_charts.METRICS["recorded_trips"],
                value_title="Recorded drop-offs",
            )
            alt = "Map of official TLC taxi zones coloured by recorded drop-offs from the focus zone."
        st.plotly_chart(
            figure,
            key="geo_zone_map",
            config={"displayModeBar": False, "scrollZoom": False},
            alt=alt,
        )
        st.caption(
            f"Official TLC taxi-zone boundaries (EPSG:2263 → WGS 84), archive SHA-256 "
            f"{zone_map.manifest['archive_sha256'][:12]}…. Grey zones have no eligible records "
            "or fall outside the selected borough. No base map tiles are loaded."
        )


def ranking_panel(zones: list[geography.ZoneMetric], filters: GeoFilters) -> None:
    metric = geo_charts.METRICS[filters.metric]
    ranked, excluded = geography.rank_zones(
        zones, filters.metric, filters.top_n, min_fare_trips=MIN_FARE_RECORDS
    )
    with st.container(border=True):
        st.markdown(f"**Top {filters.top_n} pickup zones**")
        st.caption(f"Ranked by {metric.title.lower()} ({metric.unit}).")
        if filters.metric == "average_recorded_fare":
            st.caption(
                f"Average ranking includes zones with at least {MIN_FARE_RECORDS} fare-eligible "
                f"records; {excluded} zone(s) with fewer records are excluded from the ranking only."
            )
        if not ranked:
            st.info(
                "No pickup zones have eligible values for this metric and selection."
            )
            return
        st.plotly_chart(
            geo_charts.ranking_bars(ranked, metric),
            key="geo_ranking",
            config={"displayModeBar": False},
            alt=f"Bar chart of the top {len(ranked)} pickup zones by {metric.title.lower()}.",
        )


def borough_panels(snapshot: geography.GeoSnapshot, filters: GeoFilters) -> None:
    metric = geo_charts.METRICS[filters.metric]
    selected = geography.category_of(filters.borough) if filters.borough else None
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("**Borough comparison**")
        st.caption(
            "Pickup borough of each recorded trip. EWR, Unknown and N/A are TLC lookup values, "
            "not NYC boroughs. Shares use all recorded trips for the selected dates."
        )
        st.plotly_chart(
            geo_charts.category_bars(snapshot.categories, metric, selected),
            key="geo_boroughs",
            config={"displayModeBar": False},
            alt=f"Bar chart comparing pickup boroughs by {metric.title.lower()}.",
        )
    with right, st.container(border=True):
        st.markdown("**Borough-to-borough flows**")
        st.caption(
            "Rows are pickup categories. Each cell is the percentage of that row's "
            "recorded trips ending in the column's drop-off category; blank cells are "
            "under 1%. Recorded endpoints, not routes. Hover for exact counts."
        )
        st.plotly_chart(
            geo_charts.flow_matrix(snapshot.flows, selected),
            key="geo_flows",
            config={"displayModeBar": False},
            alt="Heatmap of recorded trips from each pickup borough to each drop-off borough.",
        )


def pair_panels(
    snapshot: geography.GeoSnapshot,
    filters: GeoFilters,
    reference: dict[int, geography.ZoneInfo],
    scope_trips: int,
) -> None:
    with st.container(border=True):
        st.markdown(f"**Top {filters.top_n} pickup-to-drop-off zone pairs**")
        scope = (
            "all pickups"
            if filters.borough is None
            else f"pickups in {geography.category_of(filters.borough)}"
        )
        st.caption(f"Directional pairs ranked by recorded trips across {scope}.")
        if not snapshot.top_pairs:
            st.info("No recorded zone pairs match this selection.")
        else:
            table = pd.DataFrame(
                {
                    "Pickup zone": [p.pickup for p in snapshot.top_pairs],
                    "Drop-off zone": [p.dropoff for p in snapshot.top_pairs],
                    "Recorded trips": [p.recorded_trips for p in snapshot.top_pairs],
                    "Share of scope": [
                        p.recorded_trips / scope_trips if scope_trips else 0.0
                        for p in snapshot.top_pairs
                    ],
                }
            )
            table.index = range(1, len(table) + 1)
            st.dataframe(
                table,
                width="stretch",
                column_config={
                    "Recorded trips": st.column_config.NumberColumn(format="localized"),
                    "Share of scope": st.column_config.ProgressColumn(
                        format="percent",
                        min_value=0.0,
                        max_value=max(table["Share of scope"].max(), 0.01),
                    ),
                },
            )
            table_scroll_hint()
    with st.container(border=True):
        if filters.focus_zone is None or snapshot.destinations is None:
            st.markdown("**Drop-offs from a focus zone**")
            st.info(
                "Choose a focus pickup zone in the filters to see where its recorded trips ended."
            )
            return
        name = geography.zone_label(filters.focus_zone, reference)
        total = sum(z.recorded_trips for z in snapshot.destinations)
        st.markdown(f"**Top {filters.top_n} drop-off zones from {name}**")
        st.caption(
            f"{total:,} recorded trips started in this zone for the selected dates."
        )
        if not total:
            st.info("No recorded trips started in this zone for the selected dates.")
            return
        st.plotly_chart(
            geo_charts.ranking_bars(
                list(snapshot.destinations[: filters.top_n]),
                geo_charts.METRICS["recorded_trips"],
                value_title="Recorded drop-offs",
            ),
            key="geo_destinations",
            config={"displayModeBar": False},
            alt=f"Bar chart of the top drop-off zones for trips starting in {name}.",
        )


def definitions() -> None:
    with st.expander("Metric definitions and limitations"):
        st.markdown(
            "- **Source month** selects the January 2025 Yellow Taxi batch; **pickup dates** "
            "filter recorded pickup timestamps within it.\n"
            "- **Recorded trips** count rows passing the Stage 2.5 trip-volume flag. They describe "
            "recorded taxi trips, not total passenger demand.\n"
            "- **Signed recorded fares** sum fare-eligible `fare_amount` values with their signs. "
            "They are not revenue or profit. **Average recorded fare** divides that sum by "
            "fare-eligible records; borough averages are never averages of zone averages.\n"
            "- **Boroughs** come from the official TLC lookup. EWR (Newark Airport), Unknown "
            "(ID 264) and N/A (ID 265, outside NYC) are kept as separate categories.\n"
            "- **Flows** pair recorded pickup and drop-off zones. They are not routes.\n"
            "- **Map**: official TLC zone polygons only. IDs 264 and 265 have no geometry, so "
            "their trips appear in totals but not on the map."
        )
