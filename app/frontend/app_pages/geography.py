"""Live Geographic Intelligence workspace for the approved January source month."""

import streamlit as st

from app.frontend import data, geo_components, geography
from app.frontend.config import DashboardConfigError, ReaderSettings
from app.frontend.geo_map import MapUnavailable
from src.database.analytics import ReportingPeriod

st.title("Geographic intelligence")
st.caption(
    "NYC Yellow Taxi · January 2025 source batch · recorded pickups by official TLC taxi zone"
)
try:
    settings = ReaderSettings.from_environment()
    with st.spinner("Loading official zone reference…"):
        reference = geo_components.get_reference(
            settings, ReportingPeriod(data.SOURCE_MONTH)
        )
    filters = geo_components.filters(data.SOURCE_MONTH, reference)
    period = data.pickup_period(data.SOURCE_MONTH, filters.dates)
    focus = filters.focus_zone
    if (
        focus is not None
        and filters.borough is not None
        and reference[focus].borough != filters.borough
    ):
        st.warning(
            "The focus zone is outside the selected pickup borough, so drop-off analysis is hidden. "
            "Choose a zone in that borough or select all locations."
        )
        focus = None
    if period is None:
        st.warning("Select both pickup dates within January, then apply the filters.")
    else:
        filters = geo_components.GeoFilters(
            filters.dates, filters.borough, focus, filters.metric, filters.top_n
        )
        borough_text = (
            "All locations"
            if filters.borough is None
            else geography.category_of(filters.borough)
        )
        focus_text = (
            ""
            if focus is None
            else f" · focus {geography.zone_label(focus, reference)}"
        )
        st.caption(
            f"Applied filters · {filters.dates[0]:%d %b}–{filters.dates[1]:%d %b %Y} · "
            f"{borough_text} · top {filters.top_n}{focus_text}"
        )
        with st.spinner("Loading and reconciling geographic aggregates…"):
            snapshot = geo_components.get_geography(
                settings, reference, period, filters
            )
        try:
            zone_map, map_error = geo_components.get_zone_map(reference), None
        except MapUnavailable as error:
            zone_map, map_error = None, str(error)

        if snapshot is None:
            st.info(
                "No recorded trips match these dates. Try a wider date range.",
                title="No recorded trips",
            )
        else:
            category = (
                geography.category_of(filters.borough) if filters.borough else None
            )
            zones = geography.zones_in(snapshot.zones, category)
            scope_trips = sum(z.recorded_trips for z in zones)
            st.subheader("Location snapshot")
            if not scope_trips:
                st.info(
                    f"No recorded pickups in {borough_text} for these dates. "
                    "Try a wider date range or another borough.",
                    title="No recorded pickups",
                )
            else:
                geo_components.summary_cards(zones, snapshot, filters.borough, zone_map)
                geo_components.coverage_note(zones, zone_map)
                map_column, ranking_column = st.columns([3, 2], gap="medium")
                with map_column:
                    geo_components.map_panel(
                        zone_map, map_error, zones, snapshot, filters, reference
                    )
                with ranking_column:
                    geo_components.ranking_panel(zones, filters)
                st.subheader("Borough patterns")
                geo_components.borough_panels(snapshot, filters)
                st.subheader("Origin and destination")
                geo_components.pair_panels(snapshot, filters, reference, scope_trips)
                geo_components.definitions()
except (DashboardConfigError, data.DashboardDataError) as error:
    st.error(str(error), title="Geographic data unavailable")
    st.button("Retry connection")
