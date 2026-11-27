"""Live executive overview for the approved January source month."""

import streamlit as st

from app.frontend import components, data
from app.frontend.config import DashboardConfigError, ReaderSettings
from src.database.analytics import ReportingPeriod

st.title("Executive overview")
st.caption("NYC Yellow Taxi · January 2025 source batch")
metrics = st.container()
with metrics:
    try:
        settings = ReaderSettings.from_environment()
        with st.spinner("Loading available pickup zones…"):
            zones = components.get_zones(settings, ReportingPeriod(data.SOURCE_MONTH))
        dates, zone = components.filters(data.SOURCE_MONTH, zones)
        period = data.pickup_period(data.SOURCE_MONTH, dates)
        if period is None:
            st.warning(
                "Select both pickup dates within January, then apply the filters."
            )
        else:
            location = "All pickup zones" if zone is None else f"{zones[zone]} ({zone})"
            st.caption(
                f"Applied filters · {dates[0]:%d %b}–{dates[1]:%d %b %Y} · {location}"
            )
            with st.spinner("Loading verified metrics and charts…"):
                snapshot = components.get_dashboard(settings, period, zone)
            st.subheader("Performance snapshot")
            if snapshot is None:
                st.info(
                    "No recorded trips match these filters. Try a wider date range or another pickup zone.",
                    title="No recorded trips",
                )
            else:
                components.overview_cards(snapshot.overview)
                st.caption(
                    "Amounts in USD. Signed fares describe recorded fares. The tip field excludes cash tips."
                )
                components.trip_charts(snapshot.trends)
    except (DashboardConfigError, data.DashboardDataError) as error:
        st.error(str(error), title="Metrics unavailable")
        st.button("Retry connection")
