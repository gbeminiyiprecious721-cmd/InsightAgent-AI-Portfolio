"""Shared visual components and cached reporting reads for the shell."""

from datetime import date, timedelta

import streamlit as st

from app.frontend import charts, data
from app.frontend.config import ReaderSettings
from app.frontend.trends import Trends
from src.database.analytics import ReportingPeriod


# Caches are process-wide (ADR-011): every session reads the same aggregate data
# through the same restricted reader, so sharing results exposes nothing new.
# Only the endpoint and reporting parameters participate in the cache keys.
# The private settings, including the passfile path, are excluded by Streamlit.
@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def _cached_zones(
    endpoint: tuple[str, int], _settings: ReaderSettings, period: ReportingPeriod
) -> dict[int, str]:
    return data.load_zones(_settings, period)


def get_zones(settings: ReaderSettings, period: ReportingPeriod) -> dict[int, str]:
    return _cached_zones((settings.socket, settings.port), settings, period)


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def _cached_dashboard(
    endpoint: tuple[str, int],
    _settings: ReaderSettings,
    period: ReportingPeriod,
    zone: int | None,
) -> data.DashboardSnapshot | None:
    return data.load_dashboard(_settings, period, zone)


def get_dashboard(
    settings: ReaderSettings, period: ReportingPeriod, zone: int | None
) -> data.DashboardSnapshot | None:
    return _cached_dashboard((settings.socket, settings.port), settings, period, zone)


def _reset_filters() -> None:
    st.session_state["overview_filter_generation"] = (
        st.session_state.get("overview_filter_generation", 0) + 1
    )


def filters(month: date, zones: dict[int, str]) -> tuple[tuple[date, ...], int | None]:
    """Present the pickup window and optional zone as one committed selection."""
    bounds = ReportingPeriod(month)
    assert bounds.end is not None
    last_day = bounds.end.date() - timedelta(days=1)
    generation = st.session_state.get("overview_filter_generation", 0)
    with st.form("overview_filters", border=True):
        time_column, zone_column, action, reset = st.columns(
            [3, 3, 1.55, 1.15], vertical_alignment="bottom"
        )
        with time_column:
            dates = st.date_input(
                "Pickup dates",
                key=f"pickup_dates_{generation}",
                value=(month, last_day),
                min_value=month,
                max_value=last_day,
                format="YYYY-MM-DD",
            )
        with zone_column:
            zone = st.selectbox(
                "Pickup zone",
                key=f"pickup_zone_{generation}",
                options=[
                    None,
                    *sorted(zones, key=lambda key: (zones[key].casefold(), key)),
                ],
                format_func=lambda key: (
                    "All pickup zones" if key is None else f"{zones[key]} ({key})"
                ),
            )
        with action:
            st.form_submit_button("Apply filters", type="primary", width="stretch")
        with reset:
            st.form_submit_button(
                "Reset",
                width="stretch",
                on_click=_reset_filters,
            )
    return dates, zone


def _currency(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}"


def overview_cards(overview: data.Overview) -> None:
    """Draw the three verified executive KPIs with source-appropriate labels."""
    trips, fares, tips = st.columns(3, gap="medium")
    trips.metric(
        "Recorded trips",
        f"{overview.trips:,}",
        border=True,
        help="Eligible recorded pickup rows.",
    )
    fares.metric(
        "Signed recorded fares",
        _currency(overview.signed_fares),
        border=True,
        help="Sum of eligible signed fare values in USD.",
    )
    tips.metric(
        "Signed recorded tips",
        _currency(overview.signed_tips),
        border=True,
        help="Sum of finite signed recorded tips in USD. Cash tips are not captured.",
    )


def trip_charts(trends: Trends) -> None:
    """Render the reconciled daily, hourly and weekday breakdowns."""
    st.subheader("Pickup activity")
    with st.container(border=True):
        st.markdown("**Daily recorded trips**")
        st.plotly_chart(
            charts.daily_figure(trends),
            height=285,
            key="daily_trips_chart",
            config={"displayModeBar": False},
            alt="Line chart of daily recorded trips within the selected dates and pickup zone.",
        )
    hourly, weekday = st.columns(2, gap="medium")
    with hourly, st.container(border=True):
        st.markdown("**Pickup hour**")
        st.caption("Total recorded trips by hour of day")
        st.plotly_chart(
            charts.hourly_figure(trends),
            height=245,
            key="hourly_trips_chart",
            config={"displayModeBar": False},
            alt="Bar chart of recorded pickup counts for each of the 24 hours.",
        )
    with weekday, st.container(border=True):
        st.markdown("**Weekday activity**")
        st.caption(
            "Averages account for unequal weekday coverage. Hover for totals and date counts."
        )
        st.plotly_chart(
            charts.weekday_figure(trends),
            height=245,
            key="weekday_trips_chart",
            config={"displayModeBar": False},
            alt="Monday to Sunday comparison of average recorded trips per selected calendar date.",
        )
