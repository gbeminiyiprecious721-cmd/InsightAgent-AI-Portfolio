"""Plotly figures for real Executive Overview trip counts."""

import plotly.graph_objects as go

from app.frontend.trends import Trends

TEAL = "#087C73"
WEEKDAY_LABELS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _style(figure: go.Figure, y_title: str, x_title: str) -> go.Figure:
    figure.update_layout(
        showlegend=False,
        margin={"l": 8, "r": 8, "t": 12, "b": 10},
        dragmode=False,
        separators=".,",
    )
    figure.update_xaxes(
        title_text=x_title, fixedrange=True, showgrid=False, automargin=True
    )
    figure.update_yaxes(
        title_text=y_title,
        fixedrange=True,
        rangemode="tozero",
        tickformat=",.0f",
        gridcolor="#E3EAF1",
        automargin=True,
    )
    return figure


def daily_figure(trends: Trends) -> go.Figure:
    days, trips = zip(*trends.daily, strict=True)
    figure = _style(
        go.Figure(
            go.Scatter(
                x=days,
                y=trips,
                mode="lines+markers",
                line={"color": TEAL, "width": 3},
                marker={"size": 5},
                hovertemplate="%{x|%a, %d %b}<br>%{y:,} recorded trips<extra></extra>",
            )
        ),
        "Recorded trips",
        "Pickup date",
    )
    figure.update_xaxes(type="date", tickformat="%d %b", nticks=6)
    return figure


def hourly_figure(trends: Trends) -> go.Figure:
    figure = _style(
        go.Figure(
            go.Bar(
                x=[f"{hour:02}" for hour in range(24)],
                y=trends.hourly,
                marker_color=TEAL,
                hovertemplate="%{x}:00–%{x}:59<br>%{y:,} recorded trips<extra></extra>",
            )
        ),
        "Recorded trips",
        "Pickup hour (00–23)",
    )
    figure.update_xaxes(
        type="category", tickvals=["00", "04", "08", "12", "16", "20", "23"]
    )
    return figure


def weekday_figure(trends: Trends) -> go.Figure:
    return _style(
        go.Figure(
            go.Bar(
                x=WEEKDAY_LABELS,
                y=[day.average for day in trends.weekdays],
                customdata=[(day.trips, day.date_count) for day in trends.weekdays],
                marker_color=TEAL,
                hovertemplate=(
                    "%{x}<br>%{y:,.1f} trips per date<br>Total recorded trips: %{customdata[0]:,}"
                    "<br>Selected dates: %{customdata[1]}<extra></extra>"
                ),
            )
        ),
        "Average trips per date",
        "Pickup weekday",
    )
