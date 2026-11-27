"""Plotly figures for the Data Quality workspace, drawn from parsed and checked counts."""

from collections.abc import Sequence

import plotly.graph_objects as go

from app.frontend.geo_charts import GRID, NAVY, TEAL
from app.frontend.quality import Categories, Eligibility, FlagCount

# The theme's categorical colours. Routine quality classes avoid alarm colours.
BLUE, GOLD, VIOLET = "#296B9C", "#9D7738", "#714C80"
GROUP_COLOURS = {
    "Neither": TEAL,
    "Incomplete only": BLUE,
    "Suspicious only": GOLD,
    "Both": VIOLET,
}
CATEGORY_COLOURS = {"Incomplete": BLUE, "Suspicious": GOLD}


def pct(share: float | None) -> str:
    """Readable percentage that never rounds a non-zero share down to 0%."""
    if share is None:
        return "—"
    if share == 0:
        return "0%"
    if share < 0.00001:
        return "<0.001%"
    if share < 0.001:
        return f"{share:.3%}"
    return f"{share:.1%}"


def _layout(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        showlegend=False,
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        dragmode=False,
        separators=".,",
        font={"color": NAVY},
        hoverlabel={"bgcolor": "white", "font": {"color": NAVY}},
    )
    figure.update_yaxes(fixedrange=True, automargin=True)
    return figure


def _bars(
    labels: Sequence[str],
    values: Sequence[float],
    text: Sequence[str],
    colours: Sequence[str],
    customdata: Sequence[Sequence[object]],
    hovertemplate: str,
) -> go.Bar:
    # Plotly draws the first category at the bottom, so reverse to read top-down.
    return go.Bar(
        x=list(values)[::-1],
        y=list(labels)[::-1],
        orientation="h",
        marker_color=list(colours)[::-1],
        text=list(text)[::-1],
        # Long bars hold their label inside, short ones outside, so phones show all values.
        # "auto" draws no label on a zero-length bar, so zero counts are placed outside.
        textposition=["outside" if value == 0 else "auto" for value in values][::-1],
        insidetextanchor="end",
        insidetextfont={"color": "white"},
        outsidetextfont={"color": NAVY},
        cliponaxis=False,
        customdata=list(customdata)[::-1],
        hovertemplate=hovertemplate,
    )


def exclusive_groups(categories: Categories) -> go.Figure:
    """Four mutually exclusive groups that add up to every source record."""
    groups = categories.exclusive()
    total = categories.source_records
    figure = go.Figure(
        _bars(
            [name for name, _ in groups],
            [count for _, count in groups],
            [f"{count:,} ({pct(count / total)})" for _, count in groups],
            [GROUP_COLOURS[name] for name, _ in groups],
            [[pct(count / total), total] for _, count in groups],
            "<b>%{y}</b><br>%{x:,} records<br>%{customdata[0]} of %{customdata[1]:,} "
            "source records<extra></extra>",
        )
    )
    figure.update_xaxes(
        title_text="Source records",
        tickformat="~s",
        gridcolor=GRID,
        fixedrange=True,
        range=[0, max(count for _, count in groups) * 1.32],
    )
    return _layout(figure, 230)


def flag_bars(flags: Sequence[FlagCount]) -> go.Figure:
    """Each validation flag as its own count; flags overlap, so bars must not be summed."""
    total = flags[0].source_records if flags else 0
    figure = go.Figure(
        _bars(
            [flag.info.label for flag in flags],
            [flag.records for flag in flags],
            [f"{flag.records:,} ({pct(flag.share)})" for flag in flags],
            [CATEGORY_COLOURS[flag.category] for flag in flags],
            [
                [
                    flag.category,
                    flag.info.description,
                    pct(flag.share),
                    total,
                    flag.name,
                ]
                for flag in flags
            ],
            "<b>%{y}</b> · %{customdata[0]}<br>%{customdata[1]}<br>%{x:,} records · "
            "%{customdata[2]} of %{customdata[3]:,} source records"
            "<br><span style='color:#566984'>%{customdata[4]}</span><extra></extra>",
        )
    )
    peak = max((flag.records for flag in flags), default=0)
    figure.update_xaxes(
        title_text="Flagged source records",
        tickformat="~s",
        gridcolor=GRID,
        fixedrange=True,
        range=[0, (peak or 1) * 1.45],
    )
    return _layout(figure, max(200, 34 * len(flags) + 70))


def eligibility_bars(
    eligibility: Sequence[Eligibility], denominator_label: str
) -> go.Figure:
    """Share of the stated denominator that each KPI can use."""
    figure = go.Figure(
        _bars(
            [e.info.label for e in eligibility],
            [e.share or 0 for e in eligibility],
            [f"{e.records:,} ({pct(e.share)})" for e in eligibility],
            [TEAL for _ in eligibility],
            [
                [e.records, e.denominator, e.excluded, e.info.requirement, pct(e.share)]
                for e in eligibility
            ],
            "<b>%{y}</b><br>%{customdata[3]}<br>Eligible: %{customdata[0]:,} "
            f"(%{{customdata[4]}} of %{{customdata[1]:,}} {denominator_label})"
            "<br>Not eligible for this KPI: %{customdata[2]:,}<extra></extra>",
        )
    )
    figure.update_xaxes(
        title_text=f"Share of {denominator_label}",
        tickformat=".0%",
        gridcolor=GRID,
        fixedrange=True,
        dtick=0.2,
        range=[0, 1.04],  # past 100% so Plotly draws the final tick
    )
    return _layout(figure, 250)
