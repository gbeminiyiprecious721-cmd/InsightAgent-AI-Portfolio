"""Cached reads and panels for the Data Quality workspace."""

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import streamlit as st

from app.frontend import data, quality, quality_charts
from app.frontend.config import ReaderSettings
from app.frontend.layout import table_scroll_hint
from app.frontend.quality_charts import pct
from src.database.analytics import ReportingPeriod

CHART_CONFIG = {"displayModeBar": False}
ALL_FLAGS = "All 16 flags"
MISSING = "Missing values"


# Caches are process-wide (ADR-011): every session reads the same aggregate data
# through the same restricted reader, so sharing results exposes nothing new.
# Cache keys hold the endpoint and the batch identity (month, raw digest, load and
# report timestamps), so a replaced batch or report never reuses an older result.
# The private settings, including the passfile path, are excluded from the keys.
@st.cache_data(ttl=60, max_entries=4, show_spinner=False)
def _cached_batches(
    endpoint: tuple[str, int], _settings: ReaderSettings
) -> tuple[quality.BatchQuality, ...]:
    return data.load_batches(_settings)


def get_batches(settings: ReaderSettings) -> tuple[quality.BatchQuality, ...]:
    return _cached_batches((settings.socket, settings.port), settings)


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def _cached_live(
    endpoint: tuple[str, int],
    _settings: ReaderSettings,
    identity: tuple[str, str, str, str],
    month: date,
) -> quality.LiveCounts:
    return data.load_live_counts(_settings, month)


def get_live_counts(
    settings: ReaderSettings, batch: quality.BatchQuality
) -> quality.LiveCounts:
    return _cached_live(
        (settings.socket, settings.port), settings, batch.identity, batch.source_month
    )


@st.cache_data(ttl=300, max_entries=16, show_spinner=False)
def _cached_range(
    endpoint: tuple[str, int],
    _settings: ReaderSettings,
    identity: tuple[str, str, str, str],
    period: ReportingPeriod,
) -> tuple[quality.Eligibility, ...] | None:
    return data.load_range_eligibility(_settings, period)


def get_range_eligibility(
    settings: ReaderSettings, batch: quality.BatchQuality, period: ReportingPeriod
) -> tuple[quality.Eligibility, ...] | None:
    return _cached_range(
        (settings.socket, settings.port), settings, batch.identity, period
    )


def month_label(month: date) -> str:
    return f"{month:%B %Y}"


def batch_selector(
    batches: tuple[quality.BatchQuality, ...],
) -> quality.BatchQuality:
    """Choose a source batch: the month assigned to the TLC file, not a pickup date."""
    by_month = {batch.source_month: batch for batch in batches}
    month = st.selectbox(
        "Source batch",
        options=list(by_month),
        format_func=lambda m: f"{month_label(m)} · {by_month[m].lineage.source_filename}",
        key="quality_source_month",
        help=(
            "Each batch is one monthly TLC source file. Batch-wide statistics cover every "
            "record in the file, including pickups recorded outside its month."
        ),
    )
    return by_month[month]


def _card(column, label: str, value: str, note: str | None, help_text: str) -> None:
    column.metric(
        label,
        value,
        delta=note,
        delta_color="off",
        delta_arrow="off",
        border=True,
        help=help_text,
    )


def _of_source(count: int, batch: quality.BatchQuality) -> str:
    return f"{pct(quality.rate(count, batch.source_records))} of source records"


def overview_cards(batch: quality.BatchQuality) -> None:
    report = batch.report
    first = st.columns(4, gap="medium")
    _card(
        first[0],
        "Source records",
        f"{batch.source_records:,}",
        "Whole source file",
        "Rows in the TLC source file for this batch, including out-of-month pickups.",
    )
    _card(
        first[1],
        "Validation coverage",
        pct(quality.rate(batch.loaded_records, batch.source_records)),
        f"{batch.loaded_records:,} rows evaluated",
        "Loaded fact rows divided by source records. Every loaded row stores all 16 "
        "validation flags.",
    )
    if report is not None:
        status, note = "Reconciled", "Stored with the batch"
    elif batch.lineage.reconciled_at is None:
        status, note = "Unavailable", "No report stored"
    else:
        status, note = "Failed checks", "Counts not shown"
    _card(
        first[2],
        "Quality report",
        status,
        note,
        "The Stage 2.6 report persisted at ingestion. The dashboard checks its counts "
        "against each other before showing them.",
    )
    if report is None:
        _card(first[3], "Neither category", "—", None, "Needs a report.")
        return
    categories = report.categories
    _card(
        first[3],
        "Neither category",
        f"{categories.neither:,}",
        _of_source(categories.neither, batch),
        "No incomplete or suspicious flag fired. Reported by the pipeline as 'valid'. "
        "The record may still fall outside the source month.",
    )
    second = st.columns(4, gap="medium")
    _card(
        second[0],
        "Incomplete",
        f"{categories.incomplete:,}",
        _of_source(categories.incomplete, batch),
        "At least one checked value is missing. Includes records that are also suspicious.",
    )
    _card(
        second[1],
        "Suspicious",
        f"{categories.suspicious:,}",
        _of_source(categories.suspicious, batch),
        "At least one value warrants review. Includes records that are also incomplete.",
    )
    _card(
        second[2],
        "Both categories",
        f"{categories.both:,}",
        _of_source(categories.both, batch),
        "Records counted in both the incomplete and suspicious cards.",
    )
    _card(
        second[3],
        "Incomplete or suspicious",
        f"{categories.flagged:,}",
        _of_source(categories.flagged, batch),
        "Unique records with at least one flag: incomplete + suspicious − both.",
    )


def category_section(report: quality.QualityReport) -> None:
    categories = report.categories
    chart, notes = st.columns([3, 2], gap="medium")
    with chart, st.container(border=True):
        st.markdown("**Mutually exclusive quality groups**")
        st.caption(
            f"Each source record is in exactly one group. The four groups add up to "
            f"{categories.source_records:,} source records."
        )
        st.plotly_chart(
            quality_charts.exclusive_groups(categories),
            key="quality_exclusive_chart",
            config=CHART_CONFIG,
            alt="Bar chart of source records that are neither, incomplete only, "
            "suspicious only, or both incomplete and suspicious.",
        )
    with notes, st.container(border=True):
        st.markdown("**How the categories overlap**")
        st.markdown(
            f"- **Incomplete** ({categories.incomplete:,}) = incomplete only "
            f"({categories.incomplete_only:,}) + both ({categories.both:,}).\n"
            f"- **Suspicious** ({categories.suspicious:,}) = suspicious only "
            f"({categories.suspicious_only:,}) + both ({categories.both:,}).\n"
            f"- Adding the incomplete and suspicious cards would count "
            f"{categories.both:,} records twice.\n"
            "- A flag describes a check in validation policy "
            "2.5.1. It does not delete, correct or invalidate a record."
        )


def _themed(
    flags: tuple[quality.FlagCount, ...], theme: str
) -> list[quality.FlagCount]:
    if theme == ALL_FLAGS:
        return list(flags)
    if theme == MISSING:
        return [flag for flag in flags if flag.category == "Incomplete"]
    return [flag for flag in flags if flag.info.theme == theme]


def flag_section(report: quality.QualityReport) -> None:
    flags = report.flags
    zero = sum(1 for flag in flags if not flag.records)
    with st.container(border=True):
        st.markdown("**Validation flags**")
        theme = st.segmented_control(
            "Show flags",
            options=[ALL_FLAGS, MISSING, *quality.THEMES],
            default=ALL_FLAGS,
            required=True,
            key="quality_flag_theme",
            help="Changes which flags are drawn. Counts are batch-wide and are not filtered.",
        )
        shown = _themed(flags, theme or ALL_FLAGS)
        st.caption(
            f"Rates divide by all {report.categories.source_records:,} source records. "
            "One record can trigger several flags, so these counts overlap and do not add "
            f"up to unique records. {zero} of 16 flags found no records in this batch. "
            "Blue: incomplete check · gold: suspicious check."
        )
        st.plotly_chart(
            quality_charts.flag_bars(shown),
            key="quality_flag_chart",
            config=CHART_CONFIG,
            alt="Horizontal bar chart of records flagged by each validation check.",
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Check": [flag.info.label for flag in shown],
                    "Category": [flag.category for flag in shown],
                    "Records": [flag.records for flag in shown],
                    "Share of source records": [pct(flag.share) for flag in shown],
                    "Meaning": [flag.info.description for flag in shown],
                    "Flag": [flag.name for flag in shown],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Records": st.column_config.NumberColumn(format="localized"),
                "Meaning": st.column_config.TextColumn(width="large"),
            },
        )
        table_scroll_hint()


def window_section(report: quality.QualityReport, month: date) -> None:
    window = report.window
    with st.container(border=True):
        st.markdown("**Reporting window**")
        st.caption(
            f"Pickup timestamps compared with {month_label(month)} (start inclusive, "
            "next month exclusive, as recorded). Out-of-month records stay in the source "
            "file counts above but are not eligible for any KPI. This is not an incomplete "
            "or suspicious check."
        )
        cells = st.columns(4, gap="small")
        for column, label, value, text in (
            (
                cells[0],
                "Before the month",
                window.before,
                "Finite pickup before the start.",
            ),
            (
                cells[1],
                "Within the month",
                window.within,
                "Pickup inside the source month.",
            ),
            (
                cells[2],
                "After the month",
                window.after,
                "Finite pickup at or after the end.",
            ),
            (
                cells[3],
                "Unusable pickup time",
                window.unusable,
                "Empty or non-finite pickup, so it cannot be placed in the window.",
            ),
        ):
            column.metric(label, f"{value:,}", help=text)
        st.caption(
            f"Outside-window flag: {window.outside_flag:,} records "
            f"({pct(quality.rate(window.outside, report.categories.source_records))} of "
            "source records), equal to before + after."
        )


def eligibility_section(report: quality.QualityReport) -> None:
    within = report.window.within
    chart, notes = st.columns([3, 2], gap="medium")
    with chart, st.container(border=True):
        st.markdown("**KPI eligibility for the whole batch**")
        st.caption(
            f"Denominator: {within:,} in-month pickups. Every KPI first requires a pickup "
            "inside the source month; each then adds its own requirement."
        )
        st.plotly_chart(
            quality_charts.eligibility_bars(report.eligibility, "in-month pickups"),
            key="quality_eligibility_chart",
            config=CHART_CONFIG,
            alt="Bar chart of the share of in-month pickups eligible for each KPI.",
        )
    with notes, st.container(border=True):
        st.markdown("**Quality flags versus eligibility**")
        st.markdown(
            "- **Flags** describe what the validator found in a record.\n"
            "- **Eligibility** decides whether one calculation can use the record. "
            "Each KPI decides independently.\n"
            "- A record missing its passenger count still counts as a recorded trip and "
            "in fare analysis. It is excluded only from the passenger-count KPI.\n"
            "- Being excluded from one KPI does not make a record invalid."
        )
        st.markdown("**Requirements after an in-month pickup**")
        st.markdown(
            "\n".join(
                f"- **{e.info.label}**: {e.info.requirement}"
                for e in report.eligibility
            )
        )


def _reset_dates() -> None:
    st.session_state["quality_dates_generation"] = (
        st.session_state.get("quality_dates_generation", 0) + 1
    )


def range_section(
    settings: ReaderSettings, batch: quality.BatchQuality, report: quality.QualityReport
) -> None:
    """Optional pickup-date filter. It changes only this panel."""
    month = batch.source_month
    bounds = ReportingPeriod(month)
    assert bounds.end is not None
    last_day = bounds.end.date() - timedelta(days=1)
    generation = st.session_state.get("quality_dates_generation", 0)
    with st.container(border=True):
        st.markdown("**KPI eligibility by pickup date**")
        st.caption(
            "This is the only panel the date filter changes. Its denominator is recorded "
            "trips with a pickup in the selected dates. Batch-wide flag and category counts "
            "cannot be filtered by date because they are stored per source file."
        )
        with st.form("quality_range", border=False):
            picker, apply, reset = st.columns([4, 1.4, 1], vertical_alignment="bottom")
            with picker:
                dates = st.date_input(
                    "Pickup dates",
                    key=f"quality_dates_{generation}",
                    value=(month, last_day),
                    min_value=month,
                    max_value=last_day,
                    format="YYYY-MM-DD",
                )
            with apply:
                st.form_submit_button("Apply dates", type="primary", width="stretch")
            with reset:
                st.form_submit_button("Reset", width="stretch", on_click=_reset_dates)
        period = data.pickup_period(month, tuple(dates))
        if period is None:
            st.warning(
                f"Select both pickup dates within {month_label(month)}, then apply."
            )
            return
        with st.spinner("Counting eligible records for the selected dates…"):
            eligibility = get_range_eligibility(settings, batch, period)
        span = f"{dates[0]:%d %b}–{dates[1]:%d %b %Y}"
        if eligibility is None:
            st.info(f"No recorded trips have a pickup between {span}.")
            return
        trips = eligibility[0].denominator
        full = (period.start, period.end) == (bounds.start, bounds.end)
        match = full and tuple(e.records for e in eligibility) == tuple(
            e.records for e in report.eligibility
        )
        st.caption(
            f"Applied dates · {span} · {trips:,} recorded trips"
            + (" · matches the persisted batch report" if match else "")
        )
        st.plotly_chart(
            quality_charts.eligibility_bars(
                eligibility, "recorded trips in these dates"
            ),
            key="quality_range_chart",
            config=CHART_CONFIG,
            alt="Bar chart of KPI eligibility for recorded trips in the selected pickup dates.",
        )


def _utc(value: datetime | None) -> str:
    return "—" if value is None else f"{value.astimezone(UTC):%d %b %Y %H:%M} UTC"


def _validated(text: str | None) -> str:
    try:
        return _utc(datetime.fromisoformat(text)) if text else "—"
    except ValueError:
        return "—"


def monitoring_section(
    batches: tuple[quality.BatchQuality, ...],
    batch: quality.BatchQuality,
    checks: tuple[quality.Check, ...],
) -> None:
    lineage = batch.lineage
    with st.container(border=True):
        st.markdown("**Loaded source batches**")
        st.caption(
            "Batches are added by running the documented loader manually. There is no "
            "scheduled ingestion, automatic recovery or alerting."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Source month": [month_label(b.source_month) for b in batches],
                    "Source file": [b.lineage.source_filename for b in batches],
                    "Status": [b.status for b in batches],
                    "Source records": [b.source_records for b in batches],
                    "Loaded": [_utc(b.lineage.loaded_at) for b in batches],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Source records": st.column_config.NumberColumn(format="localized")
            },
        )
        table_scroll_hint()
    # Full-width panels keep every reconciliation column visible on desktop.
    with st.container(border=True):
        st.markdown(f"**{month_label(batch.source_month)} lineage**")
        details, digests = st.columns(2, gap="medium")
    with details:
        st.markdown(
            f"- Source file: `{lineage.source_filename}`\n"
            f"- Validation policy {lineage.validation_policy_version} · pipeline "
            f"{lineage.pipeline_version}\n"
            f"- Record identity: `{lineage.identity_version}`\n"
            f"- Validated: {_validated(lineage.validated_at_utc)}\n"
            f"- Loaded: {_utc(lineage.loaded_at)}\n"
            f"- Report reconciled at load: {_utc(lineage.reconciled_at)}"
        )
    with digests:
        st.markdown("**SHA-256 recorded at ingestion**")
        st.caption(
            "Digests the loader recorded when the batch was accepted. The dashboard does "
            "not re-read or re-hash any file."
        )
        st.markdown(
            f"- Raw source file: `{quality.short_hash(lineage.raw_sha256)}`\n"
            f"- Validated Parquet: `{quality.short_hash(lineage.validated_sha256)}`\n"
            f"- Quality report file: `{quality.short_hash(lineage.quality_report_sha256)}`"
        )
        with st.expander("Full recorded digests"):
            st.code(
                f"raw        {lineage.raw_sha256}\n"
                f"validated  {lineage.validated_sha256}\n"
                f"report     {lineage.quality_report_sha256}",
                language=None,
                wrap_lines=True,
            )
    with st.container(border=True):
        st.markdown("**Reconciliation**")
        matched = sum(1 for check in checks if check.status == "Matched")
        differs = sum(1 for check in checks if check.status == "Differs")
        if differs:
            st.badge(
                f"{differs} of {len(checks)} checks differ",
                icon=":material/error:",
                color="orange",
            )
        elif matched == len(checks):
            st.badge(
                f"All {len(checks)} checks matched",
                icon=":material/check_circle:",
                color="green",
            )
        else:
            st.badge(
                f"{matched} of {len(checks)} checks matched · others not available",
                icon=":material/help:",
                color="gray",
            )
        st.caption(
            "Expected values come from the ingestion metadata or the persisted report. "
            "Live counts are recomputed now from the reporting view over every row in the "
            "batch, including out-of-month pickups."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Check": [c.label for c in checks],
                    "Compared with": [c.evidence for c in checks],
                    "Expected": [c.expected for c in checks],
                    "Observed": [c.observed for c in checks],
                    "Status": [c.status for c in checks],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Expected": st.column_config.NumberColumn(format="localized"),
                "Observed": st.column_config.NumberColumn(format="localized"),
            },
        )
        table_scroll_hint()


def definitions() -> None:
    with st.expander("Definitions, sources and limitations"):
        st.markdown(
            "- **Source batch** is one monthly TLC file. Batch-wide counts come from the "
            "quality report persisted with the batch (`reporting.batch_quality`).\n"
            "- **Incomplete** and **suspicious** are the Stage 2.5 categories (policy "
            "2.5.1). They overlap. **Neither** is the pipeline's `valid` count.\n"
            "- **Flag rates** divide by all source records. **Eligibility rates** divide by "
            "in-month pickups, or by recorded trips in the selected dates.\n"
            "- **Live counts** are recomputed from `reporting.trip_metrics`. The "
            "restricted reader cannot read individual flags, so per-flag counts come from "
            "the persisted report only.\n"
            "- **Checksums** were recorded by the loader at ingestion and are not "
            "recomputed here.\n"
            "- Pickup zones are not offered as a filter. Several checks concern the "
            "location fields themselves."
        )
