"""Live Data Quality and operational monitoring workspace."""

import streamlit as st

from app.frontend import data, quality, quality_components
from app.frontend.config import DashboardConfigError, ReaderSettings

st.title("Data quality")
st.caption(
    "NYC Yellow Taxi · persisted validation results, KPI eligibility and batch lineage"
)
try:
    settings = ReaderSettings.from_environment()
    with st.spinner("Loading batch metadata and quality reports…"):
        batches = quality_components.get_batches(settings)
    if not batches:
        st.info(
            "No source batches have been loaded into the reporting database yet.",
            title="No source batches",
        )
    else:
        batch = quality_components.batch_selector(batches)
        report = batch.report
        st.caption(
            f"Source batch · {quality_components.month_label(batch.source_month)} · "
            f"{batch.source_records:,} source records · batch-wide counts include "
            "pickups recorded outside the month"
        )
        st.subheader("Quality overview")
        quality_components.overview_cards(batch)
        if report is None:
            st.warning(
                f"{batch.report_issue} Quality counts are hidden for this batch. "
                "Lineage and live row counts are still shown below.",
                title="Quality report unavailable",
            )
        else:
            st.subheader("Incomplete and suspicious records")
            quality_components.category_section(report)
            st.subheader("Validation checks")
            quality_components.flag_section(report)
            quality_components.window_section(report, batch.source_month)
            st.subheader("KPI eligibility")
            quality_components.eligibility_section(report)
            quality_components.range_section(settings, batch, report)
        st.subheader("Batch monitoring")
        with st.spinner("Recounting the source batch for reconciliation…"):
            live = quality_components.get_live_counts(settings, batch)
        quality_components.monitoring_section(
            batches, batch, quality.reconciliation(batch, live)
        )
        quality_components.definitions()
except (DashboardConfigError, data.DashboardDataError) as error:
    st.error(str(error), title="Quality data unavailable")
    st.button("Retry connection")
