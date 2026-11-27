"""Responsive layout rules shared by every page (no external assets)."""

import streamlit as st

# Streamlit stacks columns only when the browser window is narrow. With the sidebar
# open on a tablet, the content area can be under 500 px while columns stay side by
# side, which truncates cards, buttons and chart labels. These rules respond to the
# width of the content area itself instead (CSS container queries):
# - below 720 px every column takes the full width, as Streamlit does on phones;
# - rows of KPI cards may wrap instead of shrinking their text.
RESPONSIVE_CSS = """
<style>
[data-testid="stMainBlockContainer"] { container-type: inline-size; }
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) {
  flex-wrap: wrap;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has([data-testid="stMetric"]) {
  min-width: 11.5rem;
}
.ia-table-hint { display: none; color: #566984; font-size: 0.875rem; margin-top: -0.25rem; }
@container (max-width: 720px) {
  .ia-table-hint { display: block; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 1 1 100% !important;
    width: 100% !important;
    min-width: 100% !important;
  }
}
</style>
"""


def apply_responsive_layout() -> None:
    st.html(RESPONSIVE_CSS)


def table_scroll_hint() -> None:
    """Explain sideways scrolling under a wide table; shown only in narrow layouts."""
    st.html(
        '<div class="ia-table-hint" role="note">'
        "Scroll sideways inside the table to see every column.</div>"
    )
