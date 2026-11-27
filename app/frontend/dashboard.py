"""Streamlit entry point and shared dashboard navigation."""

import os
from pathlib import Path

import streamlit as st

from app.frontend.layout import apply_responsive_layout
from app.frontend.navigation import PAGES

# A local SVG favicon avoids the browser fetching a Material icon from Google Fonts.
FAVICON = Path(__file__).resolve().parent / "assets" / "favicon.svg"

st.set_page_config(
    page_title="InsightAgent AI",
    page_icon=str(FAVICON),
    layout="wide",
    # "auto" keeps the sidebar open on desktop and collapsed on narrow screens.
    initial_sidebar_state="auto",
)
apply_responsive_layout()
st.sidebar.markdown("### :material/insights: InsightAgent AI")
if os.environ.get("INSIGHTAGENT_SYNTHETIC_DEMO") == "1":
    st.sidebar.caption("Analytics use synthetic trip data.")
sections = {}
for spec in PAGES:
    page = st.Page(
        Path("app_pages") / (spec.script or "planned.py"),
        title=spec.title,
        icon=f":material/{spec.icon}:",
        url_path=spec.slug,
        default=spec.slug == "overview",
    )
    sections.setdefault(spec.section, []).append(page)

active = st.navigation(sections, expanded=True)
st.session_state["dashboard_route"] = active.url_path
active.run()
