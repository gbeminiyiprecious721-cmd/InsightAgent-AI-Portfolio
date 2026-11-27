"""Show the declared scope of a planned workspace without issuing queries."""

import streamlit as st

from app.frontend.navigation import PAGES

route = st.session_state["dashboard_route"]
module = next(page for page in PAGES if page.slug == route)
live = ", ".join(page.title for page in PAGES if page.script)
st.title(module.title)
st.badge("Not available yet", icon=":material/schedule:", color="gray")
st.info(module.description, title=f"{module.section}: planned workspace")
st.caption(
    f"This page runs no queries and shows no data. Live workspaces: {live}. "
    "AI answers, retrieval and document search are not part of the current dashboard."
)
