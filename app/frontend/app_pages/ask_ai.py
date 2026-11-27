"""Ask questions about the approved document corpus."""

import streamlit as st

from app.frontend.app_pages import ask_ai_service
from src.rag.answering import MAX_QUESTION_CHARS
from src.rag.contract import Outcome

RESULT_KEY = "insightagent_ask_result"

st.header("Ask AI")
st.caption("Development feature · Independent evaluation pending")
st.write("Ask about the approved project documents and reporting definitions.")

with st.form("insightagent_ask"):
    question = st.text_input(
        "Question",
        placeholder="Which trips count towards recorded trip volume?",
        max_chars=MAX_QUESTION_CHARS,
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    st.session_state.pop(RESULT_KEY, None)
    if not question.strip():
        st.warning("Enter a question before submitting.")
    else:
        with st.spinner("Checking the approved documents…"):
            st.session_state[RESULT_KEY] = ask_ai_service.ask_question(question.strip())

result = st.session_state.get(RESULT_KEY)
if result is not None:
    if result.outcome is Outcome.ANSWERED:
        if result.partial:
            st.warning(
                result.message or "The available evidence supports a partial answer."
            )
        st.text(result.answer)
        if result.unknowns:
            with st.expander("Questions the evidence did not resolve"):
                for unknown in result.unknowns:
                    st.text(unknown)
        if result.citations:
            st.subheader("Sources")
            for citation in result.citations:
                with st.expander(f"[{citation.number}] {citation.title}"):
                    st.text(f"{citation.document} · lines {citation.lines}")
                    if citation.section:
                        st.text(citation.section)
                    st.text(citation.quote)
    elif result.outcome is Outcome.INSUFFICIENT_EVIDENCE:
        st.info(result.message)
    elif result.outcome is Outcome.INVALID_REQUEST:
        st.warning(result.message)
    else:
        st.error(result.message)
