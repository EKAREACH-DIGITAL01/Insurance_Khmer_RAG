"""Validate and charge each new submission once, before creating history."""

import streamlit as st

from khmer_rag import storage
from khmer_rag.config import (
    GLOBAL_REQUESTS_PER_DAY,
    MAX_QUESTION_CHARS,
    REQUESTS_PER_DAY,
    REQUESTS_PER_MINUTE,
)
from khmer_rag.ui.auth import current_owner


def submit_question(question):
    question = str(question or "").strip()
    if not question or len(question) > MAX_QUESTION_CHARS:
        st.warning(f"សូមសរសេរសំណួរមិនលើស {MAX_QUESTION_CHARS} តួអក្សរ។")
        return False
    if not storage.reserve_request(
        current_owner(),
        per_minute=REQUESTS_PER_MINUTE,
        per_day=REQUESTS_PER_DAY,
        global_per_day=GLOBAL_REQUESTS_PER_DAY,
    ):
        st.warning("សំណើបានដល់កម្រិតកំណត់។ សូមព្យាយាមម្តងទៀតនៅពេលក្រោយ។ / Request limit reached.")
        return False
    st.session_state["pending_question"] = question
    return True
