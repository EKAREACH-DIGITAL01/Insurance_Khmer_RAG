"""Sign-in gate, applied before history, diagnostics, or model access."""

import streamlit as st

from khmer_rag.access import owner_from_claims
from khmer_rag.config import AUTH_ALLOWED_EMAILS, AUTH_MODE, PRODUCTION


def require_identity():
    if AUTH_MODE == "local" and not PRODUCTION:
        owner = "local"
    elif AUTH_MODE == "oidc":
        if not st.user.get("is_logged_in", False):
            st.title("Khmer Insurance Assistant")
            st.write("សូមចូលគណនីដើម្បីបន្ត។ / Sign in to continue.")
            if st.button("ចូលគណនី / Sign in", type="primary"):
                st.login()
            st.stop()
        try:
            owner = owner_from_claims(st.user, AUTH_ALLOWED_EMAILS)
        except PermissionError as exc:
            st.error(str(exc))
            if st.button("Sign out"):
                st.logout()
            st.stop()
        with st.sidebar:
            if st.button("ចាកចេញ / Sign out", key="sign_out"):
                stop = st.session_state.get("stop_event")
                if stop is not None:
                    stop.set()
                st.session_state.clear()
                st.logout()
                st.stop()
    else:
        st.error("Access is unavailable. The operator must configure OIDC authentication.")
        st.stop()

    if st.session_state.get("owner_id") != owner:
        stop = st.session_state.get("stop_event")
        if stop is not None:
            stop.set()
        st.session_state.clear()
        st.session_state["owner_id"] = owner
    return owner


def current_owner():
    # No fallback here: a missing UI gate must never become a shared account.
    return st.session_state["owner_id"]
