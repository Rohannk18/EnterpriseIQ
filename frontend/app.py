"""EnterpriseIQ Streamlit Application Entrypoint."""

import os
import sys
from pathlib import Path

# Ensure repository root is on sys.path when invoked via `streamlit run frontend/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from frontend.api_client import DEFAULT_BACKEND_URL, EnterpriseIQClient
from frontend.components.auth_page import render_auth_page
from frontend.components.chat_page import render_chat_page
from frontend.components.dashboard_page import render_dashboard_page
from frontend.components.documents_page import render_documents_page
from frontend.components.source_viewer import render_source_viewer_page

st.set_page_config(
    page_title="EnterpriseIQ — AI Enterprise Knowledge Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _logout() -> None:
    for key in [
        "auth_token",
        "current_user",
        "active_conversation_id",
        "viewer_document_id",
        "viewer_page",
        "viewer_highlight",
    ]:
        st.session_state.pop(key, None)
    st.session_state["active_page"] = "Dashboard"
    st.rerun()


def main() -> None:
    backend_url = os.getenv("BACKEND_URL", DEFAULT_BACKEND_URL)
    token = st.session_state.get("auth_token")
    client = EnterpriseIQClient(base_url=backend_url, token=token)

    if not token or "current_user" not in st.session_state:
        render_auth_page(client)
        return

    user = st.session_state["current_user"]
    pages = ["Dashboard", "Documents", "AI Chat", "Source Viewer"]
    current_page = st.session_state.get("active_page", "Dashboard")
    if current_page not in pages:
        current_page = "Dashboard"

    with st.sidebar:
        st.markdown("## 📘 EnterpriseIQ")
        st.caption(f"Signed in as **{user.get('name', '')}**\n\n{user.get('email', '')}")

        chosen_page = st.radio(
            "Navigation",
            options=pages,
            index=pages.index(current_page),
            label_visibility="collapsed",
        )
        if chosen_page != current_page:
            st.session_state["active_page"] = chosen_page
            st.rerun()

        if st.button("Sign Out", use_container_width=True):
            _logout()

    if current_page == "Dashboard":
        render_dashboard_page(client, user)
    elif current_page == "Documents":
        render_documents_page(client)
    elif current_page == "AI Chat":
        render_chat_page(client)
    elif current_page == "Source Viewer":
        render_source_viewer_page(client)


if __name__ == "__main__":
    main()

