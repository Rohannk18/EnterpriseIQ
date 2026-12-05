"""Workspace Dashboard page (PRD Section 10.2 & FR-02)."""

import streamlit as st

from frontend.api_client import APIClientError, EnterpriseIQClient


def render_dashboard_page(client: EnterpriseIQClient, user: dict) -> None:
    """Render workspace overview, metrics, quick actions, and recent activity."""
    st.title(f"Welcome back, {user.get('name', 'User')}")
    st.caption("Search internal documents, verify answers with page citations, and manage your knowledge base.")

    # Quick Actions & Quick Document Search
    action_col1, action_col2, search_col = st.columns([1, 1, 2])
    with action_col1:
        if st.button("Upload Documents", use_container_width=True, type="primary"):
            st.session_state["active_page"] = "Documents"
            st.rerun()
    with action_col2:
        if st.button("Start New Chat", use_container_width=True):
            st.session_state["active_conversation_id"] = None
            st.session_state["active_page"] = "AI Chat"
            st.rerun()
    with search_col:
        quick_query = st.text_input(
            "Quick Document Search",
            placeholder="Search documents by filename...",
            label_visibility="collapsed",
        )
        if quick_query.strip():
            st.session_state["doc_search_query"] = quick_query.strip()
            st.session_state["active_page"] = "Documents"
            st.rerun()

    try:
        stats = client.get_dashboard()
    except APIClientError as exc:
        st.error(f"Could not load dashboard metrics: {exc}")
        return

    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Documents", stats.get("total_documents", 0))
    m2.metric("Processed", stats.get("processed_documents", 0))
    m3.metric("In Progress", stats.get("processing_documents", 0))
    m4.metric("Failed", stats.get("failed_documents", 0))

    st.divider()

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Recent Uploads")
        recent_docs = stats.get("recent_documents", [])
        if not recent_docs:
            st.info("No documents uploaded yet. Upload PDFs in the Documents page to begin.")
        else:
            for doc in recent_docs:
                status = doc["processing_status"]
                badge = {
                    "Processed": "✅ Processed",
                    "Processing": "⏳ Processing",
                    "Uploaded": "📤 Uploaded",
                    "Failed": "❌ Failed",
                }.get(status, status)
                with st.container(border=True):
                    c1, c2 = st.columns([3, 1])
                    c1.markdown(f"**{doc['filename']}**")
                    c1.caption(
                        f"Status: {badge} · Pages: {doc['total_pages']} · "
                        f"Uploaded: {doc['upload_date'][:10]}"
                    )
                    if c2.button("Inspect", key=f"dash_doc_{doc['document_id']}", use_container_width=True):
                        st.session_state["viewer_document_id"] = doc["document_id"]
                        st.session_state["viewer_page"] = 1
                        st.session_state["viewer_highlight"] = None
                        st.session_state["active_page"] = "Source Viewer"
                        st.rerun()

    with right_col:
        st.subheader("Recent Conversations")
        recent_convs = stats.get("recent_conversations", [])
        if not recent_convs:
            st.info("No conversations yet. Start a chat to ask questions about your PDFs.")
        else:
            for conv in recent_convs:
                with st.container(border=True):
                    c1, c2 = st.columns([3, 1])
                    c1.markdown(f"**{conv['conversation_title']}**")
                    c1.caption(
                        f"{conv['message_count']} messages · Updated: {conv['updated_at'][:10]}"
                    )
                    if c2.button("Open", key=f"dash_conv_{conv['conversation_id']}", use_container_width=True):
                        st.session_state["active_conversation_id"] = conv["conversation_id"]
                        st.session_state["active_page"] = "AI Chat"
                        st.rerun()

