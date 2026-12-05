"""AI Chat Interface with conversation history, document filtering, citations, and feedback (PRD Section 10.4)."""

import streamlit as st

from frontend.api_client import APIClientError, EnterpriseIQClient

FEEDBACK_OPTIONS = [
    "Helpful",
    "Not helpful",
    "Incorrect answer",
    "Incorrect source",
    "Missing information",
]


def _render_sources(sources: list[dict], msg_key_prefix: str) -> None:
    if not sources:
        return
    with st.expander(f"Source Citations ({len(sources)})", expanded=True):
        for idx, src in enumerate(sources, start=1):
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                c1.markdown(
                    f"**{idx}. {src['filename']}** — Page **{src['page_number']}** "
                    f"*(Relevance: {src['score']:.2f})*"
                )
                c1.caption(src["excerpt"])
                if c2.button(
                    "Open Page",
                    key=f"{msg_key_prefix}_src_{idx}",
                    use_container_width=True,
                ):
                    st.session_state["viewer_document_id"] = src["document_id"]
                    st.session_state["viewer_page"] = src["page_number"]
                    st.session_state["viewer_highlight"] = src["excerpt"]
                    st.session_state["active_page"] = "Source Viewer"
                    st.rerun()


def _render_feedback_controls(client: EnterpriseIQClient, message_id: int) -> None:
    feedback_state_key = f"feedback_sent_{message_id}"
    if st.session_state.get(feedback_state_key):
        st.caption(f"Feedback recorded: {st.session_state[feedback_state_key]}")
        return

    with st.expander("Rate this response"):
        f_col1, f_col2 = st.columns([2, 3])
        with f_col1:
            selected_type = st.selectbox(
                "Rating",
                options=FEEDBACK_OPTIONS,
                key=f"fb_type_{message_id}",
                label_visibility="collapsed",
            )
        with f_col2:
            comment = st.text_input(
                "Optional comment",
                placeholder="Optional feedback note...",
                key=f"fb_comment_{message_id}",
                label_visibility="collapsed",
            )
        if st.button("Submit Feedback", key=f"fb_btn_{message_id}"):
            try:
                client.submit_feedback(
                    message_id=message_id,
                    feedback_type=selected_type,
                    feedback_comment=comment.strip() or None,
                )
                st.session_state[feedback_state_key] = selected_type
                st.success("Thank you for your feedback!")
                st.rerun()
            except APIClientError as exc:
                st.error(f"Could not submit feedback: {exc}")


def render_chat_page(client: EnterpriseIQClient) -> None:
    """Render the conversational RAG interface with document filtering and history sidebar."""
    st.title("AI Knowledge Assistant")

    # Sidebar: Conversation History
    with st.sidebar:
        st.divider()
        st.subheader("Conversations")
        if st.button("+ New Conversation", use_container_width=True, type="primary"):
            st.session_state["active_conversation_id"] = None
            st.rerun()

        try:
            conversations = client.list_conversations()
        except APIClientError as exc:
            st.error(f"Failed to load conversations: {exc}")
            conversations = []

        active_conv_id = st.session_state.get("active_conversation_id")
        for conv in conversations:
            cid = conv["conversation_id"]
            is_active = cid == active_conv_id
            label = f"💬 {conv['conversation_title']}"
            c_open, c_del = st.columns([4, 1])
            if c_open.button(
                label,
                key=f"conv_open_{cid}",
                type="secondary" if not is_active else "primary",
                use_container_width=True,
            ):
                st.session_state["active_conversation_id"] = cid
                st.rerun()
            if c_del.button("🗑", key=f"conv_del_{cid}", help="Delete conversation"):
                try:
                    client.delete_conversation(cid)
                    if st.session_state.get("active_conversation_id") == cid:
                        st.session_state["active_conversation_id"] = None
                    st.rerun()
                except APIClientError as exc:
                    st.error(str(exc))

    # Document Filter (FR-09)
    try:
        processed_docs = client.list_documents(status="Processed")
    except APIClientError as exc:
        st.error(f"Failed to load documents: {exc}")
        processed_docs = []

    doc_label_to_id = {
        f"{d['filename']} ({d['total_pages']} pages)": d["document_id"] for d in processed_docs
    }

    if not processed_docs:
        st.info(
            "No processed PDF documents are available yet. Upload a PDF on the Documents page "
            "to start asking grounded questions."
        )

    selected_labels = st.multiselect(
        "Filter by specific documents (leave empty to search all processed documents)",
        options=list(doc_label_to_id.keys()),
    )
    selected_doc_ids = [doc_label_to_id[lbl] for lbl in selected_labels] or None

    # Load active conversation messages
    active_conv_id = st.session_state.get("active_conversation_id")
    messages: list[dict] = []
    if active_conv_id is not None:
        try:
            conv_detail = client.get_conversation(active_conv_id)
            st.caption(f"Conversation: **{conv_detail['conversation_title']}**")
            messages = conv_detail.get("messages", [])
        except APIClientError as exc:
            st.warning(f"Could not load conversation: {exc}")
            st.session_state["active_conversation_id"] = None

    # Render message history
    for msg in messages:
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["message_content"])
            if role == "assistant":
                _render_sources(msg.get("sources", []), f"hist_{msg['message_id']}")
                _render_feedback_controls(client, msg["message_id"])

    # Question Input
    prompt = st.chat_input("Ask a question about your enterprise documents...")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating grounded answer..."):
                try:
                    response = client.chat(
                        question=prompt,
                        conversation_id=active_conv_id,
                        document_ids=selected_doc_ids,
                    )
                    st.session_state["active_conversation_id"] = response["conversation_id"]
                    st.markdown(response["answer"])
                    _render_sources(
                        response.get("sources", []),
                        f"new_{response['assistant_message_id']}",
                    )
                    st.rerun()
                except APIClientError as exc:
                    st.error(f"Error answering question: {exc}")

